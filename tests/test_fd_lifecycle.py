"""Regression tests for mmap/FD lifecycle cleanup and atomic aligned-cache publication."""
from __future__ import annotations

import gc
import os
import threading
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from fastapi.testclient import TestClient

import orrery
from orrery import viewport
from orrery.bundle import Bundle
from orrery.server import create_app


def _open_fd_count() -> int:
    for fd_dir in ("/proc/self/fd", "/dev/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    pytest.skip("OS does not expose /proc/self/fd or /dev/fd")


def test_bundle_and_server_close_release_mmap_fds(tmp_path: Path):
    rng = np.random.default_rng(50)
    # Exceed LEAF (32768) so .vtile pack FDs and background viewport.warm() both exercise
    n = 35_000
    adata = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(0.2, (n, 8)).astype(np.float32)),
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical(rng.choice(["A", "B", "C"], n)),
                "n_counts": rng.uniform(1.0, 100.0, n).astype(np.float32),
            },
            index=[f"c{i}" for i in range(n)],
        ),
        var=pd.DataFrame(index=[f"G{i}" for i in range(8)]),
        obsm={
            "X_umap": rng.normal(size=(n, 2)).astype(np.float32),
            "X_pca": rng.normal(size=(n, 8)).astype(np.float32),
        },
    )
    bdir = orrery.build(adata, tmp_path / "fd_life.orrery")

    # 1. Opening 8 Bundles increases FDs; explicit Bundle.close() releases them immediately while refs stay alive
    gc.collect()
    fd_before = _open_fd_count()
    kept: list[Bundle] = [Bundle(bdir) for _ in range(8)]
    fd_while_open = _open_fd_count()
    assert fd_while_open - fd_before >= 24, (
        f"Expected open bundles to hold >=24 mmap FDs: {fd_before} -> {fd_while_open}"
    )
    for b in kept:
        b.close()
    fd_after_bundles = _open_fd_count()
    assert fd_after_bundles - fd_before <= 2, f"Bundle.close() leaked FDs: {fd_before} -> {fd_after_bundles}"
    kept.clear()

    # 2. Repeated FastAPI create_app + lifespan open/close must not accumulate mmap FDs
    # Warm the viewport lru_cache once before measuring steady-state growth
    with TestClient(create_app([bdir])) as client:
        assert client.get("/health").status_code == 200
    gc.collect()
    fd_steady_start = _open_fd_count()
    for _ in range(10):
        app = create_app([bdir])
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
    gc.collect()
    fd_steady_end = _open_fd_count()
    assert fd_steady_end - fd_steady_start <= 4, (
        f"Server lifecycle leaked FDs across 10 cycles: {fd_steady_start} -> {fd_steady_end}"
    )


def test_viewport_warm_publishes_aligned_atomically_and_respects_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    rng = np.random.default_rng(51)
    n = 35_000
    adata = ad.AnnData(
        X=sp.csr_matrix((n, 4), dtype=np.float32),
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical(rng.choice(["A", "B", "C"], n)),
                "batch": pd.Categorical(rng.choice(["X", "Y"], n)),
            },
            index=[f"c{i}" for i in range(n)],
        ),
        obsm={"X_umap": rng.normal(size=(n, 2)).astype(np.float32)},
    )
    bdir = orrery.build(adata, tmp_path / "warm.orrery", gene_index=False)
    b = Bundle(bdir)
    try:
        atlas = b.primary_atlas()
        # 1. Pre-set stop event: warm() exits cleanly without publishing aligned state
        stop = threading.Event()
        stop.set()
        viewport.warm([atlas], stop=stop)
        assert atlas.aligned is None

        # 2. Mid-prepare cancellation: stop triggered after first gather never publishes partial Aligned
        mid_stop = threading.Event()
        orig_gather = viewport.Aligned._gather

        def _interrupt_after_first(self, pair, stop=None):
            orig_gather(self, pair, stop=stop)
            if stop is not None:
                stop.set()

        monkeypatch.setattr(viewport.Aligned, "_gather", _interrupt_after_first)
        viewport.warm([atlas], stop=mid_stop)
        assert atlas.aligned is None
        monkeypatch.setattr(viewport.Aligned, "_gather", orig_gather)

        # 3. Normal warm: aligned is published with xy and all expected columns complete
        viewport.warm([atlas])
        assert atlas.aligned is not None
        assert atlas.aligned.xy is not None
        assert set(atlas.aligned.columns) == {"cell_type", "batch"}
    finally:
        b.close()
        assert b.primary_atlas().aligned is None


def test_closing_one_layout_or_portal_does_not_unmap_sibling_layout(tmp_path: Path):
    rng = np.random.default_rng(52)
    n = 120
    adata = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(1.0, (n, 8)).astype(np.float32)),
        obs=pd.DataFrame(
            {"cell_type": pd.Categorical(rng.choice(["A", "B", "C"], n))},
            index=[f"c{i}" for i in range(n)],
        ),
        obsm={
            "X_umap": rng.normal(size=(n, 2)).astype(np.float32),
            "X_tsne": rng.normal(size=(n, 2)).astype(np.float32),
        },
    )
    bdir = orrery.build(adata, tmp_path / "multi_layout.orrery", gene_index=False)
    b = Bundle(bdir)
    try:
        umap_atlas = b.layouts["umap"]
        tsne_atlas = b.layouts["tsne"]
        expected_codes = tsne_atlas.columns["cell_type"].copy()
        umap_atlas.close()
        # Sibling layout opens its own memmaps and must remain completely readable
        assert np.array_equal(tsne_atlas.columns["cell_type"], expected_codes)
        assert np.isfinite(tsne_atlas.xy).all()
    finally:
        b.close()


def test_close_while_reader_or_job_active_does_not_crash_and_releases_fds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    rng = np.random.default_rng(53)
    n = 120
    adata = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(1.5, (n, 16)).astype(np.float32)),
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical(["A", "B", "C"] * 40),
                "n_counts": rng.uniform(1.0, 100.0, n).astype(np.float32),
            },
            index=[f"c{i}" for i in range(n)],
        ),
        var=pd.DataFrame(index=[f"G{i}" for i in range(16)]),
        obsm={
            "X_umap": rng.normal(size=(n, 2)).astype(np.float32),
            "X_pca": rng.normal(size=(n, 8)).astype(np.float32),
        },
    )
    bdir = orrery.build(adata, tmp_path / "active_job.orrery")

    # Temporary Atlas chained lookup must remain valid when __del__ calls close()
    assert len(Bundle(bdir).primary_atlas().columns["cell_type"]) == n
    assert len(Bundle(bdir).primary_atlas().layers["n_counts"][1]) == n

    # 1. Holding refs across Bundle.close() remains readable (no SIGSEGV) and releases FDs when refs drop
    gc.collect()
    fd_base = _open_fd_count()
    b = Bundle(bdir)
    at = b.primary_atlas()
    xy_ref = at.xy
    col_ref = at.columns["cell_type"]
    num_ref = at.layers["n_counts"][1]
    indptr_ref = b.genes.indptr
    indices_ref = b.genes.indices
    data_ref = b.genes.data
    mat_ref = b.spaces["pca"].matrix
    expected_num_sum = float(num_ref.sum())
    expected_data_sum = float(data_ref.sum())
    b.close()
    assert np.isfinite(xy_ref).all()
    assert int(col_ref[0]) >= 0
    assert np.isclose(float(num_ref.sum()), expected_num_sum)
    assert len(indptr_ref) == 17 and len(indices_ref) == len(data_ref)
    assert np.isclose(float(data_ref.sum()), expected_data_sum)
    assert mat_ref.shape == (n, 8) and np.isfinite(mat_ref).all()
    del xy_ref, col_ref, num_ref, indptr_ref, indices_ref, data_ref, mat_ref, at, b
    gc.collect()
    assert _open_fd_count() - fd_base <= 2

    # 2. Exiting TestClient while a workflows.POOL markers job is mid-flight finishes cleanly without SIGSEGV
    from orrery import analysis, workflows

    entered = threading.Event()
    release = threading.Event()
    def _paused_markers(bundle, atlas, rows, *args, **kwargs):
        # Bind memmap-backed arrays before server shutdown runs, then read them after state.close().
        indptr = bundle.genes.indptr
        indices = bundle.genes.indices
        data = bundle.genes.data
        sp_mat = bundle.spaces["pca"].matrix
        col = atlas.columns["cell_type"]
        num = atlas.layers["n_counts"][1]
        entered.set()
        release.wait(timeout=10.0)
        assert len(indptr) == 17 and len(indices) == len(data)
        return {
            "n_genes_tested": int(np.count_nonzero(data > 0)),
            "data_sum": float(data.sum()),
            "space_sum": float(sp_mat.sum()),
            "col_head": int(col[0]),
            "num_sum": float(num.sum()),
        }

    monkeypatch.setattr(analysis, "markers", _paused_markers)
    app = create_app([bdir])
    job_id = None
    with TestClient(app) as client:
        cat = client.post("/call/catalog", json={}).json()
        aid, rev = cat["maps"][0]["id"], cat["maps"][0]["rev"]
        sel = client.post("/call/select", json={"atlas": aid, "rev": rev, "bounds": [0.0, 0.0, 0.6, 1.0]}).json()
        job_id = client.post("/call/markers", json={"atlas": aid, "rev": rev, "selection": sel["selection"]}).json()["job"]
        assert entered.wait(timeout=5.0)
    # App lifespan exited and called state.close() while markers job is still running
    release.set()
    deadline = time.monotonic() + 10.0
    snap = None
    while time.monotonic() < deadline:
        snap = workflows.JOBS[job_id].snapshot()
        if snap["state"] in ("done", "failed"):
            break
        time.sleep(0.02)
    assert snap is not None and snap["state"] == "done", snap
    assert snap["result"]["n_genes_tested"] > 0
    assert np.isfinite(snap["result"]["data_sum"])
    assert np.isfinite(snap["result"]["space_sum"])
    assert np.isfinite(snap["result"]["num_sum"])


def test_caller_owned_bundle_survives_server_shutdown_and_reentry(tmp_path: Path):
    rng = np.random.default_rng(54)
    n = 120
    adata = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(1.5, (n, 10)).astype(np.float32)),
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical(["A", "B", "C"] * 40),
                "n_counts": rng.uniform(1.0, 50.0, n).astype(np.float32),
            },
            index=[f"c{i}" for i in range(n)],
        ),
        var=pd.DataFrame(index=[f"G{i}" for i in range(10)]),
        obsm={
            "X_umap": rng.normal(size=(n, 2)).astype(np.float32),
            "X_pca": rng.normal(size=(n, 8)).astype(np.float32),
        },
    )
    bdir = orrery.build(adata, tmp_path / "caller_owned.orrery")
    bundle = Bundle(bdir)
    try:
        app = create_app([bundle])
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            cat = client.post("/call/catalog", json={}).json()
            aid, rev = cat["maps"][0]["id"], cat["maps"][0]["rev"]

        # Caller-owned Bundle must remain completely intact after server shutdown
        at = bundle.primary_atlas()
        assert np.isfinite(at.xy).all()
        assert len(at.columns["cell_type"]) == n
        assert np.isfinite(at.layers["n_counts"][1]).all()
        assert bundle.genes is not None and np.isfinite(bundle.genes.dense_column(0)).all()
        assert np.isfinite(bundle.spaces["pca"].matrix).all()

        # Second lifespan entry on the same app must also succeed cleanly (including /tiles/batch tile_pool)
        with TestClient(app) as client2:
            assert client2.get("/health").status_code == 200
            v = client2.post("/tiles/batch", json={"atlas": aid, "rev": rev, "by": "cell_type", "tiles": [[0, 0, 0]]})
            assert v.status_code == 200
    finally:
        bundle.close()

    # Path-opened server-owned app must fail loudly on second lifespan entry (not serve AttributeError 500s)
    owned_app = create_app([bdir])
    with TestClient(owned_app) as client_owned:
        assert client_owned.get("/health").status_code == 200
    with pytest.raises(RuntimeError, match="Cannot restart server after closing owned bundles"):
        with TestClient(owned_app):
            pass
