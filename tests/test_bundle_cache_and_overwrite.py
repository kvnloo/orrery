"""Regression tests for atomic bundle overwrite, concurrent builds, and rev-keyed mmap caches."""
from __future__ import annotations

import errno
import threading
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import orrery
from orrery import _kernels as K
from orrery import facets, viewport
from orrery.bundle import Bundle


def test_overwrite_preserves_existing_bundle_on_build_failure(tmp_path: Path):
    rng = np.random.default_rng(5)
    a = ad.AnnData(
        X=sp.csr_matrix((30, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 15}, index=[f"c{i}" for i in range(30)]),
        obsm={"X_umap": rng.normal(size=(30, 2)).astype(np.float32)},
    )
    out = tmp_path / "keep_me.orrery"
    orrery.build(a, out, gene_index=False)
    orig_meta = orrery.info(out)
    assert orig_meta["n_cells"] == 30

    # Trigger a failing rebuild at the same path with overwrite=True
    with pytest.raises(ValueError, match="zero observations"):
        orrery.build(ad.AnnData(X=np.zeros((0, 4), dtype=np.float32)), out, overwrite=True)

    # Original valid bundle must still exist intact and no leftover .building/.old dirs
    assert (out / "bundle.json").is_file()
    assert orrery.info(out)["n_cells"] == 30
    leftovers = [p for p in tmp_path.iterdir() if p.name.endswith((".building", ".old"))]
    assert leftovers == []


def test_overwrite_rename_failure_restores_backup_and_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(8)
    a1 = ad.AnnData(
        X=sp.csr_matrix((30, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 15}, index=[f"c{i}" for i in range(30)]),
        obsm={"X_umap": rng.normal(size=(30, 2)).astype(np.float32)},
    )
    a2 = ad.AnnData(
        X=sp.csr_matrix((50, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 25}, index=[f"c{i}" for i in range(50)]),
        obsm={"X_umap": rng.normal(size=(50, 2)).astype(np.float32)},
    )
    out = tmp_path / "swap_fail.orrery"
    orrery.build(a1, out, gene_index=False)

    orig_rename = Path.rename

    def _failing_rename(self: Path, target: Path) -> Path:
        if self.name.endswith(".building") and Path(target) == out:
            raise PermissionError("simulated rename failure")
        return orig_rename(self, target)

    monkeypatch.setattr(Path, "rename", _failing_rename)
    with pytest.raises(PermissionError, match="simulated rename failure"):
        orrery.build(a2, out, gene_index=False, overwrite=True)

    # Previous valid bundle (30 cells) must be restored and error must NOT be swallowed
    assert (out / "bundle.json").is_file()
    assert orrery.info(out)["n_cells"] == 30
    leftovers = [p for p in tmp_path.iterdir() if p.name.endswith((".building", ".old"))]
    assert leftovers == []


def test_overwrite_refuses_regular_file_including_source_path(tmp_path: Path):
    rng = np.random.default_rng(11)
    a = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(1.0, (30, 6)).astype(np.float32)),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 15}, index=[f"c{i}" for i in range(30)]),
        obsm={"X_umap": rng.normal(size=(30, 2)).astype(np.float32)},
    )
    h5 = tmp_path / "input.h5ad"
    a.write_h5ad(h5)
    orig_bytes = h5.read_bytes()

    with pytest.raises(OSError):
        orrery.build(h5, h5, gene_index=False, overwrite=True)

    assert h5.is_file()
    assert h5.read_bytes() == orig_bytes
    leftovers = [p for p in tmp_path.iterdir() if p.name.endswith((".building", ".old"))]
    assert leftovers == []


def test_overwrite_retries_on_enotempty_race(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(12)
    a1 = ad.AnnData(
        X=sp.csr_matrix((30, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 15}, index=[f"c{i}" for i in range(30)]),
        obsm={"X_umap": rng.normal(size=(30, 2)).astype(np.float32)},
    )
    a2 = ad.AnnData(
        X=sp.csr_matrix((45, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B", "C"] * 15}, index=[f"c{i}" for i in range(45)]),
        obsm={"X_umap": rng.normal(size=(45, 2)).astype(np.float32)},
    )
    out = tmp_path / "retry_me.orrery"
    orrery.build(a1, out, gene_index=False)

    orig_rename = Path.rename
    attempts = 0

    def _race_once(self: Path, target: Path) -> Path:
        nonlocal attempts
        if self.name.endswith(".building") and Path(target) == out and attempts == 0:
            attempts += 1
            orrery.build(a1, out, gene_index=False, overwrite=True)
            raise OSError(errno.ENOTEMPTY, "Directory not empty")
        return orig_rename(self, target)

    monkeypatch.setattr(Path, "rename", _race_once)
    orrery.build(a2, out, gene_index=False, overwrite=True)
    assert attempts == 1
    assert orrery.info(out)["n_cells"] == 45
    leftovers = [p for p in tmp_path.iterdir() if p.name.endswith((".building", ".old"))]
    assert leftovers == []


def test_overwrite_handles_exdev_and_uses_single_stat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(13)
    a1 = ad.AnnData(
        X=sp.csr_matrix((30, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 15}, index=[f"c{i}" for i in range(30)]),
        obsm={"X_umap": rng.normal(size=(30, 2)).astype(np.float32)},
    )
    a2 = ad.AnnData(
        X=sp.csr_matrix((45, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B", "C"] * 15}, index=[f"c{i}" for i in range(45)]),
        obsm={"X_umap": rng.normal(size=(45, 2)).astype(np.float32)},
    )
    out = (tmp_path / "exdev_me.orrery").resolve()
    orrery.build(a1, out, gene_index=False)

    orig_exists = Path.exists
    orig_is_dir = Path.is_dir
    orig_rename = Path.rename
    exdev_hits = 0

    def _forbid_exists(self: Path, *args, **kwargs) -> bool:
        if self == out:
            raise AssertionError("overwrite path must use single stat() instead of exists()")
        return orig_exists(self, *args, **kwargs)

    def _forbid_is_dir(self: Path, *args, **kwargs) -> bool:
        if self == out:
            raise AssertionError("overwrite path must use single stat() instead of is_dir()")
        return orig_is_dir(self, *args, **kwargs)

    def _exdev_on_backup(self: Path, target: Path) -> Path:
        nonlocal exdev_hits
        if self == out and Path(target).name.endswith(".old"):
            exdev_hits += 1
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return orig_rename(self, target)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "exists", _forbid_exists)
        mp.setattr(Path, "is_dir", _forbid_is_dir)
        mp.setattr(Path, "rename", _exdev_on_backup)
        orrery.build(a2, out, gene_index=False, overwrite=True)
    assert exdev_hits == 1
    assert orrery.info(out)["n_cells"] == 45
    leftovers = [p for p in tmp_path.iterdir() if p.name.endswith((".building", ".old"))]
    assert leftovers == []


def test_concurrent_build_bundle_to_same_path_succeeds_cleanly(tmp_path: Path):
    rng = np.random.default_rng(6)
    a = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(1.0, (120, 8)).astype(np.float32)),
        obs=pd.DataFrame({"cell_type": ["A", "B", "C"] * 40}, index=[f"c{i}" for i in range(120)]),
        obsm={"X_umap": rng.normal(size=(120, 2)).astype(np.float32)},
    )
    h5 = tmp_path / "shared.h5ad"
    a.write_h5ad(h5)
    out = tmp_path / "shared.orrery"

    errors: list[Exception] = []

    def _run():
        try:
            orrery.build(h5, out, gene_index=False, overwrite=True)
        except Exception as exc:
            errors.append(exc)

    orrery.build(h5, out, gene_index=False, overwrite=True)
    threads = [threading.Thread(target=_run) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert (out / "bundle.json").is_file()
    assert orrery.info(out)["n_cells"] == 120
    leftovers = [p for p in tmp_path.iterdir() if p.name.endswith((".building", ".old"))]
    assert leftovers == []


def test_rebuilt_bundle_at_same_path_does_not_return_stale_facet_or_viewport_caches(tmp_path: Path):
    rng = np.random.default_rng(7)
    same_dir = tmp_path / "rebuilt.orrery"
    n = 3000

    # Build v1: Rare cells are at indices 2995..2999
    ct1 = ["Common"] * 2995 + ["Rare"] * 5
    a1 = ad.AnnData(
        X=sp.csr_matrix((n, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": pd.Categorical(ct1)}, index=[f"c{i}" for i in range(n)]),
        obsm={"X_umap": rng.normal(0.0, 1.0, size=(n, 2)).astype(np.float32)},
    )
    orrery.build(a1, same_dir, gene_index=False)
    b1 = Bundle(same_dir)
    try:
        at1 = b1.primary_atlas()
        rare_id1 = at1.fields["cell_type"]["names"].index("Rare")
        sp1 = facets.match_sparse(at1, {"cell_type": [rare_id1]})
        assert sp1 is not None and set(sp1.rows.tolist()) == set(range(2995, 3000))
        if K.NATIVE_AVAILABLE:
            vp1 = viewport.query(at1, ["cell_type"], [0.0, 0.0, 0.5, 0.5])
            assert vp1 is not None and vp1["cells"] == len(at1.select([0.0, 0.0, 0.5, 0.5]))
    finally:
        b1.close()

    # Rebuild v2 at SAME path with same cell count (3000) and same categories,
    # but Rare cells moved to indices 0..4 and coordinates heavily shifted into [0, 0.5]^2.
    ct2 = ["Rare"] * 5 + ["Common"] * 2995
    xy2 = np.empty((n, 2), dtype=np.float32)
    xy2[:2500, 0] = rng.uniform(0.0, 1.0, size=2500).astype(np.float32)
    xy2[:2500, 1] = rng.uniform(9.0, 10.0, size=2500).astype(np.float32)
    xy2[2500:, 0] = rng.uniform(9.0, 10.0, size=500).astype(np.float32)
    xy2[2500:, 1] = rng.uniform(0.0, 1.0, size=500).astype(np.float32)
    a2 = ad.AnnData(
        X=sp.csr_matrix((n, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": pd.Categorical(ct2)}, index=[f"c{i}" for i in range(n)]),
        obsm={"X_umap": xy2},
    )
    orrery.build(a2, same_dir, gene_index=False, overwrite=True)
    b2 = Bundle(same_dir)
    try:
        at2 = b2.primary_atlas()
        rare_id2 = at2.fields["cell_type"]["names"].index("Rare")
        sp2 = facets.match_sparse(at2, {"cell_type": [rare_id2]})
        assert sp2 is not None
        assert set(sp2.rows.tolist()) == {0, 1, 2, 3, 4}
        if K.NATIVE_AVAILABLE:
            vp2 = viewport.query(at2, ["cell_type"], [0.0, 0.0, 0.5, 0.5])
            ref2 = at2.select([0.0, 0.0, 0.5, 0.5])
            assert vp2 is not None
            assert len(ref2) > 0
            assert vp2["cells"] == len(ref2)
            assert vp2["cells"] != vp1["cells"]
    finally:
        b2.close()


def test_overwrite_refuses_non_orrery_directory(tmp_path: Path):
    """orrery.build(..., overwrite=True) must refuse non-empty folders lacking bundle.json."""
    rng = np.random.default_rng(13)
    a = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(1.0, (30, 6)).astype(np.float32)),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 15}, index=[f"c{i}" for i in range(30)]),
        obsm={"X_umap": rng.normal(size=(30, 2)).astype(np.float32)},
    )
    h5 = tmp_path / "in.h5ad"
    a.write_h5ad(h5)
    user_dir = tmp_path / "important_folder"
    user_dir.mkdir()
    sentinel = user_dir / "keep.txt"
    sentinel.write_text("do not delete")

    with pytest.raises(FileExistsError, match="non-Orrery directory"):
        orrery.build(h5, user_dir, overwrite=True, gene_index=False)

    assert sentinel.read_text() == "do not delete"
