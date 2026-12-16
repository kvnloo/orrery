"""End-to-end tests for .h5ad ingest, CLI, FastAPI server, analytics, and public hygiene."""
from __future__ import annotations

import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from click.testing import CliRunner
from fastapi.testclient import TestClient

import orrery
from orrery.cli import main as cli_main
from orrery.server import create_app


def _make_synthetic_h5ad(path: Path, n_cells: int = 360, n_genes: int = 120, include_2d: bool = True) -> Path:
    rng = np.random.default_rng(7)
    n_types = 4
    types = np.repeat(np.arange(n_types), n_cells // n_types)
    centers_hd = rng.normal(0, 3.0, size=(n_types, 16)).astype(np.float32)
    X_pca = centers_hd[types] + rng.normal(0, 0.5, size=(n_cells, 16)).astype(np.float32)

    # Sparse counts with strong type-specific marker genes
    X_dense = rng.poisson(0.15, size=(n_cells, n_genes)).astype(np.float32)
    for t in range(n_types):
        mask = types == t
        X_dense[mask, t * 10 : t * 10 + 8] += rng.poisson(12.0, size=(int(mask.sum()), 8))
    X_sparse = sp.csr_matrix(X_dense)

    type_names = ["T cell", "B cell", "Macrophage", "Neuron"]
    donors = ["Donor_A", "Donor_B", "Donor_C"]
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical([type_names[t] for t in types]),
            "donor_id": pd.Categorical([donors[i % len(donors)] for i in range(n_cells)]),
            "n_counts": X_dense.sum(axis=1),
            "pct_mito": rng.uniform(0.0, 0.15, size=n_cells).astype(np.float32),
        },
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {"feature_name": [f"GENE{g}" for g in range(n_genes)]},
        index=[f"ENSG{g:06d}" for g in range(n_genes)],
    )
    obsm: dict[str, np.ndarray] = {"X_pca": X_pca}
    if include_2d:
        centers_2d = np.array([[-3.0, -2.0], [3.0, -2.0], [-3.0, 2.5], [3.0, 2.5]], dtype=np.float32)
        obsm["X_umap"] = centers_2d[types] + rng.normal(0, 0.35, size=(n_cells, 2)).astype(np.float32)
        obsm["X_meridian"] = (centers_2d[types] * np.array([1.0, -1.0], dtype=np.float32)) + rng.normal(
            0, 0.3, size=(n_cells, 2)
        ).astype(np.float32)

    adata = ad.AnnData(X=X_sparse, obs=obs, var=var, obsm=obsm)
    adata.write_h5ad(path)
    return path


def _wait_job(client: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = client.post("/call/job", json={"job": job_id})
        assert r.status_code == 200
        snap = r.json()
        if snap["state"] == "done":
            return snap["result"]
        if snap["state"] == "failed":
            raise AssertionError(f"Job failed: {snap.get('error')}")
        time.sleep(0.05)
    raise TimeoutError(f"Job {job_id} did not finish")


def test_build_and_full_server_roundtrip(tmp_path: Path):
    h5 = _make_synthetic_h5ad(tmp_path / "demo.h5ad")
    bundle_dir = orrery.build(h5, tmp_path / "demo.orrery", name="Demo Atlas")

    meta = orrery.info(bundle_dir)
    assert meta["n_cells"] == 360
    assert meta["n_genes"] == 120
    assert len(meta["layouts"]) == 2
    assert len(meta["spaces"]) == 1

    app = create_app([bundle_dir])
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["ok"] is True

        cat = client.post("/call/catalog", json={}).json()
        assert len(cat["maps"]) == 1
        atlas_id = cat["maps"][0]["id"]
        layouts = cat["layouts"][atlas_id]
        assert {item["id"] for item in layouts} == {"umap", "meridian"}

        atlas = client.post("/call/atlas", json={"atlas": atlas_id}).json()
        rev = atlas["rev"]
        assert atlas["cells"] == 360
        assert "cell_type" in atlas["fields"]
        assert "n_counts" in atlas["numeric"]

        # Hybrid Codec 6 tile batch request
        tile_resp = client.post(
            "/tiles/batch",
            json={"atlas": atlas_id, "rev": rev, "by": "cell_type", "codec": 6, "tiles": [[0, 0, 0]]},
        )
        assert tile_resp.status_code == 200
        assert len(tile_resp.content) > 12

        # Inspect a cell
        pt = client.post("/call/inspect", json={"atlas": atlas_id, "rev": rev, "row": 0}).json()
        assert pt["found"] is True
        assert pt["attrs"]["cell_type"] == "T cell"

        # Select cluster 0 region via box bounds
        sel_a = client.post("/call/select", json={"atlas": atlas_id, "rev": rev, "bounds": [0.0, 0.5, 0.5, 1.0]}).json()
        assert sel_a["cells"] > 20
        tok_a = sel_a["selection"]

        sel_b = client.post("/call/select", json={"atlas": atlas_id, "rev": rev, "bounds": [0.5, 0.0, 1.0, 0.5]}).json()
        assert sel_b["cells"] > 20
        tok_b = sel_b["selection"]

        # Layout state switch preserves selection
        meridian_rev = next(x["rev"] for x in layouts if x["id"] == "meridian")
        lstate = client.post(
            "/layout/state",
            json={"atlas": atlas_id, "rev": meridian_rev, "rows": [0, 1], "selections": [{"selection": tok_a}]},
        ).json()
        assert lstate["rev"] == meridian_rev
        assert "0" in lstate["positions"]
        assert lstate["selections"][tok_a]["cells"] == sel_a["cells"]

        # Neighbor BLAST + kNN annotation
        blast = client.post("/call/blast", json={"atlas": atlas_id, "rev": rev, "row": 0, "k": 10}).json()
        assert len(blast["hits"]) == 10
        assert blast["hits"][0]["label"] == "T cell"

        ann = client.post("/call/annotation", json={"atlas": atlas_id, "rev": rev, "selection": tok_a}).json()
        assert ann["prediction"]["vote_share"] > 0.5

        # Compare A vs B
        cmp_res = client.post("/call/compare", json={"atlas": atlas_id, "rev": rev, "selection": tok_a, "other": tok_b}).json()
        assert cmp_res["js_divergence_bits"] > 0.1

        # Gene search + expression overlay
        genes = client.post("/call/genes", json={"atlas": atlas_id, "rev": rev, "q": "GENE0"}).json()
        assert any(g["display_name"] == "GENE0" for g in genes["results"])
        expr_job = client.post("/call/expression", json={"atlas": atlas_id, "rev": rev, "genes": ["GENE0"]}).json()
        expr_res = _wait_job(client, expr_job["job"])
        assert expr_res["expressing"] > 0

        # Differential markers (Selection A vs rest)
        m_job = client.post("/call/markers", json={"atlas": atlas_id, "rev": rev, "selection": tok_a}).json()
        m_res = _wait_job(client, m_job["job"])
        assert m_res["n_genes_tested"] > 10
        assert len(m_res["markers"]) > 0

        # NMF gene programs
        p_job = client.post("/call/programs", json={"atlas": atlas_id, "rev": rev, "selection": tok_a, "n": 3}).json()
        p_res = _wait_job(client, p_job["job"])
        assert p_res["n_programs"] == 3

        # Cellwise label transfer + CSV download
        l_job = client.post("/call/labels", json={"atlas": atlas_id, "rev": rev, "selection": tok_a}).json()
        l_res = _wait_job(client, l_job["job"])
        assert l_res["assigned"] == sel_a["cells"]
        l_csv = client.get(f"/labels/{l_res['token']}.csv")
        assert l_csv.status_code == 200
        assert "transferred_label" in l_csv.text

        # Selection CSV export
        csv_resp = client.get(f"/export/{atlas_id}/{rev}/{tok_a}.csv")
        assert csv_resp.status_code == 200
        assert "cell_type" in csv_resp.text

        # Subcluster UMAP portal (runs when [analysis] extras are installed)
        try:
            import igraph  # noqa: F401
            import leidenalg  # noqa: F401
            import umap  # noqa: F401
            has_analysis = True
        except ImportError:
            has_analysis = False
        if has_analysis:
            sub_job = client.post(
                "/call/subcluster",
                json={"atlas": atlas_id, "rev": rev, "selection": tok_a, "method": "leiden", "neighbors": 10},
            ).json()
            sub_res = _wait_job(client, sub_job["job"])
            assert sub_res["rows"] == sel_a["cells"]
            portal = client.post("/call/atlas", json={"atlas": sub_res["atlas"], "rev": sub_res["rev"]}).json()
            assert portal["rows"] == sel_a["cells"]


def test_h5ad_without_2d_layout_auto_pca_fallback(tmp_path: Path):
    h5 = _make_synthetic_h5ad(tmp_path / "no2d.h5ad", n_cells=120, n_genes=60, include_2d=False)
    bundle_dir = orrery.build(h5, tmp_path / "no2d.orrery")
    meta = orrery.info(bundle_dir)
    assert meta["n_cells"] == 120
    assert len(meta["layouts"]) == 1
    assert meta["layouts"][0]["name"] == "PCA 2D"


def test_cli_info_and_build(tmp_path: Path):
    h5 = _make_synthetic_h5ad(tmp_path / "cli.h5ad", n_cells=100, n_genes=40)
    runner = CliRunner()
    res_info = runner.invoke(cli_main, ["info", str(h5)])
    assert res_info.exit_code == 0
    assert "100 cells" in res_info.output

    out_bundle = tmp_path / "cli.orrery"
    res_build = runner.invoke(cli_main, ["build", str(h5), "-o", str(out_bundle)])
    assert res_build.exit_code == 0
    assert (out_bundle / "bundle.json").is_file()


def test_public_hygiene_no_hardcoded_paths_or_secrets():
    repo_root = Path(__file__).resolve().parents[1]
    forbidden = ["/home/", "/Users/", "/data/", "AIza" + "Sy", "sk-" + "proj-", "sk-" + "ant-"]
    checked = 0
    for sub in ("src", ".github"):
        for path in (repo_root / sub).rglob("*"):
            if not path.is_file() or path.suffix in (".woff2", ".so", ".pyd", ".png", ".jpg", ".pyc"):
                continue
            text = path.read_text(errors="ignore")
            checked += 1
            for token in forbidden:
                assert token not in text, f"Forbidden hardcoded path or key {token!r} found in {path}"
    assert checked > 10


def test_backed_sparse_h5ad_build_and_chunk_invariant_quick_pca(tmp_path: Path):
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    from orrery.ingest import _quick_pca

    rng = np.random.default_rng(0)
    n, g = 256, 40
    for fmt in ("csr", "csc"):
        X = sp.random(
            n, g, density=0.35, format=fmt, random_state=0,
            data_rvs=lambda k: rng.integers(1, 80, k),
        ).astype(np.float32)
        adata = ad.AnnData(
            X=X,
            obs=pd.DataFrame(
                {"cell_type": pd.Categorical(rng.choice(["A", "B", "C"], n))},
                index=[f"c{i}" for i in range(n)],
            ),
            var=pd.DataFrame(index=[f"G{j}" for j in range(g)]),
        )
        h5_path = tmp_path / f"sparse_{fmt}.h5ad"
        adata.write_h5ad(h5_path)
        bundle_dir = orrery.build(h5_path, tmp_path / f"sparse_{fmt}.orrery", gene_index=False)
        meta = orrery.info(bundle_dir)
        assert meta["n_cells"] == n
        assert any(lay["name"] == "PCA 2D" for lay in meta["layouts"])
        assert any(sp_m["id"] == "pca" for sp_m in meta["spaces"])

    deep = rng.poisson(3.0, (128, g)).astype(np.float32)
    deep[:, :8] *= 20
    shallow = np.minimum(rng.poisson(0.5, (128, g)).astype(np.float32), 30.0)
    X_mix = sp.csr_matrix(np.vstack([deep, shallow]))
    emb_chunked = _quick_pca(X_mix, n, 2, chunk_size=128)
    emb_single = _quick_pca(X_mix, n, 2, chunk_size=n)
    assert np.allclose(emb_chunked, emb_single, atol=1e-5)
