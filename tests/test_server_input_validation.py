"""Regression tests for HTTP/API input validation, extreme bounds, and CSV formula sanitization."""
from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from urllib.parse import quote

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from fastapi.testclient import TestClient

import orrery
from orrery.bundle import Bundle
from orrery.server import create_app


def _make_bundle(tmp_path: Path) -> Path:
    rng = np.random.default_rng(40)
    n = 120
    labels = ["=CMD|' /C calc'!A0", "+SUM(A1)", "T cell"]
    types = np.tile(np.arange(3), n // 3)
    centers = np.eye(3, 8, dtype=np.float32) * 5.0
    X_pca = centers[types] + rng.normal(0.0, 0.1, size=(n, 8)).astype(np.float32)
    a = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(1.5, (n, 30)).astype(np.float32)),
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical([labels[t] for t in types]),
                "donor_id": pd.Categorical(["D1", "D2"] * 60),
            },
            index=[f"c{i}" for i in range(n)],
        ),
        var=pd.DataFrame(index=[f"G{i}" for i in range(30)]),
        obsm={
            "X_umap": rng.normal(size=(n, 2)).astype(np.float32),
            "X_pca": X_pca,
        },
    )
    return orrery.build(a, tmp_path / "srv.orrery")


def test_select_extreme_bounds_no_overflow_500(tmp_path: Path):
    bdir = _make_bundle(tmp_path)
    app = create_app([bdir])
    with TestClient(app, raise_server_exceptions=False) as client:
        cat = client.post("/call/catalog", json={}).json()
        aid, rev = cat["maps"][0]["id"], cat["maps"][0]["rev"]

        # Huge finite bounds where b[2] - b[0] overflows float64 to +inf
        r1 = client.post("/call/select", json={"atlas": aid, "rev": rev, "bounds": [-1e308, -1e308, 1e308, 1e308]})
        assert r1.status_code == 200
        assert r1.json()["cells"] == 120

        # Far off-map tight bounds where b * (1 << z) exceeds int64 range
        r2 = client.post("/call/select", json={"atlas": aid, "rev": rev, "bounds": [1e20, 1e20, 1e20, 1e20]})
        assert r2.status_code == 200
        assert r2.json().get("empty") is True


def test_genes_null_query_and_invalid_limit(tmp_path: Path):
    bdir = _make_bundle(tmp_path)
    app = create_app([bdir])
    with TestClient(app, raise_server_exceptions=False) as client:
        cat = client.post("/call/catalog", json={}).json()
        aid, rev = cat["maps"][0]["id"], cat["maps"][0]["rev"]

        r_null = client.post("/call/genes", json={"atlas": aid, "rev": rev, "q": None})
        assert r_null.status_code == 200
        assert len(r_null.json()["results"]) > 0

        r_zero = client.post("/call/genes", json={"atlas": aid, "rev": rev, "q": "", "limit": 0})
        assert r_zero.status_code == 200
        assert r_zero.json()["results"] == []
        assert r_zero.json()["n_genes"] == 30

        r_large = client.post("/call/genes", json={"atlas": aid, "rev": rev, "q": "", "limit": 1000})
        assert r_large.status_code == 200
        assert len(r_large.json()["results"]) == 30

        for ok_limit in ("30", 30.0):
            r_ok = client.post("/call/genes", json={"atlas": aid, "rev": rev, "q": "", "limit": ok_limit})
            assert r_ok.status_code == 200
            assert len(r_ok.json()["results"]) == 30

        for bad_limit in (-5, True, False, None, "abc", [1]):
            r_bad = client.post("/call/genes", json={"atlas": aid, "rev": rev, "q": "", "limit": bad_limit})
            assert r_bad.status_code == 400

    # Direct GeneStore.search checks: preserve limit=None / 0, reject negative slice
    b = Bundle(bdir)
    try:
        assert b.genes is not None
        assert b.genes.search("", limit=-5) == []
        assert b.genes.search("", limit=0) == []
        assert len(b.genes.search("", limit=None)) == 30
    finally:
        b.close()


def test_compact_filters_length_cap_and_labels_csv_formula_sanitization(tmp_path: Path):
    bdir = _make_bundle(tmp_path)
    app = create_app([bdir])
    with TestClient(app, raise_server_exceptions=False) as client:
        cat = client.post("/call/catalog", json={}).json()
        aid, rev = cat["maps"][0]["id"], cat["maps"][0]["rev"]

        big_filters = json.dumps({"cell_type": [0] * 9000}, separators=(",", ":"))
        assert len(big_filters) > 16384
        r_big = client.get(f"/compact/{aid}/{rev}/cell_type/0/0/0.vtile?filters=" + quote(big_filters))
        assert r_big.status_code == 400
        assert "Too many filter options" in r_big.json()["error"]

        sel = client.post("/call/select", json={"atlas": aid, "rev": rev, "bounds": [0.0, 0.0, 1.0, 1.0]}).json()
        tok = sel["selection"]
        job = client.post("/call/labels", json={"atlas": aid, "rev": rev, "selection": tok}).json()
        deadline = time.monotonic() + 20.0
        res = None
        while time.monotonic() < deadline:
            snap = client.post("/call/job", json={"job": job["job"]}).json()
            if snap["state"] == "done":
                res = snap["result"]
                break
            assert snap["state"] != "failed", snap
            time.sleep(0.05)
        assert res is not None

        csv_resp = client.get(f"/labels/{res['token']}.csv")
        assert csv_resp.status_code == 200
        rows = list(csv.reader(io.StringIO(csv_resp.text)))
        assert len(rows) == 121
        transferred_vals = [row[4] for row in rows[1:]]
        for transferred in transferred_vals:
            assert not transferred.startswith(("=", "+", "-", "@", "\r", "\t"))
        assert any(v.startswith("'=") for v in transferred_vals)
        assert any(v.startswith("'+") for v in transferred_vals)
