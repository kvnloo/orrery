"""Regression tests for Welch t-test numerics, zero-variance markers, and null calibration."""
from __future__ import annotations

import math
from pathlib import Path

import anndata as ad
import numpy as np
import orjson
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy import stats as sp_stats

import orrery
from orrery import analysis
from orrery.bundle import Bundle


def _bh_reference(pvals: np.ndarray) -> np.ndarray:
    if hasattr(sp_stats, "false_discovery_control"):
        return sp_stats.false_discovery_control(pvals, method="bh")
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = np.minimum.accumulate((ranked * m / np.arange(1, m + 1, dtype=np.float64))[::-1])[::-1]
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def test_markers_welch_df_large_n_and_zero_var_perfect_marker(tmp_path: Path):
    rng = np.random.default_rng(10)
    n_a, n_b = 50_000, 100_000
    n = n_a + n_b

    rows_g0 = np.arange(15)
    rows_g1 = np.arange(5)
    rows_g2 = np.arange(n_a)
    rows_g3 = np.arange(0, n, 2)
    vals_g3 = rng.uniform(0.5, 4.0, len(rows_g3)).astype(np.float32)
    vals_g3[: n_a // 2] += 1.5

    coo_r = np.concatenate([rows_g0, rows_g1, rows_g2, rows_g3])
    coo_c = np.concatenate(
        [
            np.zeros(len(rows_g0), dtype=np.int32),
            np.ones(len(rows_g1), dtype=np.int32),
            np.full(len(rows_g2), 2, dtype=np.int32),
            np.full(len(rows_g3), 3, dtype=np.int32),
        ]
    )
    coo_v = np.concatenate(
        [
            np.full(len(rows_g0), 2.0, dtype=np.float32),
            np.full(len(rows_g1), 1.0, dtype=np.float32),
            np.full(len(rows_g2), 5.0, dtype=np.float32),
            vals_g3,
        ]
    )
    X = sp.csr_matrix((coo_v, (coo_r, coo_c)), shape=(n, 4))
    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame({"cell_type": pd.Categorical(["A"] * n_a + ["B"] * n_b)}, index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=["LOW15", "LOW5", "CONST_PERFECT", "NORMAL"]),
        obsm={"X_umap": rng.normal(size=(n, 2)).astype(np.float32)},
    )
    bundle = Bundle(orrery.build(adata, tmp_path / "welch.orrery"))
    try:
        res = analysis.markers(bundle, bundle.primary_atlas(), np.arange(n_a, dtype="<u4"), top_n=10)
        by_gene = {m["gene"]: m for m in res["markers"]}

        for g_idx, g_name in enumerate(["LOW15", "LOW5", "CONST_PERFECT", "NORMAL"]):
            col = bundle.genes.dense_column(g_idx).astype(np.float64)
            t_ref, p_ref = sp_stats.ttest_ind(col[:n_a], col[n_a:], equal_var=False)
            m = by_gene[g_name]
            if g_name == "CONST_PERFECT":
                assert math.isinf(m["t_stat"]) and m["t_stat"] > 0
                assert m["pval"] == 0.0
                assert m["fdr"] == 0.0
            else:
                assert np.isclose(m["t_stat"], t_ref, rtol=1e-10, atol=1e-12)
                assert np.isclose(m["pval"], p_ref, rtol=1e-10, atol=1e-12)

        # Ensure HTTP JSON serialization via orjson succeeds with infinite t_stat
        encoded = orjson.dumps(res, option=orjson.OPT_SERIALIZE_NUMPY)
        decoded = orjson.loads(encoded)
        perf_json = next(item for item in decoded["markers"] if item["gene"] == "CONST_PERFECT")
        assert perf_json["pval"] == 0.0
        assert perf_json["fdr"] == 0.0
        assert perf_json["log2fc"] > 0.0
        assert perf_json["t_stat"] is None
    finally:
        bundle.close()


def test_markers_centered_variance_no_cancellation_and_dedup_rows(tmp_path: Path):
    rng = np.random.default_rng(12)
    n = 100
    X = np.zeros((n, 3), dtype=np.float32)
    # Large contrast where tot_sq - sq_a suffers cancellation
    X[:10, 0] = 1e4
    X[10:, 0] = 1.0 + rng.normal(0.0, 0.01, 90).astype(np.float32)
    # Non-dyadic constant across all cells (true variance = 0)
    X[:, 1] = np.float32(1000.3)
    # High-offset small-variance contrast
    X[:10, 2] = 1000.0 + rng.normal(0.0, 0.001, 10).astype(np.float32)
    X[10:, 2] = 1000.02 + rng.normal(0.0, 0.001, 90).astype(np.float32)

    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"cell_type": ["A"] * 10 + ["B"] * 90}, index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=["CANCEL_B", "CONST_SAME", "HIGH_OFFSET"]),
        obsm={"X_umap": rng.normal(size=(n, 2)).astype(np.float32)},
    )
    bundle = Bundle(orrery.build(adata, tmp_path / "cancel.orrery"))
    try:
        atlas = bundle.primary_atlas()
        sel_a = np.arange(10, dtype="<u4")
        res = analysis.markers(bundle, atlas, sel_a, top_n=10)
        all_m = {m["gene"]: m for m in res["markers"] + res["downregulated"]}

        assert "CONST_SAME" not in all_m
        for g_idx, g_name in ((0, "CANCEL_B"), (2, "HIGH_OFFSET")):
            col = bundle.genes.dense_column(g_idx).astype(np.float64)
            t_ref, p_ref = sp_stats.ttest_ind(col[:10], col[10:], equal_var=False)
            m = all_m[g_name]
            assert np.isclose(m["t_stat"], t_ref, rtol=1e-7, atol=1e-9)
            assert np.isclose(m["pval"], p_ref, rtol=1e-7, atol=1e-12)

        # Duplicate rows should deduplicate cleanly in both A and B, and enforce n_a >= 2, n_b >= 2
        with pytest.raises(ValueError, match="at least 2"):
            analysis.markers(bundle, atlas, np.array([0, 0, 0], dtype="<u4"))
        with pytest.raises(ValueError, match="at least 2"):
            analysis.markers(bundle, atlas, sel_a, np.array([15, 15], dtype="<u4"))
        with pytest.raises(ValueError, match="at least 2"):
            analysis.markers(bundle, atlas, np.arange(n - 1, dtype="<u4"))
        with pytest.raises(ValueError, match="at least 2"):
            analysis.markers(bundle, atlas, np.array([], dtype=np.float64))
        with pytest.raises(ValueError, match="at least 2"):
            analysis.markers(bundle, atlas, sel_a, np.array([], dtype=np.float64))

        sel_dup = np.concatenate([sel_a, sel_a[:3]])
        res_dup = analysis.markers(bundle, atlas, sel_dup, top_n=10)
        assert res_dup["selected_rows"] == 10
        assert res_dup["other_rows"] == 90
        assert res_dup["markers"] == res["markers"]

        sel_b = np.arange(10, 40, dtype="<u4")
        res_ab = analysis.markers(bundle, atlas, sel_a, sel_b, top_n=10)
        res_ab_dup = analysis.markers(bundle, atlas, sel_dup, np.concatenate([sel_b, sel_b[:5]]), top_n=10)
        assert res_ab_dup["selected_rows"] == 10
        assert res_ab_dup["other_rows"] == 30
        assert res_ab_dup["markers"] == res_ab["markers"]
        assert res_ab_dup["downregulated"] == res_ab["downregulated"]
    finally:
        bundle.close()


def test_markers_exact_scipy_parity_and_null_calibration(tmp_path: Path):
    rng = np.random.default_rng(77)
    n_obs, n_genes = 600, 120
    # Null dataset: identically distributed sparse log-expression across A and B
    X = rng.poisson(0.4, size=(n_obs, n_genes)).astype(np.float32)
    X = np.log1p(X)
    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"cell_type": ["A"] * 200 + ["B"] * 400}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(n_genes)]),
        obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)},
    )
    bundle = Bundle(orrery.build(adata, tmp_path / "null.orrery"))
    try:
        atlas = bundle.primary_atlas()
        sel_a = np.arange(200, dtype="<u4")
        sel_b = np.arange(200, 450, dtype="<u4")
        for other in (None, sel_b):
            res = analysis.markers(bundle, atlas, sel_a, other, top_n=n_genes)
            all_m = {m["gene"]: m for m in res["markers"] + res["downregulated"]}
            ref_pvals = []
            tested_genes = []
            b_idx = np.arange(200, n_obs) if other is None else sel_b
            expected_nonzero_diff = 0
            for g in range(n_genes):
                col = bundle.genes.dense_column(g).astype(np.float64)
                if np.count_nonzero(col[sel_a]) + np.count_nonzero(col[b_idx]) < 3:
                    continue
                t_ref, p_ref = sp_stats.ttest_ind(col[sel_a], col[b_idx], equal_var=False)
                if np.isnan(p_ref):
                    p_ref = 1.0
                ref_pvals.append(p_ref)
                tested_genes.append((f"G{g}", t_ref, p_ref))
                if float(col[sel_a].mean()) != float(col[b_idx].mean()):
                    expected_nonzero_diff += 1
            assert res["n_genes_tested"] == len(tested_genes)
            assert len(all_m) == expected_nonzero_diff
            ref_fdr = _bh_reference(np.asarray(ref_pvals))
            got_pvals = []
            got_fdrs = []
            for idx_ref, (gname, t_ref, p_ref) in enumerate(tested_genes):
                if gname not in all_m:
                    continue
                m = all_m[gname]
                assert np.isclose(m["t_stat"], t_ref, rtol=1e-10, atol=1e-12)
                assert np.isclose(m["pval"], p_ref, rtol=1e-10, atol=1e-12)
                assert np.isclose(m["fdr"], ref_fdr[idx_ref], rtol=1e-10, atol=1e-12)
                got_pvals.append(m["pval"])
                got_fdrs.append(m["fdr"])
            got_pvals_arr = np.asarray(got_pvals)
            got_fdrs_arr = np.asarray(got_fdrs)
            assert len(got_pvals_arr) > 50
            assert float(np.mean(got_pvals_arr < 0.05)) < 0.12
            assert int(np.sum(got_fdrs_arr < 0.05)) == 0
    finally:
        bundle.close()


def test_markers_nan_and_inf_genes_never_rank_as_zero_var_markers(tmp_path: Path):
    """Non-finite values in the gene store (NaN/Inf) must never trigger zero_var_diff
    (t=+inf, p=0.0), and the no-copy 1-vs-rest path must match explicit two-group mode."""
    n_a, n_b = 16, 48
    n = n_a + n_b
    rng = np.random.default_rng(7)
    X = np.zeros((n, 6), dtype=np.float32)
    X[:n_a, 0] = 3.0                                         # CONST_PERFECT
    X[:4, 1] = 2.0
    X[n_a : n_a + 12, 1] = 1.5  # NAN_A (corrupted to NaN below)
    X[:8, 2] = 2.0
    X[n_a : n_a + 4, 2] = 1.5  # NAN_B (corrupted to NaN below)
    X[:4, 3] = 2.0
    X[n_a : n_a + 6, 3] = 1.0  # INF_A (corrupted to +inf below)
    X[:n_a, 4] = rng.uniform(2.0, 4.0, size=n_a).astype(np.float32)
    X[n_a : n_a + 20, 4] = rng.uniform(0.1, 0.8, size=20).astype(np.float32)
    X[n_a : n_a + 15, 5] = rng.uniform(1.0, 2.5, size=15).astype(np.float32)

    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"cell_type": pd.Categorical(["A"] * n_a + ["B"] * n_b)}, index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=["CONST_PERFECT", "NAN_A", "NAN_B", "INF_A", "SPARSE_UP", "ONLY_B"]),
        obsm={"X_umap": rng.normal(size=(n, 2)).astype(np.float32)},
    )
    bdir = orrery.build(adata, tmp_path / "nan_guard.orrery")
    bundle = Bundle(bdir)
    try:
        atlas = bundle.primary_atlas()
        # Inject real NaN / +inf into gstore.data in memory (exact stored CSC layout)
        gstore = bundle.genes
        corrupted = gstore.data.copy()
        for g_idx, bad_val in ((1, np.nan), (2, np.nan), (3, np.inf)):
            a0, a1 = int(gstore.indptr[g_idx]), int(gstore.indptr[g_idx + 1])
            corrupted[a0 if g_idx != 2 else a1 - 1] = bad_val
        gstore.data = corrupted

        sel_a = np.arange(n_a, dtype="<u4")
        sel_b = np.arange(n_a, n, dtype="<u4")
        res_rest = analysis.markers(bundle, atlas, sel_a, top_n=20)
        res_explicit = analysis.markers(bundle, atlas, sel_a, sel_b, top_n=20)
    finally:
        bundle.close()

    up_genes = [m["gene"] for m in res_rest["markers"]]
    dn_genes = [m["gene"] for m in res_rest["downregulated"]]
    for bad in ("NAN_A", "NAN_B", "INF_A"):
        assert bad not in up_genes, f"Corrupt gene {bad} leaked into markers: {res_rest['markers']}"
        assert bad not in dn_genes, f"Corrupt gene {bad} leaked into downregulated: {res_rest['downregulated']}"
    assert "CONST_PERFECT" in up_genes
    assert "SPARSE_UP" in up_genes
    assert "ONLY_B" in dn_genes
    for key in ("markers", "downregulated"):
        assert [m["gene"] for m in res_rest[key]] == [m["gene"] for m in res_explicit[key]]
        for a, b in zip(res_rest[key], res_explicit[key]):
            for field in ("log2fc", "t_stat", "pval", "fdr", "pct_a", "pct_b", "mean_a", "mean_b"):
                if math.isinf(a[field]):
                    assert a[field] == b[field]
                else:
                    assert math.isclose(a[field], b[field], rel_tol=1e-12, abs_tol=1e-14)

    # Crucial: on buggy main, NAN_A/NAN_B/INF_A got pval=0.0, inflating ranks and making
    # SPARSE_UP's BH-FDR spuriously smaller (p * 6 / 5 instead of p * 6 / 2). Verify exact BH-FDR!
    by_g = {m["gene"]: m for m in res_rest["markers"] + res_rest["downregulated"]}
    # Ranks among 6 tested genes: CONST_PERFECT (p=0, rank 1), SPARSE_UP (rank 2), ONLY_B (rank 3), NAN_A/NAN_B/INF_A (p=1.0)
    assert by_g["SPARSE_UP"]["pval"] > 0.0
    p_all_expected = np.array([0.0, 1.0, 1.0, 1.0, by_g["SPARSE_UP"]["pval"], by_g["ONLY_B"]["pval"]])
    fdr_ref = _bh_reference(p_all_expected)
    assert math.isclose(by_g["SPARSE_UP"]["fdr"], float(fdr_ref[4]), rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(by_g["ONLY_B"]["fdr"], float(fdr_ref[5]), rel_tol=1e-12, abs_tol=1e-15)


def test_markers_small_group_zero_var_exact_permutation_pval(tmp_path: Path):
    """Constant-within-group separation on tiny groups (3 vs 3) uses exact 2/C(n_a+n_b, n_a) p-value."""
    rng = np.random.default_rng(7)
    n, g = 6, 40
    X = rng.integers(0, 2, size=(n, g)).astype(np.float32)
    X[:3, 0] = 1.0
    X[3:, 0] = 0.0
    ad_obj = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"grp": pd.Categorical(["A"] * 3 + ["B"] * 3)}),
        var=pd.DataFrame(index=[f"G{i}" for i in range(g)]),
        obsm={"X_umap": rng.normal(size=(n, 2)).astype(np.float32)},
    )
    bundle_dir = orrery.build(ad_obj, tmp_path / "tiny_zv.orrery")
    bundle = Bundle(bundle_dir)
    try:
        atlas = bundle.primary_atlas()
        res = analysis.markers(bundle, atlas, np.array([0, 1, 2], dtype="<u4"), top_n=g)
        by_gene = {m["gene"]: m for m in res["markers"] + res["downregulated"]}
        assert math.isinf(by_gene["G0"]["t_stat"])
        assert math.isclose(by_gene["G0"]["pval"], 2.0 / 20.0, rel_tol=1e-12)
        assert all(m["fdr"] >= 0.05 for m in by_gene.values())
    finally:
        bundle.close()
