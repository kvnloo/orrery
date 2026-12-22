"""Regression tests for .h5ad / AnnData ingest edge cases."""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

import orrery
from orrery.bundle import Bundle
from orrery.ingest import _quick_pca, inspect_source
from orrery.pyramid import normalize_coords


def test_quick_pca_small_and_degenerate_inputs(tmp_path: Path):
    rng = np.random.default_rng(0)

    # 1 cell, 1 gene, no 2D layout
    a1 = ad.AnnData(
        X=np.array([[10.0]], dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A"]}, index=["c0"]),
        var=pd.DataFrame(index=["G0"]),
    )
    b1 = Bundle(orrery.build(a1, tmp_path / "one_no2d.orrery"))
    assert b1.cells == 1
    assert b1.primary_atlas().xy.shape == (1, 2)
    assert np.isfinite(b1.primary_atlas().xy).all()
    b1.close()

    # 2 cells, 10 genes, no 2D layout
    a2 = ad.AnnData(
        X=rng.normal(size=(2, 10)).astype(np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B"]}, index=["c0", "c1"]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(10)]),
    )
    b2 = Bundle(orrery.build(a2, tmp_path / "two_no2d.orrery"))
    assert b2.cells == 2
    assert b2.primary_atlas().xy.shape == (2, 2)
    assert np.isfinite(b2.primary_atlas().xy).all()
    b2.close()

    # 20 cells, 1 gene, no 2D layout
    a1g = ad.AnnData(
        X=np.arange(20, dtype=np.float32).reshape(20, 1),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 10}, index=[f"c{i}" for i in range(20)]),
        var=pd.DataFrame(index=["G0"]),
    )
    b1g = Bundle(orrery.build(a1g, tmp_path / "one_gene.orrery"))
    assert b1g.cells == 20
    assert b1g.primary_atlas().xy.shape == (20, 2)
    assert np.isfinite(b1g.primary_atlas().xy).all()
    b1g.close()

    # Sparse raw-count X (> 30) containing NaN and Inf, no 2D layout
    X_sp = sp.csr_matrix((rng.poisson(2.0, (40, 20)) * 20).astype(np.float32))
    X_sp.data[0] = np.nan
    X_sp.data[1] = np.inf
    a_nan = ad.AnnData(
        X=X_sp,
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 20}, index=[f"c{i}" for i in range(40)]),
    )
    b_nan = Bundle(orrery.build(a_nan, tmp_path / "sp_nan.orrery"))
    assert b_nan.cells == 40
    assert np.isfinite(b_nan.primary_atlas().xy).all()
    b_nan.close()

    # Dense X with > 512 genes exercises deterministic svds path
    X_wide = rng.normal(size=(30, 600)).astype(np.float32)
    a_wide = ad.AnnData(
        X=X_wide,
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 15}, index=[f"c{i}" for i in range(30)]),
    )
    bw1 = Bundle(orrery.build(a_wide, tmp_path / "wide1.orrery", gene_index=False))
    bw2 = Bundle(orrery.build(a_wide, tmp_path / "wide2.orrery", gene_index=False))
    assert np.array_equal(bw1.primary_atlas().xy, bw2.primary_atlas().xy)
    bw1.close()
    bw2.close()


def test_ingest_x_none_with_raw_x_fallback(tmp_path: Path):
    rng = np.random.default_rng(1)
    a_raw = ad.AnnData(
        X=rng.poisson(2.0, (30, 10)).astype(np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 15}, index=[f"c{i}" for i in range(30)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(10)]),
    )
    a_raw.raw = a_raw.copy()
    a_raw.X = None

    b = Bundle(orrery.build(a_raw, tmp_path / "raw_only.orrery"))
    try:
        assert b.cells == 30
        assert "pca" in b.spaces
        assert b.spaces["pca"].source_key == "raw.X"
        assert b.genes is not None and b.genes.n_genes == 10
    finally:
        b.close()

    # Backed sparse .h5ad using X must record source_key == "X" (not "raw.X")
    a_backed = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(2.0, (30, 10)).astype(np.float32)),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 15}, index=[f"c{i}" for i in range(30)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(10)]),
    )
    h5_backed = tmp_path / "backed_x.h5ad"
    a_backed.write_h5ad(h5_backed)
    b_backed = Bundle(orrery.build(h5_backed, tmp_path / "backed_x.orrery", gene_index=False))
    try:
        assert b_backed.spaces["pca"].source_key == "X"
    finally:
        b_backed.close()

    # Closed backed AnnData (e.g. after write_h5ad) must reopen before checking "X" in adata.file
    a_closed = ad.read_h5ad(h5_backed, backed="r")
    a_closed.file.close()
    assert not a_closed.file.is_open
    b_closed = None
    try:
        b_closed = Bundle(orrery.build(a_closed, tmp_path / "closed_backed_x.orrery"))
        assert b_closed.genes is not None
        assert b_closed.genes.meta["source_slot"] == "X"
    finally:
        if b_closed is not None:
            b_closed.close()
        if a_closed.file.is_open:
            a_closed.file.close()

    # Backed .h5ad on disk with no X group and populated raw.X
    h5_no_x_raw = tmp_path / "no_x_raw.h5ad"
    a_raw_disk = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(2.0, (30, 10)).astype(np.float32)),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 15}, index=[f"c{i}" for i in range(30)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(10)]),
    )
    a_raw_disk.raw = a_raw_disk.copy()
    a_raw_disk.write_h5ad(h5_no_x_raw)
    with h5py.File(h5_no_x_raw, "r+") as fh:
        del fh["X"]
    assert inspect_source(h5_no_x_raw)["has_expression"] is True
    b_no_x_raw = Bundle(orrery.build(h5_no_x_raw, tmp_path / "no_x_raw.orrery"))
    try:
        assert b_no_x_raw.cells == 30
        assert b_no_x_raw.spaces["pca"].source_key == "raw.X"
        assert b_no_x_raw.genes is not None and b_no_x_raw.genes.n_genes == 10
    finally:
        b_no_x_raw.close()

    # Backed .h5ad on disk with no X group, precomputed layout+space, and gene_index=False
    h5_emb_only = tmp_path / "emb_only.h5ad"
    a_emb = ad.AnnData(
        X=sp.csr_matrix((30, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 15}, index=[f"c{i}" for i in range(30)]),
        obsm={
            "X_umap": rng.normal(size=(30, 2)).astype(np.float32),
            "X_pca": rng.normal(size=(30, 8)).astype(np.float32),
        },
    )
    a_emb.write_h5ad(h5_emb_only)
    with h5py.File(h5_emb_only, "r+") as fh:
        del fh["X"]
    assert inspect_source(h5_emb_only)["has_expression"] is False
    b_emb = Bundle(orrery.build(h5_emb_only, tmp_path / "emb_only.orrery", gene_index=False))
    try:
        assert b_emb.cells == 30
        assert "umap" in b_emb.layouts and "pca" in b_emb.spaces
        assert b_emb.genes is None
    finally:
        b_emb.close()

    # AnnData view build succeeds cleanly when expression is used for PCA and gene store
    a_full = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(1.5, (40, 10)).astype(np.float32)),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 20}, index=[f"c{i}" for i in range(40)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(10)]),
    )
    mask = np.arange(40) < 24
    b_view = Bundle(orrery.build(a_full[mask], tmp_path / "view.orrery"))
    try:
        assert b_view.cells == 24
        assert b_view.genes is not None and b_view.genes.n_genes == 10
    finally:
        b_view.close()


def test_ingest_obs_duplicate_columns_and_unassigned_dedup(tmp_path: Path):
    rng = np.random.default_rng(2)
    n = 50
    cat_vals = pd.Categorical(["T cell", "Unassigned", None, "B cell", np.nan] * 10)
    adata = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(1.0, (n, 8)).astype(np.float32)),
        obs=pd.DataFrame({"cell_type": cat_vals}, index=[f"c{i}" for i in range(n)]),
        obsm={"X_umap": rng.normal(size=(n, 2)).astype(np.float32)},
    )
    b = Bundle(orrery.build(adata, tmp_path / "unassigned.orrery", gene_index=False))
    try:
        names = b.primary_atlas().fields["cell_type"]["names"]
        assert names.count("Unassigned") == 1
        assert set(names) == {"T cell", "B cell", "Unassigned"}
    finally:
        b.close()

    obs_dup = pd.DataFrame(
        [[1.0, "A"], [2.0, "B"]] * 25,
        columns=["dup", "dup"],
        index=[f"c{i}" for i in range(n)],
    )
    a_dup = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(1.0, (n, 8)).astype(np.float32)),
        obs=obs_dup,
        obsm={"X_umap": rng.normal(size=(n, 2)).astype(np.float32)},
    )
    b_dup = Bundle(orrery.build(a_dup, tmp_path / "dup_obs.orrery", gene_index=False))
    try:
        atlas = b_dup.primary_atlas()
        assert "dup" in atlas.meta["numeric"]
        assert "dup_2" in atlas.fields
    finally:
        b_dup.close()

    # requested_obs must preserve caller-specified column order
    a_ord = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(1.0, (n, 8)).astype(np.float32)),
        obs=pd.DataFrame(
            {"first": ["A", "B"] * 25, "second": ["X", "Y"] * 25},
            index=[f"c{i}" for i in range(n)],
        ),
        obsm={"X_umap": rng.normal(size=(n, 2)).astype(np.float32)},
    )
    b_ord = Bundle(orrery.build(a_ord, tmp_path / "ord_obs.orrery", obs=["second", "first"], gene_index=False))
    try:
        assert list(b_ord.primary_atlas().fields.keys()) == ["second", "first"]
    finally:
        b_ord.close()


def test_ingest_sparse_obsm_layouts_and_spaces(tmp_path: Path):
    rng = np.random.default_rng(3)
    n = 40
    a_sp = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(1.0, (n, 8)).astype(np.float32)),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 20}, index=[f"c{i}" for i in range(n)]),
        obsm={
            "X_umap": sp.csr_matrix(rng.normal(size=(n, 2)).astype(np.float32)),
            "X_pca": sp.csr_matrix(rng.normal(size=(n, 8)).astype(np.float32)),
        },
    )
    b = Bundle(orrery.build(a_sp, tmp_path / "sparse_obsm.orrery", gene_index=False))
    try:
        assert "umap" in b.layouts
        assert "pca" in b.spaces
        assert b.spaces["pca"].dimensions == 8
        assert np.isfinite(b.primary_atlas().xy).all()
    finally:
        b.close()

    # Sparse obsm high-D space with non-negative values > 30 must skip raw-count normalization
    sp_pca = sp.csr_matrix(rng.uniform(40.0, 80.0, size=(n, 8)).astype(np.float32))
    a_sp_no2d = ad.AnnData(
        X=sp.csr_matrix((n, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 20}, index=[f"c{i}" for i in range(n)]),
        obsm={"X_pca": sp_pca},
    )
    b_sp_no2d = Bundle(orrery.build(a_sp_no2d, tmp_path / "sparse_obsm_no2d.orrery", gene_index=False))
    try:
        got_xy = b_sp_no2d.primary_atlas().xy
        unnorm_xy, _, _, _ = normalize_coords(_quick_pca(sp_pca, n, 2, normalize=False), tmp_path / "unnorm.npy")
        norm_xy, _, _, _ = normalize_coords(_quick_pca(sp_pca, n, 2, normalize=True), tmp_path / "norm.npy")
        assert np.array_equal(got_xy, unnorm_xy)
        assert not np.allclose(got_xy, norm_xy, atol=1e-4)
    finally:
        b_sp_no2d.close()
