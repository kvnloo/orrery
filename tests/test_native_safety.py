"""Regression tests for native C++17 memory safety, zoom/offset guards, and boundary parity."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orrery import _fallback as FB
from orrery import _kernels as K
from orrery import pyramid, viewport


def test_rasterize_rejects_uint32_offset_overflow():
    pix = np.zeros((256, 256, 3), dtype=np.uint8)
    vtx = np.zeros(1, dtype=pyramid.VTX)
    assert FB.rasterize(pix, vtx, 0xFFFFFFFF, 0, 256, 1.32, 1.4) == -1
    assert FB.rasterize(pix, vtx, 0, 0xFFFFFFFF, 256, 1.32, 1.4) == -1
    assert FB.rasterize(pix, vtx, -1, 0, 256, 1.32, 1.4) == -1
    if K.NATIVE_AVAILABLE:
        assert K.rasterize(pix, vtx, 0xFFFFFFFF, 0, 256, 1.32, 1.4) == -1
        assert K.rasterize(pix, vtx, 0, 0xFFFFFFFF, 256, 1.32, 1.4) == -1
        assert K.rasterize(pix, vtx, -1, 0, 256, 1.32, 1.4) == -1
        assert K.rasterize(pix, vtx, 0, -1, 256, 1.32, 1.4) == -1


def test_summarize_empty_input_and_large_distance():
    # n=0 with zero-length stats must not read stats[0]
    xy0 = np.zeros((0, 2), dtype="<f4")
    codes0 = np.zeros(0, dtype="<u2")
    st0 = np.zeros((0, 6), dtype="<f8")
    nr0 = np.zeros(0, dtype="<u4")
    FB.summarize(xy0, codes0, None, None, st0, nr0)
    if K.NATIVE_AVAILABLE:
        K.summarize(xy0, codes0, None, None, st0, nr0)

    # Large distances (> 1e30) must still select the true nearest row (no 1e30 sentinel cap)
    xy = np.array([[0.0, 0.0], [1e17, 0.0], [4e16, 0.0]], dtype="<f4")
    codes = np.array([0, 0, 0], dtype="<u2")
    st_f = np.zeros((1, 6), dtype="<f8")
    nr_f = np.zeros(1, dtype="<u4")
    FB.summarize(xy, codes, None, None, st_f, nr_f)
    assert nr_f[0] == 2
    assert np.isfinite(st_f[0, 5]) and st_f[0, 5] > 1e30

    if K.NATIVE_AVAILABLE:
        st_k = np.zeros((1, 6), dtype="<f8")
        nr_k = np.zeros(1, dtype="<u4")
        K.summarize(xy, codes, None, None, st_k, nr_k)
        assert nr_k[0] == nr_f[0] == 2
        assert np.isclose(st_k[0, 5], st_f[0, 5], rtol=1e-6)


def test_encode_and_spatial_bins_reject_invalid_zoom():
    xy = np.array([[0.5, 0.5]], dtype="<f4")
    keys = np.array([0], dtype="<u8")
    order = np.array([0], dtype="<u4")
    pal = np.array([0xFFFFFFFF], dtype="<u4")
    codes = np.array([0], dtype="<u2")
    vals = np.array([1.0], dtype="<f4")
    ramp = np.arange(256, dtype="<u4")
    out = np.empty(1, dtype=pyramid.VTX)

    for mod in (FB, K) if K.NATIVE_AVAILABLE else (FB,):
        for bad_z in (-1, 15, 17):
            with pytest.raises(ValueError, match="Zoom level"):
                mod.encode(keys, order, xy, pal, codes, None, None, bad_z, 0, 0, False, out)
            with pytest.raises(ValueError, match="Zoom level"):
                mod.encode_numeric(keys, order, xy, ramp, vals, None, None, bad_z, 0, 0, False, 0.0, 1.0, out)
            with pytest.raises(ValueError, match="Zoom level"):
                mod.spatial_bins(keys, order, xy, codes, pal, None, bad_z, 0, 0, out)

    if K.NATIVE_AVAILABLE:
        dummy_u4 = np.zeros(2, dtype="<u4")
        dummy_b = np.ones(1, dtype=np.uint8)
        with pytest.raises(ValueError, match="Zoom level"):
            K.filtered_color(dummy_u4, dummy_u4, dummy_b, pal, 15, 0, 0, out, order, codes)
        with pytest.raises(ValueError, match="Zoom level"):
            K.filter_density(None, None, codes, keys, 15, dummy_b, pal, out)


def test_morton_build_nonfinite_parity():
    xy = np.array([[np.nan, 0.5], [0.5, np.inf], [-np.inf, np.nan], [0.25, 0.75]], dtype="<f4")
    k_f, o_f = np.empty(4, dtype="<u8"), np.empty(4, dtype="<u4")
    assert FB.build(xy, k_f, o_f) == 0
    if K.NATIVE_AVAILABLE:
        k_k, o_k = np.empty(4, dtype="<u8"), np.empty(4, dtype="<u4")
        assert K.build(xy, k_k, o_k) == 0
        assert np.array_equal(k_k, k_f)
        assert np.array_equal(o_k, o_f)


def test_summarize_zero_weight_categories_parity():
    xy = np.array([[0.1, 0.2], [0.9, 0.8], [0.4, 0.6]], dtype="<f4")
    codes = np.array([0, 1, 1], dtype="<u2")
    w = np.array([0, 2, 1], dtype="<u4")
    st_f = np.zeros((2, 6), dtype="<f8")
    nr_f = np.zeros(2, dtype="<u4")
    FB.summarize(xy, codes, w, None, st_f, nr_f)
    assert st_f[0, 0] == 0.0 and st_f[0, 5] == 0.0 and nr_f[0] == 0
    assert st_f[1, 0] == 3.0 and np.isfinite(st_f[1, 5])
    if K.NATIVE_AVAILABLE:
        st_k = np.zeros((2, 6), dtype="<f8")
        nr_k = np.zeros(2, dtype="<u4")
        K.summarize(xy, codes, w, None, st_k, nr_k)
        assert np.allclose(st_k, st_f, rtol=1e-12, atol=1e-12)
        assert np.array_equal(nr_k, nr_f)

    # All-zero weights must leave both stats and nearest untouched
    w0 = np.zeros(3, dtype="<u4")
    st_z = np.zeros((2, 6), dtype="<f8")
    nr_z = np.zeros(2, dtype="<u4")
    FB.summarize(xy, codes, w0, None, st_z, nr_z)
    assert np.all(st_z == 0.0) and np.all(nr_z == 0)
    if K.NATIVE_AVAILABLE:
        st_zk = np.zeros((2, 6), dtype="<f8")
        nr_zk = np.zeros(2, dtype="<u4")
        K.summarize(xy, codes, w0, None, st_zk, nr_zk)
        assert np.all(st_zk == 0.0) and np.all(nr_zk == 0)


def test_spatial_bins_and_filtered_color_handle_nan_coords():
    xy = np.array([[np.nan, 0.5], [0.5, np.inf], [-np.inf, 0.25]], dtype="<f4")
    keys = np.array([0, 1, 2], dtype="<u8")
    order = np.array([0, 1, 2], dtype="<u4")
    codes = np.array([0, 0, 0], dtype="<u2")
    pal = np.array([0xFFFFFFFF], dtype="<u4")
    out_f = np.empty(3, dtype=pyramid.VTX)
    cnt_f = FB.spatial_bins(keys, order, xy, codes, pal, None, 0, 0, 0, out_f)
    assert cnt_f == 1
    assert out_f[0]["x"] == 0 and out_f[0]["y"] == 65535
    if K.NATIVE_AVAILABLE:
        out_k = np.empty(3, dtype=pyramid.VTX)
        cnt_k = K.spatial_bins(keys, order, xy, codes, pal, None, 0, 0, 0, out_k)
        assert cnt_k == cnt_f
        assert int(out_k[0]["x"]) == int(out_f[0]["x"])
        assert int(out_k[0]["y"]) == int(out_f[0]["y"])

        run_dt = np.dtype([("first", "<u4"), ("start", "<u4")])
        sum_dt = np.dtype([("n", "<u4"), ("signature", "<u2"), ("pad", "<u2"), ("x", "<f8"), ("y", "<f8")])
        spans = np.zeros(65537, dtype=run_dt)
        spans[1:] = (1, 1)
        rows = np.zeros(1, dtype=sum_dt)
        rows[0] = (1, 0, 0, np.nan, np.inf)
        allow = np.ones(1, dtype=np.uint8)
        sig = np.zeros(1, dtype="<u2")
        out_fc = np.empty(1, dtype=pyramid.VTX)
        cnt_fc = K.filtered_color(spans, rows, allow, pal, 0, 0, 0, out_fc, order[:1], sig)
        assert cnt_fc == 1
        assert int(out_fc[0]["x"]) == 0 and int(out_fc[0]["y"]) == 65535


def test_viewport_query_includes_points_at_exact_right_bottom_boundary(tmp_path: Path):
    if not K.NATIVE_AVAILABLE:
        pytest.skip("Prefix-sum viewport index requires native C++17 extension")

    n = 2500
    rng = np.random.default_rng(1)
    xy = np.zeros((n, 2), dtype="<f4")
    xy[: n - 2] = rng.uniform(0.05, 0.95, (n - 2, 2))
    xy[-2] = [1.0, 0.5]
    xy[-1] = [0.5, 1.0]

    np.save(tmp_path / "xy.npy", xy)
    keys = np.empty(n, dtype="<u8")
    order = np.empty(n, dtype="<u4")
    assert K.build(xy, keys, order) == 0
    np.save(tmp_path / "keys.npy", keys)
    np.save(tmp_path / "order.npy", order)
    np.save(tmp_path / "col_c.npy", np.zeros(n, dtype="<u2"))
    meta = {
        "id": "edge",
        "rev": "edge_rev",
        "row_rev": "edge_rev",
        "rows": n,
        "cells": n,
        "fields": {"c": pyramid.make_field("c", ["A"])},
        "default": "c",
        "numeric": {},
        "summary": {},
    }
    atlas = pyramid.Atlas(meta, tmp_path, tmp_path)
    try:
        viewport.build(atlas, ["c"])
        for bounds in ([1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]):
            sel = atlas.select(bounds)
            vp = viewport.query(atlas, ["c"], bounds)
            assert vp is not None
            assert vp["cells"] == len(sel) == 1
    finally:
        atlas.close()
