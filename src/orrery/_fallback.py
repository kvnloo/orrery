"""Pure-NumPy fallback implementations of Orrery's spatial and raster kernels.

Used automatically when the optional C++17 extension is unavailable or when
``ORRERY_PURE_PYTHON=1`` is set.
"""
from __future__ import annotations

import numpy as np

UINT_MAX = (1 << 32) - 1
_RGB_LUT = (np.arange(256, dtype=np.float32) / 255.0) ** 1.36
_E = np.log2(np.arange(65536, dtype=np.float32) + 1.0)
_POWER_LUT = np.minimum(2.1, 0.075 + 0.047 * _E + 0.0085 * _E * _E).astype(np.float32)


def _spread(v: np.ndarray) -> np.ndarray:
    x = v.astype(np.uint64, copy=True)
    x = (x | (x << np.uint64(16))) & np.uint64(0x0000FFFF0000FFFF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x00FF00FF00FF00FF)
    x = (x | (x << np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    x = (x | (x << np.uint64(2))) & np.uint64(0x3333333333333333)
    x = (x | (x << np.uint64(1))) & np.uint64(0x5555555555555555)
    return x


def _uninterleave(v: np.ndarray) -> np.ndarray:
    x = v.astype(np.uint32, copy=True)
    x &= np.uint32(0x55555555)
    x = (x | (x >> np.uint32(1))) & np.uint32(0x33333333)
    x = (x | (x >> np.uint32(2))) & np.uint32(0x0F0F0F0F)
    x = (x | (x >> np.uint32(4))) & np.uint32(0x00FF00FF)
    return (x | (x >> np.uint32(8))) & np.uint32(0x0000FFFF)


def _quant(a: np.ndarray) -> np.ndarray:
    v = a.astype(np.float64, copy=True)
    v *= 16777216.0
    np.fmax(v, 0.0, out=v)
    np.fmin(v, 16777215.0, out=v)
    return v.astype(np.uint32)


def build(xy: np.ndarray, keys: np.ndarray, order: np.ndarray) -> int:
    qx = _quant(xy[:, 0])
    qy = _quant(xy[:, 1])
    raw = _spread(qx) | (_spread(qy) << np.uint64(1))
    idx = np.argsort(raw, kind="stable").astype(np.uint32)
    keys[:] = raw[idx]
    order[:] = idx
    return 0


def _coord(val: np.ndarray) -> np.ndarray:
    v = np.array(val, dtype=np.float64, copy=True)
    v *= 65536.0
    np.fmax(v, 0.0, out=v)
    np.fmin(v, 65535.0, out=v)
    return v.astype(np.uint16)


def encode(
    keys: np.ndarray,
    rows: np.ndarray,
    xy: np.ndarray,
    colors: np.ndarray,
    ids: np.ndarray | None,
    keep: np.ndarray | None,
    weights: np.ndarray | None,
    z: int,
    tx: int,
    ty: int,
    leaf: bool,
    out: np.ndarray,
) -> int:
    if not (0 <= z <= 14):
        raise ValueError("Zoom level must be in 0..14")
    n = len(rows)
    if n == 0:
        return 0
    r = rows
    k = keys
    if keep is not None:
        m = keep[r] != 0
        if not np.any(m):
            return 0
        r = r[m]
        k = k[m]
    w = weights[r].astype(np.float64) if weights is not None else np.ones(len(r), dtype=np.float64)
    if weights is not None:
        nz = w > 0
        if not np.any(nz):
            return 0
        r = r[nz]
        k = k[nz]
        w = w[nz]
    scale = float(1 << z)
    col = colors[ids[r]] if ids is not None else colors[r]
    if leaf:
        used = len(r)
        out["x"][:used] = _coord(xy[r, 0].astype(np.float64) * scale - tx)
        out["y"][:used] = _coord(xy[r, 1].astype(np.float64) * scale - ty)
        out["rgba"][:used] = col
        out["mass"][:used] = w.astype(np.uint32)
        out["row"][:used] = r
        return used

    shift = np.uint64(32 - 2 * z)
    bins = k >> shift
    starts = np.r_[0, np.flatnonzero(bins[1:] != bins[:-1]) + 1]
    used = len(starts)
    counts = np.diff(np.r_[starts, len(r)])
    mass = np.add.reduceat(w, starts)
    sx = np.add.reduceat(xy[r, 0].astype(np.float64) * w, starts)
    sy = np.add.reduceat(xy[r, 1].astype(np.float64) * w, starts)
    cr = np.add.reduceat((col & 255).astype(np.float64) * w, starts)
    cg = np.add.reduceat(((col >> 8) & 255).astype(np.float64) * w, starts)
    cb = np.add.reduceat(((col >> 16) & 255).astype(np.float64) * w, starts)
    ca = np.add.reduceat(((col >> 24) & 255).astype(np.float64) * w, starts)

    def _q(ch: np.ndarray) -> np.ndarray:
        return np.clip(ch / mass + 0.5, 0.0, 255.0).astype(np.uint32)

    out["x"][:used] = _coord(sx / mass * scale - tx)
    out["y"][:used] = _coord(sy / mass * scale - ty)
    out["rgba"][:used] = _q(cr) | (_q(cg) << 8) | (_q(cb) << 16) | (_q(ca) << 24)
    out["mass"][:used] = mass.astype(np.uint32)
    out["row"][:used] = np.where(counts == 1, r[starts], np.uint32(UINT_MAX))
    return used


def encode_numeric(
    keys: np.ndarray,
    rows: np.ndarray,
    xy: np.ndarray,
    ramp: np.ndarray,
    values: np.ndarray,
    keep: np.ndarray | None,
    weights: np.ndarray | None,
    z: int,
    tx: int,
    ty: int,
    leaf: bool,
    low: float,
    high: float,
    out: np.ndarray,
) -> int:
    if not (0 <= z <= 14):
        raise ValueError("Zoom level must be in 0..14")
    n = len(rows)
    if n == 0:
        return 0
    r = rows
    k = keys
    if keep is not None:
        m = keep[r] != 0
        if not np.any(m):
            return 0
        r = r[m]
        k = k[m]
    w = weights[r].astype(np.float64) if weights is not None else np.ones(len(r), dtype=np.float64)
    if weights is not None:
        nz = w > 0
        if not np.any(nz):
            return 0
        r = r[nz]
        k = k[nz]
        w = w[nz]
    scale = float(1 << z)
    vals = values[r].astype(np.float64)
    fin = np.isfinite(vals)
    span = max(1e-12, high - low)

    if leaf:
        used = len(r)
        out["x"][:used] = _coord(xy[r, 0].astype(np.float64) * scale - tx)
        out["y"][:used] = _coord(xy[r, 1].astype(np.float64) * scale - ty)
        rgba = np.full(used, np.uint32(0x33635446), dtype=np.uint32)
        if np.any(fin):
            idx = np.clip((vals[fin] - low) / span * 255.0 + 0.5, 0.0, 255.0).astype(np.intp)
            rgba[fin] = (ramp[idx] & np.uint32(0xFFFFFF)) | (np.uint32(255) << np.uint32(24))
        out["rgba"][:used] = rgba
        out["mass"][:used] = w.astype(np.uint32)
        out["row"][:used] = r
        return used

    shift = np.uint64(32 - 2 * z)
    bins = k >> shift
    starts = np.r_[0, np.flatnonzero(bins[1:] != bins[:-1]) + 1]
    used = len(starts)
    counts = np.diff(np.r_[starts, len(r)])
    mass = np.add.reduceat(w, starts)
    valid = np.add.reduceat(np.where(fin, w, 0.0), starts)
    total = np.add.reduceat(np.where(fin, vals * w, 0.0), starts)
    sx = np.add.reduceat(xy[r, 0].astype(np.float64) * w, starts)
    sy = np.add.reduceat(xy[r, 1].astype(np.float64) * w, starts)

    rgba = np.full(used, np.uint32(0x33635446), dtype=np.uint32)
    has_v = valid > 0
    if np.any(has_v):
        mean_v = total[has_v] / valid[has_v]
        idx = np.clip((mean_v - low) / span * 255.0 + 0.5, 0.0, 255.0).astype(np.intp)
        alpha = (50.0 + 205.0 * valid[has_v] / mass[has_v] + 0.5).astype(np.uint32)
        rgba[has_v] = (ramp[idx] & np.uint32(0xFFFFFF)) | (alpha << np.uint32(24))

    out["x"][:used] = _coord(sx / mass * scale - tx)
    out["y"][:used] = _coord(sy / mass * scale - ty)
    out["rgba"][:used] = rgba
    out["mass"][:used] = mass.astype(np.uint32)
    out["row"][:used] = np.where(counts == 1, r[starts], np.uint32(UINT_MAX))
    return used


def select_rows(
    xy: np.ndarray,
    rows: np.ndarray | None,
    keep: np.ndarray | None,
    bounds: np.ndarray,
    polygon: np.ndarray | None,
    out: np.ndarray,
) -> int:
    cand = rows if rows is not None else np.arange(len(xy), dtype=np.uint32)
    if len(cand) == 0:
        return 0
    if keep is not None:
        cand = cand[keep[cand] != 0]
        if len(cand) == 0:
            return 0
    pts = xy[cand]
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    m = (x >= bounds[0]) & (y >= bounds[1]) & (x <= bounds[2]) & (y <= bounds[3])
    cand = cand[m]
    if len(cand) == 0:
        return 0
    if polygon is not None and len(polygon) > 0:
        x = x[m]
        y = y[m]
        inside = np.zeros(len(cand), dtype=bool)
        k = len(polygon)
        px = polygon[:, 0]
        py = polygon[:, 1]
        for j in range(k):
            last = (j - 1) % k
            y1 = py[j]
            y2 = py[last]
            cond = (y1 > y) != (y2 > y)
            if np.any(cond):
                xi = (px[last] - px[j]) * (y[cond] - y1) / (y2 - y1) + px[j]
                inside[cond] ^= x[cond] < xi
        cand = cand[inside]
    n = len(cand)
    out[:n] = cand
    return n


def summarize(
    xy: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray | None,
    rows: np.ndarray | None,
    stats: np.ndarray,
    nearest: np.ndarray,
) -> None:
    cand = rows if rows is not None else np.arange(len(xy), dtype=np.uint32)
    if len(cand) == 0:
        return
    if weights is not None:
        cand = cand[weights[cand] != 0]
        if len(cand) == 0:
            return
        w = weights[cand].astype(np.float64)
    else:
        w = np.ones(len(cand), dtype=np.float64)
    m = len(stats)
    v = values[cand].astype(np.intp)
    x = xy[cand, 0].astype(np.float64)
    y = xy[cand, 1].astype(np.float64)
    stats[:, 0] += np.bincount(v, weights=w, minlength=m)
    stats[:, 1] += np.bincount(v, weights=w * x, minlength=m)
    stats[:, 2] += np.bincount(v, weights=w * y, minlength=m)
    stats[:, 3] += np.bincount(v, weights=w * x * x, minlength=m)
    stats[:, 4] += np.bincount(v, weights=w * y * y, minlength=m)
    pos = stats[:, 0] > 0
    stats[pos, 1:5] /= stats[pos, 0:1]
    stats[pos, 5] = np.inf

    dx = x - stats[v, 1]
    dy = y - stats[v, 2]
    d2 = dx * dx + dy * dy
    order = np.lexsort((cand, d2, v))
    v_s = v[order]
    first = np.r_[0, np.flatnonzero(v_s[1:] != v_s[:-1]) + 1]
    first = first[stats[v_s[first], 0] > 0]
    best_idx = order[first]
    nearest[v_s[first]] = cand[best_idx]
    stats[v_s[first], 5] = d2[best_idx]


def rasterize(
    pixels: np.ndarray,
    src: np.ndarray,
    off_x: int,
    off_y: int,
    side: int,
    factor: float,
    glow: float,
) -> int:
    n = len(src)
    if n == 0:
        return 0
    edge = pixels.shape[0]
    if off_x < 0 or off_y < 0 or side <= 0 or side > 1024 or side + off_x > edge or side + off_y > edge:
        return -1
    stride = side + 6
    sums = np.zeros((stride * stride, 3), dtype=np.float32)
    t = float(np.clip((glow - 1.1) / 2.2, 0.0, 1.0))
    cell = t * t * (3.0 - 2.0 * t)
    x = src["x"].astype(np.float32) * (side / 65536.0) + 2.5
    y = src["y"].astype(np.float32) * (side / 65536.0) + 2.5
    u = x.astype(np.intp)
    w = y.astype(np.intp)
    a = x - u
    b = y - w
    mass = np.minimum(src["mass"], np.uint32(65535)).astype(np.intp)
    rgba = src["rgba"]
    alpha = ((rgba >> np.uint32(24)) & np.uint32(255)).astype(np.float32) / 255.0
    power = ((1.0 - cell) * _POWER_LUT[mass] + cell * 0.94) * alpha * np.float32(factor)
    cr = _RGB_LUT[(rgba & np.uint32(255)).astype(np.intp)] * power
    cg = _RGB_LUT[((rgba >> np.uint32(8)) & np.uint32(255)).astype(np.intp)] * power
    cb = _RGB_LUT[((rgba >> np.uint32(16)) & np.uint32(255)).astype(np.intp)] * power
    col = np.stack((cr, cg, cb), axis=1)

    base = w * stride + u
    for off, wt in (
        (0, (1.0 - a) * (1.0 - b)),
        (1, a * (1.0 - b)),
        (stride, (1.0 - a) * b),
        (stride + 1, a * b),
    ):
        np.add.at(sums, base + off, col * wt[:, None])

    grid = sums.reshape(stride, stride, 3)[3 : 3 + side, 3 : 3 + side, :]
    lum = np.max(grid, axis=2, keepdims=True)
    p = np.float32(255.0) / (np.float32(0.89) + lum)
    out = np.minimum(255.0, p * grid + 0.5).astype(np.uint8)
    pixels[off_y : off_y + side, off_x : off_x + side, :] = out
    return 0


def pack8(points: np.ndarray, out: np.ndarray) -> tuple[int, int]:
    total = int(points["mass"].sum(dtype=np.uint64))
    raw = points.view(np.uint8).reshape(len(points), 16)
    out[:] = raw[:, :8]
    return (1 if total == len(points) else 0, total)


def density(
    rgb: np.ndarray,
    keys: np.ndarray,
    sorted_codes: np.ndarray,
    palette: np.ndarray,
    z: int,
    scale: float,
    cell: float,
) -> int:
    n = len(keys)
    if n == 0 or z < 0 or z > 14:
        return -1
    shift = np.uint64(32 - 2 * z)
    bins = ((keys >> shift) & np.uint64(65535)).astype(np.uint32)
    starts = np.r_[0, np.flatnonzero(bins[1:] != bins[:-1]) + 1]
    cnt = np.diff(np.r_[starts, n]).astype(np.uint32)
    ubins = bins[starts]
    cols = palette[sorted_codes]
    sr = np.add.reduceat((cols & np.uint32(255)).astype(np.uint64), starts)
    sg = np.add.reduceat(((cols >> np.uint32(8)) & np.uint32(255)).astype(np.uint64), starts)
    sb = np.add.reduceat(((cols >> np.uint32(16)) & np.uint32(255)).astype(np.uint64), starts)
    half = cnt.astype(np.uint64) >> np.uint64(1)
    rr = _RGB_LUT[((sr + half) // cnt).astype(np.intp)]
    gg = _RGB_LUT[((sg + half) // cnt).astype(np.intp)]
    bb = _RGB_LUT[((sb + half) // cnt).astype(np.intp)]
    intensity = ((1.0 - cell) * _POWER_LUT[np.minimum(cnt, 65535).astype(np.intp)] + cell * 0.94) * scale
    mx = np.maximum(rr, np.maximum(gg, bb))
    q = 255.0 * intensity / (0.89 + intensity * mx)
    ux = _uninterleave(ubins)
    uy = _uninterleave(ubins >> np.uint32(1))
    rgb[uy, ux, 0] = np.minimum(255.0, q * rr + 0.5).astype(np.uint8)
    rgb[uy, ux, 1] = np.minimum(255.0, q * gg + 0.5).astype(np.uint8)
    rgb[uy, ux, 2] = np.minimum(255.0, q * bb + 0.5).astype(np.uint8)
    return 0


def spatial_bins(
    keys: np.ndarray,
    order: np.ndarray,
    xy: np.ndarray,
    codes: np.ndarray,
    palette: np.ndarray,
    include: np.ndarray | None,
    z: int,
    tx: int,
    ty: int,
    out: np.ndarray,
) -> int:
    if not (0 <= z <= 14):
        raise ValueError("Zoom level must be in 0..14")
    n = len(keys)
    if n == 0:
        return 0
    if include is not None:
        m = include != 0
        if not np.any(m):
            return 0
        keys = keys[m]
        order = order[m]
        xy = xy[m]
        codes = codes[m]
    shift = np.uint64(32 - 2 * z)
    bins = keys >> shift
    starts = np.r_[0, np.flatnonzero(bins[1:] != bins[:-1]) + 1]
    used = len(starts)
    cnt = np.diff(np.r_[starts, len(keys)]).astype(np.uint64)
    scale = float(1 << z)
    sx = np.add.reduceat(xy[:, 0].astype(np.float64), starts)
    sy = np.add.reduceat(xy[:, 1].astype(np.float64), starts)
    c = palette[codes]
    sr = np.add.reduceat((c & np.uint32(255)).astype(np.uint64), starts)
    sg = np.add.reduceat(((c >> np.uint32(8)) & np.uint32(255)).astype(np.uint64), starts)
    sb = np.add.reduceat(((c >> np.uint32(16)) & np.uint32(255)).astype(np.uint64), starts)
    sa = np.add.reduceat((c >> np.uint32(24)).astype(np.uint64), starts)
    half = cnt >> np.uint64(1)
    rgba = (
        ((sr + half) // cnt).astype(np.uint32)
        | (((sg + half) // cnt).astype(np.uint32) << np.uint32(8))
        | (((sb + half) // cnt).astype(np.uint32) << np.uint32(16))
        | (((sa + half) // cnt).astype(np.uint32) << np.uint32(24))
    )
    out["x"][:used] = _coord(sx / cnt * scale - tx)
    out["y"][:used] = _coord(sy / cnt * scale - ty)
    out["rgba"][:used] = rgba
    out["mass"][:used] = cnt.astype(np.uint32)
    out["row"][:used] = np.where(cnt == 1, order[starts], np.uint32(UINT_MAX))
    return used


def reorder_points(order: np.ndarray, src: np.ndarray, out: np.ndarray) -> None:
    out[:] = src[order]


def reorder_codes(order: np.ndarray, src: np.ndarray, out: np.ndarray) -> None:
    out[:] = src[order]


def refine_mask(values: np.ndarray, lookup: np.ndarray, out: np.ndarray, first: bool) -> None:
    if first:
        out[:] = lookup[values]
    else:
        out[:] &= lookup[values]
