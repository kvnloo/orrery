"""Prefix-sum viewport index and Morton-aligned column cache."""
from __future__ import annotations

import logging
import os
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import _kernels as K
from .pyramid import VTX, Atlas

LEVEL = 7
BINS = 4**LEVEL
MOMENT = np.dtype([("count", "<u4"), ("row", "<u4"), ("x", "<f8"), ("y", "<f8"), ("r2", "<f8")])
ENTRY = np.dtype([("moment", MOMENT), ("code", "<u4"), ("pad", "<u4")])
SPAN = np.dtype([("first", "<u4"), ("end", "<u4"), ("lo", "<u4"), ("hi", "<u4")])
OFFSET = BINS * SPAN.itemsize


def _view_file(a: Atlas, key: str) -> Path:
    return a.root / "views" / f"{key}.bin"


def _validate(path: Path, cells: int, rows: int, categories: int) -> np.memmap:
    size = path.stat().st_size
    if size < OFFSET or (size - OFFSET) % ENTRY.itemsize:
        raise ValueError("Incomplete viewport index.")
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    ranges = mm[:OFFSET].view(SPAN)
    values = mm[OFFSET:].view(ENTRY)
    if (
        ranges["first"][0]
        or ranges["end"][-1] != len(values)
        or ranges["lo"][0]
        or ranges["hi"][-1] != rows
        or np.any(ranges["end"] < ranges["first"])
        or np.any(ranges["hi"] < ranges["lo"])
        or np.any(ranges["first"][1:] != ranges["end"][:-1])
        or np.any(ranges["lo"][1:] != ranges["hi"][:-1])
        or np.any(values["code"] >= categories)
        or np.any(values["moment"]["row"] >= rows)
        or int(values["moment"]["count"].sum(dtype=np.uint64)) != cells
    ):
        raise ValueError("Inconsistent viewport index.")
    return mm


@lru_cache(maxsize=64)
def _load(path_str: str, rev: str, cells: int, rows: int, categories: int) -> np.memmap:
    del rev
    return _validate(Path(path_str), cells, rows, categories)


def build(a: Atlas, fields: list[str] | None = None) -> int:
    if not K.NATIVE_AVAILABLE or a.n == 0:
        return 0
    fields = list(fields if fields is not None else a.fields)
    if not fields:
        return 0
    paths = [_view_file(a, k) for k in fields]
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    temps = [p.with_suffix(f".{secrets.token_hex(6)}.tmp") for p in paths]
    cols = [a.columns[f] for f in fields]
    sizes = [len(a.fields[f]["names"]) for f in fields]
    try:
        err = K.build_views(a.n, a.xy, a.keys, a.order, a.weights, LEVEL, cols, sizes, [os.fsencode(p) for p in temps])
        if err:
            raise ValueError(f"Could not build viewport index ({err}).")
        for k, tmp in zip(fields, temps):
            _validate(tmp, a.meta["cells"], a.n, len(a.fields[k]["names"]))
        for tmp, path in zip(temps, paths):
            tmp.replace(path)
        return sum(p.stat().st_size for p in paths)
    finally:
        for tmp in temps:
            tmp.unlink(missing_ok=True)


class Aligned:
    """RAM-only Morton-ordered column store for fast filtered rendering."""

    def __init__(self, a: Atlas):
        self.map = a
        self.columns: dict[str, np.ndarray] = {}
        self.xy: np.ndarray | None = None

    def _gather(self, pair: tuple[str | None, np.ndarray], stop: threading.Event | None = None) -> None:
        if stop is not None and stop.is_set():
            return
        key, src = pair
        a = self.map
        if key is not None:
            existing = a.root / f"morton_{key}.npy"
            if existing.is_file():
                dest = np.load(existing, mmap_mode="r", allow_pickle=False)
                if dest.shape == src.shape and dest.dtype == src.dtype:
                    self.columns[key] = dest
                    return
        dest = np.empty_like(src, subok=False)
        fn = K.reorder_points if key is None else K.reorder_codes
        for lo in range(0, a.n, 1 << 18):
            if stop is not None and stop.is_set():
                return
            ix = slice(lo, lo + (1 << 18))
            order = a.order[ix]
            fn(order, src, dest[ix])
        dest.flags.writeable = False
        if key is None:
            self.xy = dest
        else:
            self.columns[key] = dest

    def prepare(self, pool: ThreadPoolExecutor, stop: threading.Event | None = None) -> None:
        a = self.map
        todo: list[tuple[str | None, np.ndarray]] = [(None, a.xy)] + [(k, a.columns[k]) for k in a.columns]
        # Avoid allocating more than 512 MB for optional RAM cache
        if sum(x.nbytes for _, x in todo) > 512 << 20:
            todo = [(None, a.xy), (a.default, a.columns[a.default])]
        for _ in pool.map(lambda item: self._gather(item, stop), todo):
            pass

    def mask(self, filters: dict[str, list[int]]) -> np.ndarray | None:
        if not filters or any(k not in self.columns for k in filters):
            return None
        return source_mask(self.map, filters, self.columns)

    def tile(
        self,
        key: str,
        z: int,
        x: int,
        y: int,
        mask: np.ndarray | None,
        lo: int,
        hi: int,
    ) -> np.ndarray | None:
        a = self.map
        n = hi - lo
        if self.xy is None or key not in self.columns or n <= 32768 or z == 14:
            return None
        result = np.empty(min(n, 65536), dtype=VTX)
        selected = mask[lo:hi] if mask is not None else None
        k = K.spatial_bins(
            a.keys[lo:hi],
            a.order[lo:hi],
            self.xy[lo:hi],
            self.columns[key][lo:hi],
            a.layers[key][0],
            selected,
            z,
            x,
            y,
            result,
        )
        return result[:k]


def warm(maps: list[Atlas], stop: threading.Event | None = None) -> None:
    """Warm aligned caches in the background after HTTP startup."""
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="orrery-warm") as pool:
        for a in maps:
            if stop is not None and stop.is_set():
                break
            if a.weights is not None or a.n < 32768:
                continue
            try:
                aligned = Aligned(a)
                aligned.prepare(pool, stop=stop)
                if stop is not None and stop.is_set():
                    break
                a.aligned = aligned
                for key in a.fields:
                    if stop is not None and stop.is_set():
                        break
                    path = _view_file(a, key)
                    if path.is_file():
                        _load(str(path), a.rev, a.meta["cells"], a.n, len(a.fields[key]["names"]))
            except Exception:
                logging.debug("Using direct viewport reads for %s", a.id)


def source_mask(
    a: Atlas,
    filters: dict[str, list[int]],
    columns: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    cols = a.columns if columns is None else columns
    out = np.empty(a.n, dtype=np.uint8)
    for i, (field, ids) in enumerate(filters.items()):
        if field not in a.columns or not isinstance(ids, list):
            raise ValueError(f"Unknown filter: {field}")
        size = len(a.fields[field]["names"])
        table = np.zeros(size, dtype=np.uint8)
        if any(type(x) is not int or x < 0 or x >= size for x in ids):
            raise ValueError("Invalid filter values")
        table[ids] = 1
        K.refine_mask(cols[field], table, out, i == 0)
    return out


def results(
    a: Atlas,
    fields: list[str],
    lengths: list[int],
    res: np.ndarray,
    limit: int,
) -> dict[str, Any]:
    off = 0
    summary: dict[str, list[dict[str, Any]]] = {}
    groups: dict[str, int] = {}
    cells: int | None = None
    for key, count in zip(fields, lengths):
        col = res[off : off + count]
        off += count
        positive = np.flatnonzero(col["count"])
        total = int(col["count"].sum(dtype=np.uint64))
        if cells is not None and total != cells:
            raise ValueError("Inconsistent viewport counts.")
        cells = total
        groups[key] = len(positive)
        indices = positive[np.argsort(-col["count"][positive].astype(np.int64), kind="stable")[:limit]]
        rows = col["row"][indices]
        locations = a.xy[rows]
        stats = col[indices]
        n = stats["count"]
        means_x = stats["x"] / n
        means_y = stats["y"] / n
        spread = np.sqrt(np.maximum(0.0, stats["r2"] / n - means_x**2 - means_y**2))
        summary[key] = [
            {
                "id": int(idx),
                "count": int(mass),
                "x": round(float(x), 8),
                "y": round(float(y), 8),
                "sd": round(float(sd), 7),
                "row": int(r),
            }
            for idx, mass, (x, y), sd, r in zip(indices, n, locations, spread, rows)
        ]
    return {"rows": cells or 0, "cells": cells or 0, "groups": groups, "summary": summary}


def query(a: Atlas, fields: list[str], bounds: list[float] | np.ndarray, limit: int = 64) -> dict[str, Any] | None:
    if not K.NATIVE_AVAILABLE:
        return None
    paths = [_view_file(a, f) for f in fields]
    if not all(p.is_file() for p in paths):
        return None
    b = np.ascontiguousarray(bounds, dtype="<f8")
    if b.shape != (4,) or not np.isfinite(b).all() or np.any(b[:2] > b[2:]):
        raise ValueError("Invalid bounds")
    maps = [_load(str(p), a.rev, a.meta["cells"], a.n, len(a.fields[k]["names"])) for k, p in zip(fields, paths)]
    lengths = [len(a.fields[k]["names"]) for k in fields]
    res = np.zeros(sum(lengths), dtype=MOMENT)
    cached = getattr(a, "aligned", None)
    spatial_xy = cached.xy if cached is not None else None
    ordered_cols = (
        [cached.columns[k] for k in fields]
        if cached is not None and all(k in cached.columns for k in fields)
        else None
    )
    err = K.view_stats(
        a.n,
        a.xy,
        a.keys,
        a.order,
        a.weights,
        LEVEL,
        [a.columns[f] for f in fields],
        lengths,
        maps,
        b,
        limit,
        res,
        spatial_xy,
        ordered_cols,
    )
    if err:
        return None
    return results(a, fields, lengths, res, limit)
