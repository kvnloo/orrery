"""Sparse spatial row lists and optional exact facet-signature index."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import _kernels as K
from .pyramid import VTX, Atlas, IndexedFilter, key_for

PER_MATCH = np.dtype("u4").itemsize * 3 + np.dtype("u8").itemsize
LEVEL = 7
COLOR_LEVELS = (8, 9)
FORMAT = 1
SPAN = np.dtype([("first", "<u4"), ("start", "<u4")])
SUM = np.dtype([("n", "<u4"), ("code", "<u4"), ("x", "<f8"), ("y", "<f8"), ("a", "<f8"), ("b", "<f8")])


def build_sparse_index(a: Atlas) -> dict[str, Any]:
    """Build per-category spatial position lists for selective facets."""
    for k, col in a.columns.items():
        n_cat = len(a.fields[k]["names"])
        spatial = col[a.order]
        counts = np.bincount(spatial, minlength=n_cat).astype(np.int64)
        sparse_mask = counts * PER_MATCH < a.n
        pos = np.flatnonzero(sparse_mask[spatial]).astype("<u4")
        if len(pos):
            pos = pos[np.argsort(spatial[pos], kind="stable")]
        offsets = np.r_[0, np.cumsum(counts * sparse_mask)].astype("<i8")
        np.save(a.root / f"positions_{k}.npy", pos)
        np.save(a.root / f"position_offsets_{k}.npy", offsets)
    return {"format": 1, "bytes_per_match": PER_MATCH}


@lru_cache(maxsize=64)
def _read_sparse(root_str: str, rev: str, k: str) -> tuple[np.ndarray, np.ndarray]:
    del rev
    root = Path(root_str)
    return (
        np.load(root / f"position_offsets_{k}.npy", mmap_mode="r", allow_pickle=False),
        np.load(root / f"positions_{k}.npy", mmap_mode="r", allow_pickle=False),
    )


class Sparse(IndexedFilter):
    """Immutable source-row and spatial orders for a selective filter predicate."""

    def __init__(self, a: Atlas, positions: np.ndarray, rows: np.ndarray):
        self.positions = positions
        self.keys = a.keys[positions]
        self.rows = rows
        self.source = np.sort(rows)
        self.nbytes = len(positions) * PER_MATCH

    def block(self, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        start, end = np.searchsorted(self.positions, np.array([lo, hi], dtype="<u4"))
        return self.keys[start:end], self.rows[start:end]


def match_sparse(a: Atlas, filters: dict[str, list[int]]) -> Sparse | None:
    if a.meta.get("facets", {}).get("format") != 1:
        return None
    best = a.n
    pivot: str | None = None
    for k, ids in filters.items():
        if k not in a.fields or not isinstance(ids, list):
            raise ValueError(f"Unknown filter: {k}")
        n_cat = len(a.fields[k]["names"])
        if any(type(i) is not int or not (0 <= i < n_cat) for i in ids):
            raise ValueError("Invalid filter values")
        chosen = set(ids)
        n = sum(g["count"] for g in a.meta["summary"][k] if g["id"] in chosen)
        if n * PER_MATCH < best:
            best, pivot = n * PER_MATCH, k
    if pivot is None:
        return None
    offsets, indices = _read_sparse(str(a.root), a.rev, pivot)
    parts = [indices[offsets[i] : offsets[i + 1]] for i in set(filters[pivot])]
    if not parts:
        positions = np.empty(0, dtype="<u4")
    elif len(parts) == 1:
        positions = parts[0]
    else:
        positions = np.sort(np.concatenate(parts))
    rows = a.order[positions]
    for k, ids in filters.items():
        if k == pivot:
            continue
        table = np.zeros(len(a.fields[k]["names"]), dtype=bool)
        table[ids] = True
        ok = table[a.columns[k][rows]]
        positions = positions[ok]
        rows = rows[ok]
    return Sparse(a, positions, rows)


class FacetTables:
    """Loaded observed-tuple facet summary index for large multi-facet atlases."""

    def __init__(self, a: Atlas, directory: Path):
        self.directory = directory
        info = json.loads((directory / "index.json").read_text())
        if info["format"] != FORMAT or info["rev"] != a.rev or info["rows"] != a.n:
            raise ValueError("Facet index does not match atlas")
        self.codes = np.load(directory / "codes.npy", mmap_mode="r", allow_pickle=False)
        self.presence = np.load(directory / "presence.npy", mmap_mode="r", allow_pickle=False)
        vocab = np.load(directory / "vocabulary.npy", mmap_mode="r", allow_pickle=False)
        self.fields = list(info["fields"])
        self.values = {k: np.ascontiguousarray(v) for k, v in zip(self.fields, vocab.T)}
        self.palettes = {k: a.layers[k][0][v] for k, v in self.values.items()}
        self.data: dict[int, tuple[np.ndarray, np.memmap]] = {}
        self.counts: dict[int, np.ndarray] = {}
        for z in [LEVEL, *COLOR_LEVELS]:
            sp_file = directory / f"{z}.spans.npy"
            rec_file = directory / f"{z}.records"
            if sp_file.is_file() and rec_file.is_file():
                ix = np.load(sp_file, mmap_mode="r", allow_pickle=False)
                rows = np.memmap(rec_file, dtype=SUM, mode="r")
                self.data[z] = (ix, rows)
                cnt_file = directory / f"{z}.counts.npy"
                if cnt_file.is_file():
                    self.counts[z] = np.load(cnt_file, mmap_mode="r", allow_pickle=False)


class Predicate(IndexedFilter):
    """Compact membership bitset over observed facet signatures."""

    def __init__(self, a: Atlas, filters: dict[str, list[int]], tables: FacetTables):
        self.map = a
        self.tables = tables
        self.allow = np.ones(len(next(iter(tables.values.values()))), dtype=np.uint8)
        for field, ids in filters.items():
            flags = np.zeros(len(a.fields[field]["names"]), dtype=np.uint8)
            flags[ids] = 1
            self.allow &= flags[tables.values[field]]
        self.nbytes = self.allow.nbytes

    def to_row_mask(self) -> np.ndarray:
        out = np.zeros(self.map.n, dtype=np.uint8)
        out[self.map.order] = self.allow[self.tables.codes]
        return out

    def block(self, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        take = self.allow[self.tables.codes[lo:hi]].view(bool)
        return self.map.keys[lo:hi][take], self.map.order[lo:hi][take]

    def viewport(self, fields: list[str], bounds: list[float] | np.ndarray, limit: int = 64) -> dict[str, Any] | None:
        if not K.NATIVE_AVAILABLE or any(f not in self.tables.values for f in fields):
            return None
        from . import viewport as vp

        a, t = self.map, self.tables
        b = np.ascontiguousarray(bounds, dtype="<f8")
        lengths = [len(a.fields[k]["names"]) for k in fields]
        res = np.zeros(sum(lengths), dtype=vp.MOMENT)
        sorted_xy = getattr(getattr(a, "aligned", None), "xy", None)
        ix, runs = t.data[LEVEL]
        err = K.filtered_view(
            a.xy,
            sorted_xy,
            a.order,
            a.keys,
            t.codes,
            self.allow,
            ix,
            runs,
            LEVEL,
            [t.values[k] for k in fields],
            lengths,
            b,
            limit,
            res,
            t.presence,
        )
        if err:
            return None
        return vp.results(a, fields, lengths, res, limit)

    def tile(self, by: str, z: int, x: int, y: int) -> np.ndarray | None:
        if not K.NATIVE_AVAILABLE or by not in self.tables.palettes or (z + 8) not in self.tables.data:
            return None
        a, t = self.map, self.tables
        ix, rows = t.data[z + 8]
        start = (key_for(z, x, y) >> (48 - 2 * z)) << 16
        out = np.empty(65536, dtype=VTX)
        n = K.filtered_color(ix[start:], rows, self.allow, t.palettes[by], z, x, y, out, a.order, t.codes)
        return out[:n] if n >= 0 else None

    def density(self, by: str, z: int, x: int, y: int, lo: int, hi: int) -> np.ndarray:
        a, t = self.map, self.tables
        ix = counts = None
        if (z + 8) in t.counts:
            start = (key_for(z, x, y) >> (48 - 2 * z)) << 16
            ix = t.data[z + 8][0][start:]
            counts = t.counts[z + 8]
        out = np.empty(65536, dtype=VTX)
        n = K.filter_density(ix, counts, t.codes[lo:hi], a.keys[lo:hi], z, self.allow, t.palettes[by], out)
        return out[: max(0, n)]
