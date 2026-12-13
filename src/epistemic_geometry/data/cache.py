"""Activation cache: fp16 memmaps + a meta.parquet join hub + a hashed MANIFEST (interfaces.md §1).

On-disk layout under ``cache_root/<model>/``:
- ``single/layer_<l>.f16.npy`` -- fp16 array (N_rows, d_single), one row per residue token.
- ``pair/layer_<l>.f16.npy`` + ``pair/index.parquet`` -- the INTERFACE-SUBSET pair store only:
  a flat (N_pairs, d_pair) fp16 array plus an index with columns ``row_i, row_j`` (global row
  indices). Never a dense L x L map.
- ``meta.parquet`` -- one row per residue keyed by ``global_row_index``: identity/join columns
  (model, chain_id, auth_resi, insertion_code, token_index, cluster_id, split_tag), ``category_*``
  facets, nullable ground-truth columns (phi, psi, omega, helix_phase, rel_sasa, ss, ...), and
  provenance-stamped model-score columns ``score__<producing_model>__<name>``.
- ``MANIFEST.json`` -- {model, layers, d_single, d_pair, n_rows, split_hash, code_sha, created,
  sha256: {relative_file: hash}}.

Storage is fp16 (``STORE``); ALL reads upcast to math precision via ``as_math`` before any math
(plumbing contract #5). ``CacheReader.align`` returns the residue intersection of two caches with
an explicit coverage report and dropped-counts -- it never silently drops (M-S8).

Pure numpy + pandas/pyarrow; no torch / structure libs.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..util import MATH, STORE, as_math

__all__ = ["CacheWriter", "CacheReader", "AlignResult"]

# Required identity/join columns always present in meta.parquet.
_IDENTITY_COLS = ["global_row_index", "model", "chain_id", "auth_resi", "insertion_code",
                  "token_index", "cluster_id", "split_tag", "is_ligand", "is_modified"]
# Candidate meta keys that flag an interface residue (for the interface-subset pair store).
_INTERFACE_KEYS = ("is_interface", "category_interface", "interface")


@dataclass
class AlignResult:
    """Residue intersection of two caches, with an explicit coverage report.

    ``rows_a`` / ``rows_b`` are matched global_row_index arrays (same length, element-wise aligned)
    so ``reader_a.read_single(l, rows=rows_a)`` lines up with ``reader_b.read_single(l, rows=rows_b)``.
    ``coverage`` is the Jaccard overlap of the two residue key-sets (1.0 iff identical).
    ``dropped`` counts what was NOT matched, by reason (ligand / modified / crop), never silently.
    """
    rows_a: np.ndarray
    rows_b: np.ndarray
    coverage: float
    dropped: dict = field(default_factory=dict)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CacheWriter:
    """Accumulate chains, then ``finalize`` to fp16 memmaps + meta.parquet + a hashed MANIFEST."""

    def __init__(self, cache_root: str, model: str, d_single: int, d_pair: int | None,
                 layers: list[int]):
        self.cache_root = cache_root
        self.model = model
        self.d_single = int(d_single)
        self.d_pair = None if d_pair is None else int(d_pair)
        self.layers = [int(l) for l in layers]
        self.model_dir = os.path.join(cache_root, model)

        self._single: dict[int, list[np.ndarray]] = {l: [] for l in self.layers}
        self._pair: dict[int, list[np.ndarray]] = {l: [] for l in self.layers}
        self._pair_index: list[tuple[int, int]] = []
        self._meta: list[dict] = []
        self._n_rows = 0
        self._has_pair = False
        self._finalized = False

    def add_chain(self, chain_id, token_map, single_acts: dict[int, np.ndarray],
                  pair_acts: dict[int, np.ndarray] | None, meta_rows: list[dict]) -> None:
        """Append one chain's residue reps + meta (and, if given, its interface-subset pairs).

        single_acts[l] has shape (n_res, d_single) for every layer. meta_rows has one dict per
        residue (len == n_res). pair_acts[l], if provided, has shape (n_pairs, d_pair) where the
        pairs are the i<j combinations of this chain's INTERFACE residues (flagged by an
        'is_interface'/'category_interface' meta key); if no residue is flagged, all i<j pairs of
        the chain are used. token_map (interfaces.md §3) may stamp is_ligand/is_modified/token_index
        when the meta rows omit them.
        """
        if self._finalized:
            raise RuntimeError("CacheWriter already finalized")
        n_res = len(meta_rows)
        for l in self.layers:
            if l not in single_acts:
                raise ValueError(f"add_chain: single_acts missing layer {l}")
            a = np.asarray(single_acts[l])
            if a.shape != (n_res, self.d_single):
                raise ValueError(
                    f"add_chain: single_acts[{l}] shape {a.shape} != ({n_res}, {self.d_single})"
                )

        base = self._n_rows
        tmap = _normalize_token_map(token_map)
        for k, row in enumerate(meta_rows):
            out = dict(row)
            out["global_row_index"] = base + k
            out["model"] = self.model
            out["chain_id"] = chain_id
            ti = out.get("token_index")
            # fill identity defaults, stamping from the token map where possible
            tinfo = tmap.get(ti) if ti is not None else None
            out.setdefault("auth_resi", tinfo["auth_resi"] if tinfo else None)
            out.setdefault("insertion_code", tinfo["insertion_code"] if tinfo else "")
            out.setdefault("token_index", ti)
            out.setdefault("cluster_id", None)
            out.setdefault("split_tag", None)
            out["is_ligand"] = bool(out.get("is_ligand", tinfo["is_ligand"] if tinfo else False))
            out["is_modified"] = bool(out.get("is_modified", tinfo["is_modified"] if tinfo else False))
            self._meta.append(out)

        for l in self.layers:
            self._single[l].append(np.asarray(single_acts[l]))
        self._n_rows += n_res

        if pair_acts is not None:
            if self.d_pair is None:
                raise ValueError("add_chain: pair_acts given but writer was created with d_pair=None")
            iface_local = _interface_indices(meta_rows)
            pairs_local = [(i, j) for a in range(len(iface_local)) for b in range(a + 1, len(iface_local))
                           for (i, j) in [(iface_local[a], iface_local[b])]]
            n_pairs = len(pairs_local)
            for l in self.layers:
                if l not in pair_acts:
                    raise ValueError(f"add_chain: pair_acts missing layer {l}")
                p = np.asarray(pair_acts[l])
                if p.shape != (n_pairs, self.d_pair):
                    raise ValueError(
                        f"add_chain: pair_acts[{l}] shape {p.shape} != ({n_pairs}, {self.d_pair}); "
                        f"expected the {n_pairs} i<j interface pairs for this chain"
                    )
                self._pair[l].append(p)
            for (i, j) in pairs_local:
                self._pair_index.append((base + i, base + j))
            self._has_pair = True

    def finalize(self, split_hash: str, code_sha: str) -> dict:
        """Write memmaps, meta.parquet and MANIFEST.json (with per-file sha256). Returns manifest."""
        if self._finalized:
            raise RuntimeError("CacheWriter already finalized")
        if self._n_rows == 0:
            raise ValueError("finalize: no rows added")
        os.makedirs(os.path.join(self.model_dir, "single"), exist_ok=True)

        written: list[str] = []  # relative paths for sha256
        for l in self.layers:
            arr = np.concatenate(self._single[l], axis=0).astype(STORE)
            rel = os.path.join("single", f"layer_{l}.f16.npy")
            np.save(os.path.join(self.model_dir, rel), arr)
            written.append(rel)

        if self._has_pair:
            os.makedirs(os.path.join(self.model_dir, "pair"), exist_ok=True)
            for l in self.layers:
                arr = np.concatenate(self._pair[l], axis=0).astype(STORE)
                rel = os.path.join("pair", f"layer_{l}.f16.npy")
                np.save(os.path.join(self.model_dir, rel), arr)
                written.append(rel)
            idx_df = pd.DataFrame(self._pair_index, columns=["row_i", "row_j"])
            rel = os.path.join("pair", "index.parquet")
            idx_df.to_parquet(os.path.join(self.model_dir, rel), index=False)
            written.append(rel)

        meta_df = _build_meta_frame(self._meta)
        meta_df.to_parquet(os.path.join(self.model_dir, "meta.parquet"), index=False)
        written.append("meta.parquet")

        sha = {rel.replace(os.sep, "/"): _sha256_file(os.path.join(self.model_dir, rel))
               for rel in written}
        manifest = {
            "model": self.model,
            "layers": self.layers,
            "d_single": self.d_single,
            "d_pair": self.d_pair,
            "n_rows": self._n_rows,
            "n_pairs": len(self._pair_index),
            "split_hash": split_hash,
            "code_sha": code_sha,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sha256": sha,
        }
        with open(os.path.join(self.model_dir, "MANIFEST.json"), "w") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
        self._finalized = True
        return manifest


class CacheReader:
    """Memory-map reader. Reads fp16 from disk and returns math-precision arrays via ``as_math``."""

    def __init__(self, cache_root: str, model: str):
        self.cache_root = cache_root
        self.model = model
        self.model_dir = os.path.join(cache_root, model)
        with open(os.path.join(self.model_dir, "MANIFEST.json")) as f:
            self.manifest = json.load(f)
        self._meta = pd.read_parquet(os.path.join(self.model_dir, "meta.parquet"))
        # global_row_index -> positional row, for the `rows=` selector
        gri = self._meta["global_row_index"].to_numpy()
        self._pos_of = pd.Series(np.arange(len(gri)), index=gri)

    def layers(self) -> list[int]:
        return list(self.manifest["layers"])

    def meta(self) -> pd.DataFrame:
        return self._meta.copy()

    def _single_mm(self, layer: int) -> np.ndarray:
        path = os.path.join(self.model_dir, "single", f"layer_{layer}.f16.npy")
        return np.load(path, mmap_mode="r")

    def read_single(self, layer: int, split_tag: str | None = None, rows=None):
        """Return (acts, meta) for a layer. acts is upcast to math precision via as_math.

        ``rows`` (global_row_index values) take precedence over ``split_tag``. Rows are returned
        in the order requested (for `rows`) or in stored order (for a split_tag / all).
        """
        mm = self._single_mm(layer)
        if rows is not None:
            positions = self._pos_of.loc[list(np.asarray(rows).ravel())].to_numpy()
        elif split_tag is not None:
            positions = np.nonzero((self._meta["split_tag"] == split_tag).to_numpy())[0]
        else:
            positions = np.arange(len(self._meta))
        acts = as_math(np.asarray(mm[positions]))  # fp16 on disk -> math dtype in memory
        sub_meta = self._meta.iloc[positions].reset_index(drop=True)
        return acts, sub_meta

    def iter_pairs(self, layer: int, split_tag: str | None = None):
        """Return (acts, idx) for the interface-subset pair store at a layer (acts via as_math).

        With ``split_tag``, keeps only pairs whose BOTH endpoints are in that split.
        """
        pair_path = os.path.join(self.model_dir, "pair", f"layer_{layer}.f16.npy")
        idx_path = os.path.join(self.model_dir, "pair", "index.parquet")
        if not os.path.exists(pair_path):
            return as_math(np.empty((0, self.manifest.get("d_pair") or 0))), \
                pd.DataFrame(columns=["row_i", "row_j"])
        mm = np.load(pair_path, mmap_mode="r")
        idx = pd.read_parquet(idx_path)
        if split_tag is not None:
            st = self._meta.set_index("global_row_index")["split_tag"]
            keep = (idx["row_i"].map(st) == split_tag) & (idx["row_j"].map(st) == split_tag)
            sel = np.nonzero(keep.to_numpy())[0]
        else:
            sel = np.arange(len(idx))
        acts = as_math(np.asarray(mm[sel]))
        return acts, idx.iloc[sel].reset_index(drop=True)

    def _keys_and_rows(self):
        """Residue join keys (chain_id, auth_resi, insertion_code) -> global_row_index (first seen)."""
        m = self._meta
        keys = list(zip(m["chain_id"].tolist(),
                        m["auth_resi"].tolist(),
                        m["insertion_code"].fillna("").tolist()))
        gri = m["global_row_index"].tolist()
        key2row: dict = {}
        for k, r in zip(keys, gri):
            key2row.setdefault(k, int(r))
        return keys, key2row, m

    def align(self, other: "CacheReader") -> AlignResult:
        """Residue intersection of two caches + a coverage report + dropped-counts (never silent)."""
        keys_a, k2r_a, meta_a = self._keys_and_rows()
        keys_b, k2r_b, meta_b = other._keys_and_rows()
        set_a, set_b = set(k2r_a), set(k2r_b)
        common_ordered = [k for k in dict.fromkeys(keys_a) if k in set_b]  # A order, deduped

        rows_a = np.array([k2r_a[k] for k in common_ordered], dtype=int)
        rows_b = np.array([k2r_b[k] for k in common_ordered], dtype=int)

        union = set_a | set_b
        coverage = (len(common_ordered) / len(union)) if union else 1.0

        # classify everything NOT matched, by reason, using the side that carries the key
        flags_a = meta_a.set_index("global_row_index")[["is_ligand", "is_modified"]]
        flags_b = meta_b.set_index("global_row_index")[["is_ligand", "is_modified"]]
        dropped = {"ligand": 0, "modified": 0, "crop": 0,
                   "a_only": len(set_a - set_b), "b_only": len(set_b - set_a),
                   "n_common": len(common_ordered), "n_a": len(set_a), "n_b": len(set_b)}
        for k in (set_a - set_b):
            f = flags_a.loc[k2r_a[k]]
            dropped["ligand" if bool(f["is_ligand"]) else
                    "modified" if bool(f["is_modified"]) else "crop"] += 1
        for k in (set_b - set_a):
            f = flags_b.loc[k2r_b[k]]
            dropped["ligand" if bool(f["is_ligand"]) else
                    "modified" if bool(f["is_modified"]) else "crop"] += 1

        return AlignResult(rows_a=rows_a, rows_b=rows_b, coverage=float(coverage), dropped=dropped)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _normalize_token_map(token_map) -> dict:
    """Coerce a token_map into {token_index: {auth_resi, insertion_code, is_ligand, is_modified}}."""
    out: dict = {}
    if token_map is None:
        return out
    mapping = token_map
    if not isinstance(token_map, dict) and hasattr(token_map, "mapping"):
        mapping = token_map.mapping
    if isinstance(mapping, dict):
        for ti, v in mapping.items():
            if isinstance(v, dict):
                out[ti] = {
                    "auth_resi": v.get("auth_resi"),
                    "insertion_code": v.get("insertion_code", ""),
                    "is_ligand": bool(v.get("is_ligand", False)),
                    "is_modified": bool(v.get("is_modified", False)),
                }
            elif isinstance(v, (tuple, list)) and len(v) >= 5:
                # (chain_id, auth_resi, insertion_code, is_ligand, is_modified)
                out[ti] = {"auth_resi": v[1], "insertion_code": v[2],
                           "is_ligand": bool(v[3]), "is_modified": bool(v[4])}
    return out


def _interface_indices(meta_rows: list[dict]) -> list[int]:
    for key in _INTERFACE_KEYS:
        if any(key in r for r in meta_rows):
            idx = [i for i, r in enumerate(meta_rows) if bool(r.get(key))]
            if idx:
                return idx
    return list(range(len(meta_rows)))  # no interface flag -> all residues


def _build_meta_frame(meta_rows: list[dict]) -> pd.DataFrame:
    """Build meta.parquet with identity columns first, then the rest in first-seen order."""
    df = pd.DataFrame(meta_rows)
    for col in _IDENTITY_COLS:
        if col not in df.columns:
            df[col] = None
    rest = [c for c in df.columns if c not in _IDENTITY_COLS]
    df = df[_IDENTITY_COLS + rest]
    # insertion_code is a string column; normalise missing to "" so join keys are stable
    df["insertion_code"] = df["insertion_code"].fillna("").astype(str)
    df["is_ligand"] = df["is_ligand"].fillna(False).astype(bool)
    df["is_modified"] = df["is_modified"].fillna(False).astype(bool)
    return df
