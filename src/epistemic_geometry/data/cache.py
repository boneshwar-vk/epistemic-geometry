"""Activation cache: fp16 memmaps + a meta.parquet join hub + a hashed MANIFEST (interfaces.md §1).

On-disk layout under ``cache_root/<model>/``:
- ``single/layer_<l>.f16.npy`` -- fp16 array (N_rows, d_single), one row per residue token.
- ``pair/layer_<l>.f16.npy`` + ``pair/index.parquet`` -- the INTERFACE-SUBSET pair store only:
  a flat (N_pairs, d_pair) fp16 array plus an index with columns ``row_i, row_j`` (global row
  indices). Never a dense L x L map.
- ``meta.parquet`` -- one row per residue keyed by ``global_row_index``: identity/join columns
  (model, chain_id, auth_resi, insertion_code, token_index, cluster_id, split_tag, ``aa`` the
  residue's amino-acid identity for the M6 sequence-identity join check), ``category_*`` facets,
  nullable ground-truth columns (phi, psi, omega, helix_phase, rel_sasa, ss, ...), and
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

__all__ = ["CacheWriter", "CacheReader", "AlignResult", "rows_from_run"]

# Required identity/join columns always present in meta.parquet. ``aa`` carries each residue's
# amino-acid identity so a residue join can be sequence-checked (M6); "" means unknown.
_IDENTITY_COLS = ["global_row_index", "model", "chain_id", "auth_resi", "insertion_code",
                  "token_index", "cluster_id", "split_tag", "is_ligand", "is_modified", "aa"]
# Candidate meta keys that flag an interface residue (for the interface-subset pair store).
_INTERFACE_KEYS = ("is_interface", "category_interface", "interface")


@dataclass
class AlignResult:
    """Residue intersection of two caches, with an explicit coverage report.

    ``rows_a`` / ``rows_b`` are matched global_row_index arrays (same length, element-wise aligned)
    so ``reader_a.read_single(l, rows=rows_a)`` lines up with ``reader_b.read_single(l, rows=rows_b)``.
    ``coverage`` is the Jaccard overlap of the two residue key-sets (1.0 iff identical).
    ``dropped`` counts what was NOT matched, by reason (ligand / modified / crop), never silently,
    plus ``n_seq_checked`` / ``n_seq_mismatch`` -- the M6 sequence-identity audit of the matched
    residues (a returned result always has ``n_seq_mismatch == 0``; a mismatch raises in ``align``).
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
            out.setdefault("aa", tinfo["aa"] if tinfo else "")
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
        """Write memmaps, meta.parquet and MANIFEST.json (with per-file sha256). Returns manifest.

        Split-before-anything (plumbing contract #4/#8): a cache may not be written without a
        frozen split hash present, and complete run metadata (code_sha) must accompany every
        artifact. Both are therefore required non-empty here -- a cache produced without a frozen
        split is a correctness bug, not a convenience.
        """
        if self._finalized:
            raise RuntimeError("CacheWriter already finalized")
        if self._n_rows == 0:
            raise ValueError("finalize: no rows added")
        if not str(split_hash or "").strip():
            raise ValueError(
                "finalize: a non-empty split_hash is required -- nothing may be cached before a "
                "frozen, hashed split exists (plumbing contract #4: split-before-anything). Pass "
                "the SplitManifest.content_sha256 of the frozen split."
            )
        if not str(code_sha or "").strip():
            raise ValueError(
                "finalize: a non-empty code_sha is required -- every cached artifact records its "
                "producing code SHA (plumbing contract #8: complete run metadata)."
            )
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

    def split_hash(self):
        """The frozen-split content hash this cache was built under (MANIFEST ``split_hash``).

        Reader-side exposure of the write-side binding (``CacheWriter.finalize`` records it): an
        analysis verb cross-checks this against the frozen split it is analysing BEFORE any fit, so a
        cache built under a stale/leaky split is never silently analysed (M1 / plumbing contract #4).
        Returns None if the MANIFEST carries no ``split_hash``.
        """
        return self.manifest.get("split_hash")

    def meta(self) -> pd.DataFrame:
        return self._meta.copy()

    def verify_integrity(self) -> bool:
        """Recompute every cached file's sha256 and check it against the MANIFEST (never silent).

        Returns True iff all on-disk files match their recorded digest. Raises ValueError naming the
        first mismatching / missing file otherwise. This is the cache's MANIFEST-integrity gate
        (plumbing contract #5/#8): a tampered or truncated cache is caught before any fit reads it.
        """
        sha = self.manifest.get("sha256") or {}
        if not sha:
            raise ValueError("MANIFEST carries no sha256 block; cannot verify integrity.")
        for rel, recorded in sha.items():
            path = os.path.join(self.model_dir, rel.replace("/", os.sep))
            if not os.path.exists(path):
                raise ValueError(f"cache integrity: file {rel!r} recorded in MANIFEST is missing.")
            actual = _sha256_file(path)
            if actual != recorded:
                raise ValueError(
                    f"cache integrity: sha256 mismatch for {rel!r} (MANIFEST {recorded}, on-disk "
                    f"{actual}); the cache was modified after finalize()."
                )
        return True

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

    def _join_index(self):
        """Residue join index for :meth:`align`.

        Returns ``(ordered_keys, poly, dup, all_keys, lig_keys, mod_keys, poly_aa)`` where a key is
        ``(chain_id, auth_resi, insertion_code)``:
        - ``ordered_keys`` -- every row's key in stored order (A/B ordering for the match).
        - ``poly``         -- {key: global_row_index} for POLYMER residues only (first occurrence);
                              ligand/modified rows are deliberately excluded -- they are never
                              residue-joinable and must be reported as dropped, never matched (M-S8).
        - ``dup``          -- set of polymer keys that occur on MORE THAN ONE row (ambiguous: a join
                              would be arbitrary, so these are refused from the match and reported).
        - ``all_keys``     -- set of every key (polymer + ligand + modified), for the coverage union.
        - ``lig_keys``/``mod_keys`` -- keys carrying a ligand / modified-residue row (for reasons).
        - ``poly_aa``      -- {key: amino-acid identity} for the matched polymer key (first
                              occurrence); "" where the sequence is unknown. Feeds the M6
                              sequence-identity assertion in :meth:`align`.

        This is the #1 silent-correctness guard: a ligand exploded into many atom rows (all sharing
        one residue key), a modified residue, or an insertion-coded residue must not be silently
        collapsed onto, or matched against, an unrelated residue in the other cache.
        """
        m = self._meta
        chain = m["chain_id"].tolist()
        resi = m["auth_resi"].tolist()
        ins = m["insertion_code"].fillna("").tolist()
        gri = m["global_row_index"].tolist()
        is_lig = m["is_ligand"].fillna(False).astype(bool).tolist()
        is_mod = m["is_modified"].fillna(False).astype(bool).tolist()
        aa = (m["aa"].fillna("").astype(str).tolist() if "aa" in m.columns
              else [""] * len(chain))

        ordered_keys = list(zip(chain, resi, ins))
        poly: dict = {}
        dup: set = set()
        all_keys: set = set()
        lig_keys: set = set()
        mod_keys: set = set()
        poly_aa: dict = {}
        for k, r, lig, mod, res_aa in zip(ordered_keys, gri, is_lig, is_mod, aa):
            all_keys.add(k)
            if lig:
                lig_keys.add(k)
                continue  # ligand row: not residue-joinable
            if mod:
                mod_keys.add(k)
                continue  # modified residue: not joined (interface-biasing drop, M-S8)
            if k in poly:
                dup.add(k)  # duplicate polymer key -> ambiguous, refuse to match
            else:
                poly[k] = int(r)
                poly_aa[k] = str(res_aa or "")
        return ordered_keys, poly, dup, all_keys, lig_keys, mod_keys, poly_aa

    def align(self, other: "CacheReader", *, require_sequence_identity: bool = True) -> AlignResult:
        """Residue intersection of two caches + a coverage report + dropped-counts (never silent).

        Only POLYMER residues are matched. Ligand and modified residues -- and ambiguous
        (duplicated) residue keys -- are excluded from the match and reported in ``dropped`` with a
        reason, so nothing is silently mis-joined or dropped (M-S8). ``coverage`` is the Jaccard
        overlap of the two full residue key-sets (matched polymer residues / union of all keys).

        SEQUENCE-IDENTITY ASSERTION (M6): matching on ``(chain, resi, icode)`` keys alone is fooled
        by a CONSTANT residue-offset mis-join (His-tag, auth≠label numbering) -- it reads as high
        coverage while every matched residue is the wrong one. So after matching, this asserts that
        the matched residues' amino-acid identities (``aa``) agree wherever BOTH caches carry a known
        sequence. Any disagreement RAISES (refusing the join) -- a silent high-coverage mis-join is a
        correctness bug, caught here. Residues with an unknown ("") sequence on either side are not
        asserted against (so synthetic / sequence-free caches are unaffected). Pass
        ``require_sequence_identity=False`` only to inspect a known-mismatched join instead of raising.
        """
        keys_a, poly_a, dup_a, all_a, lig_a, mod_a, aa_a = self._join_index()
        _keys_b, poly_b, dup_b, all_b, lig_b, mod_b, aa_b = other._join_index()

        ambiguous = dup_a | dup_b
        # matched set: polymer residues present (unambiguously) in BOTH, in A's stored order
        common_ordered = [
            k for k in dict.fromkeys(keys_a)
            if k in poly_a and k in poly_b and k not in ambiguous
        ]
        rows_a = np.array([poly_a[k] for k in common_ordered], dtype=int)
        rows_b = np.array([poly_b[k] for k in common_ordered], dtype=int)

        union = all_a | all_b
        coverage = (len(common_ordered) / len(union)) if union else 1.0

        # M6: every matched residue whose AA identity is KNOWN on both sides must agree. A constant
        # residue-offset mis-join lights up here (same keys, systematically different sequence) even
        # though key-coverage looks high.
        seq_mismatches = []
        n_seq_checked = 0
        for k in common_ordered:
            a, b = str(aa_a.get(k, "") or ""), str(aa_b.get(k, "") or "")
            if a and b:
                n_seq_checked += 1
                if a.upper() != b.upper():
                    seq_mismatches.append((k, a, b))
        if seq_mismatches and require_sequence_identity:
            ex = ", ".join(f"{k}: {a!r}!={b!r}" for k, a, b in seq_mismatches[:5])
            raise ValueError(
                "cache align: SEQUENCE-IDENTITY mismatch at the residue join (M6) -- "
                f"{len(seq_mismatches)} of {n_seq_checked} sequence-checked matched residues have "
                f"disagreeing amino-acid identities (coverage {coverage:.3f} looked high). This is "
                "the silent constant-offset mis-join (His-tag / auth≠label numbering) that a "
                f"key-only Jaccard match cannot see. Examples (key: aa_a!=aa_b): {ex}"
                f"{' ...' if len(seq_mismatches) > 5 else ''}. Refusing to return a mis-joined "
                "alignment; fix the token-map residue numbering so keys identify the same residues."
            )

        common_set = set(common_ordered)
        lig_any = lig_a | lig_b
        mod_any = mod_a | mod_b
        dropped = {"ligand": 0, "modified": 0, "crop": 0, "ambiguous": 0,
                   "a_only": len(all_a - all_b), "b_only": len(all_b - all_a),
                   "n_common": len(common_ordered), "n_a": len(all_a), "n_b": len(all_b),
                   "n_seq_checked": n_seq_checked, "n_seq_mismatch": len(seq_mismatches)}
        for k in union:
            if k in common_set:
                continue  # matched polymer residue
            # classify the drop by reason (ligand > modified > ambiguous > crop)
            if k in lig_any:
                dropped["ligand"] += 1
            elif k in mod_any:
                dropped["modified"] += 1
            elif k in ambiguous:
                dropped["ambiguous"] += 1
            else:
                dropped["crop"] += 1  # a plain polymer residue present on only one side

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
                    "aa": "" if v.get("aa") is None else str(v.get("aa")),
                }
            elif isinstance(v, (tuple, list)) and len(v) >= 5:
                # (chain_id, auth_resi, insertion_code, is_ligand, is_modified[, aa])
                out[ti] = {"auth_resi": v[1], "insertion_code": v[2],
                           "is_ligand": bool(v[3]), "is_modified": bool(v[4]),
                           "aa": "" if len(v) < 6 or v[5] is None else str(v[5])}
    return out


def _scalar(v):
    """Coerce a 0-d / scalar ground-truth value to a plain Python scalar (or None if missing)."""
    if v is None:
        return None
    a = np.asarray(v)
    if a.ndim == 0:
        f = a.item()
    else:
        f = a.reshape(-1)[0].item() if a.size else None
    if isinstance(f, float) and not np.isfinite(f):
        return None
    return f


def rows_from_run(out, ground_truth: dict | None = None, strip_special: bool = True):
    """Join one chain's RunOutput to the (single_acts, pair_acts, meta_rows) ``add_chain`` expects.

    This is the project's #1 silent-correctness guard (plumbing contract #1) centralised in ONE
    place so no runner re-implements the token->residue join. Given a ``RunOutput`` (a ``TokenMap``
    in ``out.tokens`` + per-token activations in ``out.single`` / ``out.pair`` + optional per-token
    ``ground_truth``) it:

      * strips special tokens (BOS/EOS/CLS) -- a special token is one that carries NO residue
        (``auth_resi is None``) and is not a ligand -- when ``strip_special`` (default);
      * keeps ligand / modified-residue tokens AS ROWS but FLAGS them (``is_ligand`` /
        ``is_modified`` carried into meta) and attaches NO physical label to them -- exactly the
        rows ``CacheReader.align`` later excludes from a residue match, never silently dropped;
      * attaches each ``ground_truth`` column at the RESIDUE level (polymer residues only); a label
        on a ligand/modified row would be a mis-join, so those are left null;
      * stamps per-residue model scores from ``out.scores`` as provenance columns
        ``score__<out.model>__<name>`` (only 1-D, per-token scores; a global score is skipped);
      * ASSERTS the token->residue join is 1:1 -- the retained POLYMER residue keys
        ``(chain_id, auth_resi, insertion_code)`` must be unique. A ligand exploded into many atom
        rows sharing one residue key, a duplicated residue, or a bad insertion-code collapse is
        caught HERE, at write time, rather than silently mis-joined downstream.

    ``ground_truth`` maps a column name to a TOKEN-INDEXED array (length == ``out.n_tokens``); any
    other length is refused (a length mismatch is itself a silent-join hazard). Returns
    ``(single_acts, pair_acts, meta_rows)``; ``pair_acts`` is ``None`` unless ``out.pair`` holds the
    dense interface-subset (all i<j) pairs ``add_chain`` reconstructs, else a clear error is raised.

    Note: ``add_chain`` stamps a single ``chain_id`` onto every row, so call this once per chain.
    """
    tmap = getattr(out, "tokens", None)
    if tmap is None:
        raise ValueError("rows_from_run: RunOutput carries no token map (out.tokens is None).")
    n_tok = int(out.n_tokens)
    if len(tmap) != n_tok:
        raise ValueError(
            f"rows_from_run: token map length {len(tmap)} != out.n_tokens {n_tok} -- the "
            "token<->residue join cannot be trusted."
        )
    if out.single is None:
        raise ValueError("rows_from_run: RunOutput carries no single activations (out.single).")

    chain = list(tmap.chain_id)
    resi = list(tmap.auth_resi)
    ins = list(tmap.insertion_code)
    is_lig = list(tmap.is_ligand)
    is_mod = list(tmap.is_modified)
    tok_idx = list(tmap.token_index)
    aa = list(tmap.aa) if getattr(tmap, "aa", None) is not None else [""] * n_tok

    # ground-truth columns, strictly token-indexed (a length mismatch is a join hazard -> refuse)
    gt: dict[str, np.ndarray] = {}
    for k, v in (ground_truth or {}).items():
        arr = np.asarray(v)
        if arr.shape[0] != n_tok:
            raise ValueError(
                f"rows_from_run: ground_truth column {k!r} has length {arr.shape[0]} != "
                f"n_tokens {n_tok}; ground truth must be TOKEN-indexed so it joins 1:1 to residues."
            )
        gt[k] = arr

    # per-token model scores -> provenance-stamped columns (only per-residue 1-D score arrays)
    sc: dict[str, np.ndarray] = {}
    for name, v in (getattr(out, "scores", None) or {}).items():
        arr = np.asarray(v)
        if arr.ndim == 1 and arr.shape[0] == n_tok:
            sc[f"score__{out.model}__{name}"] = arr

    def _is_special(i: int) -> bool:
        return bool(strip_special and (resi[i] is None) and (not is_lig[i]))

    keep = [i for i in range(n_tok) if not _is_special(i)]

    single_acts = {int(l): np.asarray(out.single[l])[keep] for l in out.single}

    meta_rows: list[dict] = []
    poly_keys: list[tuple] = []
    for i in keep:
        polymer = (not bool(is_lig[i])) and (not bool(is_mod[i]))
        row = {
            "token_index": tok_idx[i],
            "chain_id": chain[i],
            "auth_resi": resi[i],
            "insertion_code": (ins[i] or ""),
            "is_ligand": bool(is_lig[i]),
            "is_modified": bool(is_mod[i]),
            # residue identity carried for polymer rows only (M6 sequence-identity join check);
            # a ligand/modified row carries no residue sequence, so it stays "".
            "aa": (str(aa[i]) if (polymer and aa[i] is not None) else ""),
        }
        if polymer:
            for k, arr in gt.items():
                row[k] = _scalar(arr[i])
            poly_keys.append((chain[i], resi[i], row["insertion_code"]))
        else:
            for k in gt:
                row[k] = None  # a label on a ligand/modified row would be a mis-join
        for col, arr in sc.items():
            row[col] = _scalar(arr[i])
        meta_rows.append(row)

    # 1:1 join assertion (the silent-killer guard): polymer residue keys must be unique.
    if len(poly_keys) != len(set(poly_keys)):
        seen: set = set()
        dups = sorted({k for k in poly_keys if (k in seen) or seen.add(k)})
        raise ValueError(
            "rows_from_run: token->residue join is NOT 1:1 -- the polymer residue key "
            f"(chain_id, auth_resi, insertion_code) repeats for {dups[:5]}"
            f"{' ...' if len(dups) > 5 else ''}. A ligand exploded into atom rows, a duplicated "
            "residue, or a dropped insertion code would mis-join labels; fix the token map."
        )

    pair_acts = _pairs_from_run(out, keep, meta_rows)
    return single_acts, pair_acts, meta_rows


def _pairs_from_run(out, keep: list[int], meta_rows: list[dict]):
    """Reconstruct the dense interface-subset pair activations ``add_chain`` expects, or None.

    ``add_chain`` recomputes the pair set as all i<j combinations of the chain's INTERFACE residues
    (``_interface_indices``), so the activations handed to it must be in exactly that order. We map
    ``out.pair_index`` (token indices) onto the retained rows and reorder; if the provided pairs do
    not densely cover that expected set, we refuse rather than write a mis-ordered pair store.
    """
    if getattr(out, "pair", None) is None:
        return None
    if getattr(out, "pair_index", None) is None:
        raise ValueError("rows_from_run: out.pair present but out.pair_index is None.")
    newpos = {old: k for k, old in enumerate(keep)}
    iface = _interface_indices(meta_rows)
    expected = [(iface[a], iface[b]) for a in range(len(iface)) for b in range(a + 1, len(iface))]
    if not expected:
        return None
    prov: dict[tuple, int] = {}
    pidx = np.asarray(out.pair_index)
    for r in range(pidx.shape[0]):
        ti, tj = int(pidx[r, 0]), int(pidx[r, 1])
        if ti in newpos and tj in newpos:
            i, j = newpos[ti], newpos[tj]
            prov[(i, j) if i < j else (j, i)] = r
    missing = [p for p in expected if p not in prov]
    if missing:
        raise NotImplementedError(
            "rows_from_run: the provided pair activations do not form the dense interface-subset "
            f"(all i<j) pair set CacheWriter.add_chain reconstructs ({len(missing)} of "
            f"{len(expected)} expected pairs absent). Write custom pair sets through add_chain "
            "directly with a matching interface flag."
        )
    order = [prov[p] for p in expected]
    return {int(l): np.asarray(out.pair[l])[order] for l in out.pair}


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
    # aa is the residue identity used by the M6 sequence-identity join assertion; "" == unknown
    df["aa"] = df["aa"].fillna("").astype(str)
    df["is_ligand"] = df["is_ligand"].fillna(False).astype(bool)
    df["is_modified"] = df["is_modified"].fillna(False).astype(bool)
    return df
