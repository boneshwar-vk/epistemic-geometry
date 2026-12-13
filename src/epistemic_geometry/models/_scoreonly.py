"""models._scoreonly — shared machinery for the score-only adapters (AF3, Protenix).

Score-only models (`is_activation_probed=False`) are not probed for activations — their residual
streams are not exposed to this project. We only parse their *outputs*: a confidence JSON and a
predicted structure (mmCIF). So this module provides a dependency-free mmCIF `_atom_site` reader
(stdlib only, no gemmi/biotite required to import or to build the token map) and a base class whose
`hook_single`/`hook_pair` raise `NotImplementedError`.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .base import ModelAdapter, RunOutput, TokenMap

__all__ = ["ScoreOnlyAdapter", "parse_cif_residues", "token_map_from_cif", "load_confidence_json"]

# ============================================================================ #
# UNVERIFIED FACTS for the score-only mmCIF reader -- isolated here, not buried in logic.
# mmCIF _atom_site column names are standard, but these conventions are choices to confirm.
# ============================================================================ #
_REP_ATOM = "CA"  # TODO(weights): confirm representative atom per polymer residue (CA for proteins)
_WATER_COMPS = {"HOH", "WAT", "DOD"}
# Modified-residue detection from het-polymer rows is not yet wired; a single isolated default so
# the fact is not buried inside parse_cif_residues().
_DETECT_MODIFIED_DEFAULT = False  # TODO(weights): confirm modified-residue detection from het polymer rows
# ============================================================================ #


def _iter_atom_site_rows(path: str):
    """Yield dicts of the mmCIF `_atom_site` loop. Minimal, stdlib-only parser.

    Handles the common single-block, single-loop layout AlphaFold3 / Protenix / OpenFold3 emit.
    Not a general mmCIF parser (no multi-line values, no save frames).
    """
    with open(path, "r") as fh:
        lines = fh.readlines()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if line == "loop_":
            # collect the tag block
            tags: list[str] = []
            j = i + 1
            while j < n and lines[j].strip().startswith("_"):
                tags.append(lines[j].strip())
                j += 1
            if any(t.startswith("_atom_site.") for t in tags):
                cols = [t.split(".", 1)[1] if "." in t else t for t in tags]
                # data rows until the next loop_/token/blank
                k = j
                while k < n:
                    raw = lines[k].rstrip("\n")
                    s = raw.strip()
                    if s == "" or s.startswith("#") or s == "loop_" or s.startswith("_") or s.startswith("data_"):
                        break
                    parts = _split_cif_row(raw)
                    if len(parts) == len(cols):
                        yield dict(zip(cols, parts))
                    k += 1
                return
            i = j
        else:
            i += 1


def _split_cif_row(line: str) -> list[str]:
    """Whitespace split honouring single/double quoted tokens."""
    out: list[str] = []
    tok = ""
    quote = ""
    for ch in line:
        if quote:
            if ch == quote:
                quote = ""
            else:
                tok += ch
        elif ch in ("'", '"'):
            quote = ch
        elif ch.isspace():
            if tok != "":
                out.append(tok)
                tok = ""
        else:
            tok += ch
    if tok != "":
        out.append(tok)
    return out


def parse_cif_residues(path: str) -> list[dict]:
    """One row per residue (representative atom), in file order.

    Each row: {chain_id, auth_resi, insertion_code, comp_id, is_ligand, is_modified}.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"structure file not found: {path}")
    residues: list[dict] = []
    seen: set[tuple] = set()
    for row in _iter_atom_site_rows(path):
        group = row.get("group_PDB", "ATOM")
        atom = row.get("label_atom_id", "")
        comp = row.get("label_comp_id", "")
        chain = row.get("auth_asym_id") or row.get("label_asym_id") or "A"
        resi_raw = row.get("auth_seq_id") or row.get("label_seq_id") or "0"
        ins = row.get("pdbx_PDB_ins_code", "")
        if ins in (".", "?", None):
            ins = ""
        try:
            resi = int(resi_raw)
        except ValueError:
            continue
        key = (chain, resi, ins)
        is_het = group.upper() == "HETATM"
        is_water = comp.upper() in _WATER_COMPS
        if is_water:
            continue
        # Representative atom: CA for polymers; for ligands/het take the first atom seen.
        if not is_het and atom != _REP_ATOM:
            continue
        if key in seen:
            continue
        seen.add(key)
        residues.append(
            {
                "chain_id": chain,
                "auth_resi": resi,
                "insertion_code": ins,
                "comp_id": comp,
                "is_ligand": bool(is_het),
                "is_modified": _DETECT_MODIFIED_DEFAULT,  # isolated constant; see top of module
            }
        )
    return residues


def token_map_from_cif(path: str) -> TokenMap:
    residues = parse_cif_residues(path)
    if not residues:
        raise ValueError(f"no residues parsed from {path}")
    return TokenMap(
        chain_id=[r["chain_id"] for r in residues],
        auth_resi=[r["auth_resi"] for r in residues],
        insertion_code=[r["insertion_code"] for r in residues],
        is_ligand=[r["is_ligand"] for r in residues],
        is_modified=[r["is_modified"] for r in residues],
        token_index=list(range(len(residues))),
    )


def load_confidence_json(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"confidence JSON not found: {path}")
    with open(path, "r") as fh:
        return json.load(fh)


class ScoreOnlyAdapter(ModelAdapter):
    """Base for score-only adapters: activation hooks are not available."""

    is_activation_probed = False

    def hook_single(self, out: RunOutput, layers: list[int]) -> dict[int, np.ndarray]:
        self._require_probed()  # always raises NotImplementedError for score-only

    def hook_pair(self, out: RunOutput, layers: list[int]) -> dict[int, np.ndarray] | None:
        self._require_probed()  # always raises NotImplementedError for score-only
