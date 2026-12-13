"""Deterministic ground-truth label functions (interfaces.md §2).

Labels are computed from the EXPERIMENTAL structure / annotation -- never from any model.
They are joined to activations at analysis time (plumbing contract #1), never baked into the cache.

What is implemented here as pure numpy math (no structure-parsing dependency):
- ``phi_psi``      -- backbone dihedrals from N/CA/C coordinate arrays.
- ``helix_phase``  -- helical-wheel phase from residue index (an alpha helix is ~3.6 res/turn).
- ``contacts``     -- CA--CA contact map from coordinates with a distance threshold.
- ``rel_sasa``     -- relative SASA by normalising PRECOMPUTED absolute SASA against the
                      Tien et al. (2013) theoretical maximum ASA per residue type.

What needs a structure/annotation engine (DSSP, FreeSASA, mdtraj, biotite) raises a clear
``NotImplementedError`` naming the dependency, rather than importing it. This module must import
with numpy alone (no torch / mdtraj / biotite / freesasa at import time).
"""
from __future__ import annotations

import numpy as np

from ..util import MATH, as_math

__all__ = [
    "phi_psi",
    "rel_sasa",
    "secondary_structure",
    "helix_phase",
    "contacts",
    "MAX_ASA_TIEN2013",
]

# Tien et al. (2013) "theoretical" maximum accessible surface area (A^2) per residue type.
# Used only to normalise an externally computed absolute SASA -> relative SASA; pure arithmetic.
MAX_ASA_TIEN2013: dict[str, float] = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLU": 223.0, "GLN": 225.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

_HELIX_RES_PER_TURN = 3.6  # alpha-helix: ~3.6 residues per turn -> ~100 deg of phase per residue


# --------------------------------------------------------------------------- #
# Pure-math core
# --------------------------------------------------------------------------- #
def _wrap(theta: np.ndarray) -> np.ndarray:
    """Wrap angle(s) to (-pi, pi]."""
    return (as_math(theta) + np.pi) % (2.0 * np.pi) - np.pi


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Signed dihedral angle (radians, in (-pi, pi]) about the p1-p2 axis, vectorised over rows."""
    p0, p1, p2, p3 = (as_math(p) for p in (p0, p1, p2, p3))
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1n = b1 / (np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-12)
    v = b0 - np.sum(b0 * b1n, axis=-1, keepdims=True) * b1n
    w = b2 - np.sum(b2 * b1n, axis=-1, keepdims=True) * b1n
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1n, v) * w, axis=-1)
    return np.arctan2(y, x)


def _coords_as_ncac(structure) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coerce an accepted coordinate container to (N, CA, C) arrays of shape (n_res, 3).

    Accepts a dict with keys {"N","CA","C"} of (n_res,3) arrays, or an (n_res,3,3) / (n_res,4,3)
    array ordered N, CA, C[, O]. Anything else -> NotImplementedError (needs a parser).
    """
    if isinstance(structure, dict):
        try:
            N = as_math(structure["N"]); CA = as_math(structure["CA"]); C = as_math(structure["C"])
        except KeyError as e:  # pragma: no cover - defensive
            raise NotImplementedError(
                "phi_psi needs backbone coordinates: pass a dict with 'N','CA','C' arrays, "
                "or an (n_res,3,3) array. Parsing a structure file/object requires "
                "'biotite' or 'mdtraj' (not a dependency of this module)."
            ) from e
        return N, CA, C
    arr = np.asarray(structure)
    if arr.ndim == 3 and arr.shape[1] >= 3 and arr.shape[2] == 3:
        return as_math(arr[:, 0]), as_math(arr[:, 1]), as_math(arr[:, 2])
    raise NotImplementedError(
        "phi_psi could not interpret the input as backbone coordinates. Pass a dict with "
        "'N','CA','C' (n_res,3) arrays or an (n_res,3,3) array. Parsing a PDB/mmCIF structure "
        "object requires 'biotite' or 'mdtraj', which this pure-math module does not import."
    )


def phi_psi(structure) -> np.ndarray:
    """Backbone dihedrals (phi, psi) in radians from N/CA/C coordinates.

    Parameters
    ----------
    structure : dict{'N','CA','C'} of (n_res,3) arrays, or (n_res,3,3)/(n_res,4,3) array (N,CA,C[,O]).

    Returns
    -------
    (n_res, 2) float array, columns [phi, psi], in (-pi, pi].
      phi[i] = dihedral(C[i-1], N[i], CA[i], C[i])   -> phi[0]  = NaN
      psi[i] = dihedral(N[i], CA[i], C[i], N[i+1])   -> psi[-1] = NaN

    Note: computing dihedrals from EXPERIMENTAL coordinates is pure math (done here). Deriving
    coordinates by PARSING a structure file needs 'biotite'/'mdtraj' and raises NotImplementedError.
    """
    N, CA, C = _coords_as_ncac(structure)
    n = N.shape[0]
    out = np.full((n, 2), np.nan, dtype=MATH)
    if n >= 2:
        # phi[i] uses C[i-1] -> defined for i = 1..n-1
        out[1:, 0] = _dihedral(C[:-1], N[1:], CA[1:], C[1:])
        # psi[i] uses N[i+1] -> defined for i = 0..n-2
        out[:-1, 1] = _dihedral(N[:-1], CA[:-1], C[:-1], N[1:])
    return out


def helix_phase(residue_index, residues_per_turn: float = _HELIX_RES_PER_TURN,
                phase0: float = 0.0) -> np.ndarray:
    """Helical-wheel phase (radians, (-pi, pi]) as a function of residue index -- pure math.

    phase(i) = wrap(phase0 + 2*pi * i / residues_per_turn). For an ideal alpha-helix
    (residues_per_turn = 3.6) consecutive residues advance ~100 deg and the phase returns to
    baseline every ~3.6 residues (the wrap-closure the circular probe reads).

    residue_index may be a scalar or an array (any shape). Returns the same shape (float).
    """
    i = as_math(residue_index)
    return _wrap(phase0 + 2.0 * np.pi * i / float(residues_per_turn))


def contacts(structure, threshold: float = 8.0, min_seq_sep: int = 1) -> np.ndarray:
    """Residue--residue contact map from CA coordinates -- pure math.

    Parameters
    ----------
    structure : (n_res,3) array of CA coordinates, or a dict with a 'CA' key, or an
                (n_res,>=2,3) backbone array (CA taken as atom index 1).
    threshold : CA--CA distance (Angstrom) below which a contact is called (default 8.0).
    min_seq_sep : minimum |i-j| for a pair to count (default 1 excludes the diagonal).

    Returns
    -------
    (n_res, n_res) symmetric boolean array; diagonal and |i-j| < min_seq_sep are False.
    """
    if isinstance(structure, dict):
        if "CA" not in structure:
            raise NotImplementedError(
                "contacts needs CA coordinates: pass a (n_res,3) array, a dict with 'CA', or an "
                "(n_res,>=2,3) backbone array. Parsing a structure object needs 'biotite'/'mdtraj'."
            )
        ca = as_math(structure["CA"])
    else:
        arr = np.asarray(structure)
        if arr.ndim == 2 and arr.shape[1] == 3:
            ca = as_math(arr)
        elif arr.ndim == 3 and arr.shape[1] >= 2 and arr.shape[2] == 3:
            ca = as_math(arr[:, 1])  # N, CA, C... -> CA is index 1
        else:
            raise NotImplementedError(
                "contacts could not interpret the input as CA coordinates. Pass a (n_res,3) array, "
                "a dict with 'CA', or an (n_res,>=2,3) backbone array. Parsing a structure file "
                "object needs 'biotite'/'mdtraj', which this pure-math module does not import."
            )
    n = ca.shape[0]
    d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    cm = d < float(threshold)
    sep = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    cm &= sep >= int(min_seq_sep)
    return cm


def rel_sasa(sasa=None, resnames=None, *, structure=None) -> np.ndarray:
    """Relative solvent-accessible surface area per residue, in [0, ~1] -- pure math core.

    Given a PRECOMPUTED absolute SASA (A^2) and residue 3-letter names, returns
    ``sasa / MAX_ASA_TIEN2013[resname]`` (Tien et al. 2013 theoretical maxima). This is the
    non-periodic double-dissociation control target.

    Computing the absolute SASA itself FROM a structure requires 'freesasa' (or DSSP/'mdtraj'),
    which this module does not import; calling with ``structure=`` (or without sasa/resnames)
    raises NotImplementedError naming that dependency.
    """
    if structure is not None or sasa is None or resnames is None:
        raise NotImplementedError(
            "rel_sasa from a structure requires absolute SASA from 'freesasa' (or DSSP via "
            "'mdtraj'/'biotite'), which this pure-math module does not import. Pass precomputed "
            "`sasa` (A^2, per residue) and `resnames` (3-letter) to get the pure-math normalisation."
        )
    sasa = as_math(sasa)
    names = [str(r).upper() for r in resnames]
    if len(names) != sasa.shape[0]:
        raise ValueError(f"rel_sasa: got {sasa.shape[0]} sasa values but {len(names)} resnames")
    maxasa = np.array([MAX_ASA_TIEN2013.get(r, np.nan) for r in names], dtype=MATH)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sasa / maxasa


# --- 3-state coarse helper used only when phi/psi are supplied (documented approximation) --- #
def _coarse_ss_from_rama(phi: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Very coarse 3-state (H/E/C) call from (phi,psi) Ramachandran regions. NOT DSSP."""
    phi = as_math(phi); psi = as_math(psi)
    ss = np.full(phi.shape, "C", dtype="<U1")
    helix = (phi >= -np.deg2rad(160)) & (phi <= -np.deg2rad(20)) & \
            (psi >= -np.deg2rad(120)) & (psi <= np.deg2rad(50))
    sheet = (phi >= -np.deg2rad(180)) & (phi <= -np.deg2rad(40)) & \
            (psi >= np.deg2rad(90)) & (psi <= np.deg2rad(180))
    ss[sheet] = "E"
    ss[helix] = "H"
    ss[np.isnan(phi) | np.isnan(psi)] = "C"
    return ss


def secondary_structure(structure=None, *, phi=None, psi=None, scheme: str = "dssp") -> np.ndarray:
    """Per-residue secondary structure.

    The canonical label is DSSP (hydrogen-bond based), which requires 'mdtraj' or 'biotite'
    (and a DSSP engine) to compute from a structure -- NOT imported here. Calling with a
    ``structure`` (or scheme='dssp' without phi/psi) raises NotImplementedError naming the
    dependency.

    As a pure-math convenience (NOT a substitute for DSSP) a coarse 3-state H/E/C call is
    returned when both ``phi`` and ``psi`` arrays are supplied and ``scheme='rama'``.
    """
    if scheme == "rama" and phi is not None and psi is not None:
        return _coarse_ss_from_rama(np.asarray(phi), np.asarray(psi))
    raise NotImplementedError(
        "secondary_structure (DSSP) requires a hydrogen-bond assignment from 'mdtraj' or "
        "'biotite' + a DSSP engine, which this pure-math module does not import. For a coarse, "
        "non-DSSP approximation, pass phi=..., psi=..., scheme='rama'."
    )
