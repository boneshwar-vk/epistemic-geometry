#!/usr/bin/env python3
"""dict_frontier -- the M5 fix: dictionary comparison on IDENTITY-up-to-isometry across a
rate-distortion FRONTIER, not reconstruction/FVU at one matched-bits point.

Context (plan_1_critique_and_revision.md, finding M5 / reviewer C R6, and §3.1-A): the C1 claim
is that a low-dimensional block of activations carries the physical coordinate *up to the gauge*
(O(2) for an angle, product-O(2) for a torus). The old `matched_bits` compared dictionaries on
RECONSTRUCTION (bits/MSE/r2) at ONE matched-bits point from ONE SAE fit -- which "measures
reconstruction, not identity," and an under-resourced/under-trained SAE "fragments an angle into
arcs" partly *because* it is under-trained. The honest control gives the SAE its best shot: sweep
(width, k) x >=5 seeds and plot the IDENTITY metric (`circular_corr_up_to_isometry_split` /
`toroidal_corr_split`) as a function of the code bits already defined by `n_bits`.

This script plants a clean circle AND a clean torus, builds the frontier for the geometry-matched
block vs the scalar TopK-SAE, prints an ASCII table (bits vs identity mean +-2SD per family), and
asserts the honest scientific invariant: the geometry-matched block reaches HIGH identity at LOW
bits and PARETO-DOMINATES the SAE frontier -- the SAE can only approach the block's identity by
spending strictly MORE description-length bits, and even its best point over the whole grid does
not spuriously EXCEED the block on identity. Runnable as `python experiments/dict_frontier/
run_dict_frontier.py` (prints the frontier, exits nonzero on a broken invariant).
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_REPO, "src"))

from epistemic_geometry.dictionaries import (CircularBlock, TopKSAE,  # noqa: E402
                                             TorusBlock, frontier_dominance,
                                             identity_frontier)
from epistemic_geometry.util import rng_for  # noqa: E402

_SEEDS = (0, 1, 2, 3, 4)          # >=5 seeds per frontier point (M5 requirement)


# --------------------------------------------------------------------------- #
# planted manifolds (clean, orthonormal carrier directions; isotropic noise)
# --------------------------------------------------------------------------- #
def plant_circle(seed: int, N: int, d: int, noise: float):
    rng = rng_for(seed)
    th = rng.uniform(0, 2 * np.pi, N)
    u = rng.standard_normal(d); u /= np.linalg.norm(u)
    v = rng.standard_normal(d); v -= (v @ u) * u; v /= np.linalg.norm(v)
    X = np.outer(np.cos(th), u) + np.outer(np.sin(th), v) + noise * rng.standard_normal((N, d))
    return th, X


def plant_torus(seed: int, N: int, d: int, noise: float):
    rng = rng_for(seed)
    t1 = rng.uniform(0, 2 * np.pi, N)
    t2 = rng.uniform(0, 2 * np.pi, N)
    Q, _ = np.linalg.qr(rng.standard_normal((d, 4)))     # orthonormal carrier directions
    b = [Q[:, i] for i in range(4)]
    X = (np.outer(np.cos(t1), b[0]) + np.outer(np.sin(t1), b[1])
         + np.outer(np.cos(t2), b[2]) + np.outer(np.sin(t2), b[3])
         + noise * rng.standard_normal((N, d)))
    return np.c_[t1, t2], X


# native block read-outs (the block's OWN intended decoder = its best shot) ---- #
def _circ_native(model, X_tr, X_te, seed):
    return model.angles(X_tr)[:, 0], model.angles(X_te)[:, 0]


def _torus_native(model, X_tr, X_te, seed):
    return model.angles(X_tr)[:, 0, :], model.angles(X_te)[:, 0, :]


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _print_frontier(title: str, frontier: dict) -> None:
    print(f"\n{title}  (identity metric: "
          f"{'circular_corr_up_to_isometry_split' if frontier['kind'] == 'circle' else 'toroidal_corr_split'}; "
          f"{len(frontier['seeds'])} seeds/point)")
    print(f"  {'family':14s} {'point':>10s} {'bits':>8s}   {'identity (mean +-2SD)':>24s}")
    print("  " + "-" * 62)
    for fam in frontier["families"]:
        for r in fam["points"]:
            lo, hi = r["identity_mean"] - 2 * r["identity_sd"], r["identity_mean"] + 2 * r["identity_sd"]
            print(f"  {fam['name']:14s} {str(r['point']):>10s} {r['bits_mean']:8.1f}   "
                  f"{r['identity_mean']:6.3f}  [{lo:6.3f}, {hi:6.3f}]")


def _check(cond: bool, msg: str) -> None:
    status = "PASS" if cond else "FAIL"
    print(f"    [{status}] {msg}")
    if not cond:
        raise AssertionError(msg)


# --------------------------------------------------------------------------- #
# the two frontiers + the honest invariant
# --------------------------------------------------------------------------- #
def run_circle():
    th, X = plant_circle(seed=11, N=600, d=20, noise=0.02)
    ntr = 400
    families = [
        {"name": "CircularBlock", "points": ["n_groups=1"],
         "make": lambda p, s: CircularBlock(n_groups=1, seed=s), "recover": _circ_native},
        # SAE swept across width x k: (w, 1) is under-resourced (one atom cannot carry a 2-D
        # angle -> it fragments the circle into arcs); (w, k>=2) can.
        {"name": "TopKSAE",
         "points": [(16, 1), (16, 2), (24, 4), (32, 8), (48, 12)],
         "make": lambda p, s: TopKSAE(width=p[0], k=p[1], seed=s, n_steps=700)},
    ]
    fr = identity_frontier(X[:ntr], X[ntr:], th[:ntr], th[ntr:], families, _SEEDS, kind="circle")
    _print_frontier("CIRCLE frontier (planted S^1)", fr)
    dom = frontier_dominance(fr, "CircularBlock", "TopKSAE")
    sae = next(f for f in fr["families"] if f["name"] == "TopKSAE")["points"]
    sae_min_id = min(r["identity_mean"] for r in sae)
    sae_max_id = max(r["identity_mean"] for r in sae)
    sae_min_bits = min(r["bits_mean"] for r in sae)
    print("  invariant:")
    _check(dom["block_identity_lo"] > 0.90,
           f"block reaches HIGH identity (mean-2SD={dom['block_identity_lo']:.3f} > 0.90) at LOW bits ({dom['block_bits']:.1f})")
    _check(dom["block_bits"] < sae_min_bits,
           f"block is the CHEAPEST code ({dom['block_bits']:.1f} bits < cheapest SAE {sae_min_bits:.1f} bits)")
    _check(dom["dominates"],
           "block PARETO-DOMINATES: no SAE point reaches the block's identity at <= the block's bits")
    _check(dom["sae_best_identity_mean"] <= dom["block_identity_mean"] + 0.03,
           f"SAE best shot (id={dom['sae_best_identity_mean']:.3f} @ {dom['sae_best_identity_bits']:.1f} bits) "
           f"does NOT spuriously exceed the block (id={dom['block_identity_mean']:.3f})")
    _check(sae_min_id < 0.80 and sae_max_id > 0.90,
           f"frontier has real structure: under-resourced SAE fragments (min id={sae_min_id:.3f} < 0.80) "
           f"while a resourced SAE recovers it (max id={sae_max_id:.3f} > 0.90)")
    return fr, dom


def run_torus():
    truth, X = plant_torus(seed=21, N=1200, d=16, noise=0.02)
    ntr = 840
    families = [
        {"name": "TorusBlock", "points": ["n_groups=1"],
         "make": lambda p, s: TorusBlock(n_groups=1, seed=s), "recover": _torus_native},
        {"name": "TopKSAE",
         "points": [(16, 2), (24, 4), (32, 8), (48, 12)],
         "make": lambda p, s: TopKSAE(width=p[0], k=p[1], seed=s, n_steps=700)},
    ]
    fr = identity_frontier(X[:ntr], X[ntr:], truth[:ntr], truth[ntr:], families, _SEEDS, kind="torus")
    _print_frontier("TORUS frontier (planted T^2)", fr)
    dom = frontier_dominance(fr, "TorusBlock", "TopKSAE")
    sae = next(f for f in fr["families"] if f["name"] == "TopKSAE")["points"]
    sae_min_bits = min(r["bits_mean"] for r in sae)
    print("  invariant:")
    _check(dom["block_identity_mean"] > 0.85,
           f"torus block reaches HIGH identity (mean={dom['block_identity_mean']:.3f} > 0.85) at LOW bits ({dom['block_bits']:.1f})")
    _check(dom["block_bits"] < sae_min_bits,
           f"torus block is the CHEAPEST code ({dom['block_bits']:.1f} bits < cheapest SAE {sae_min_bits:.1f} bits)")
    _check(dom["dominates"],
           "torus block PARETO-DOMINATES: no SAE point reaches its identity at <= its bits")
    _check(dom["sae_best_identity_mean"] <= dom["block_identity_mean"] + 0.03,
           f"SAE best shot (id={dom['sae_best_identity_mean']:.3f} @ {dom['sae_best_identity_bits']:.1f} bits) "
           f"does NOT spuriously exceed the torus block (id={dom['block_identity_mean']:.3f})")
    _check(dom["sae_best_identity_bits"] > 1.3 * dom["block_bits"],
           f"SAE only approaches the block by spending >1.3x the bits "
           f"({dom['sae_best_identity_bits']:.1f} > {1.3 * dom['block_bits']:.1f})")
    return fr, dom


def main() -> int:
    print("=" * 66)
    print("M5: dictionary comparison on the IDENTITY axis across a FRONTIER")
    print("=" * 66)
    run_circle()
    run_torus()
    print("\nAll frontier invariants hold: the geometry-matched code wins on "
          "identity-up-to-isometry per bit (rate-distortion dominance).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
