#!/usr/bin/env python3
"""Unit tests for the M5 identity-up-to-isometry FRONTIER (pure numpy; tiny, fast, fully seeded).

These guard the fix for finding M5 (plan_1_critique_and_revision.md): the dictionary comparison is
on IDENTITY-up-to-isometry across a rate-distortion frontier (sweep width x k x >=5 seeds), NOT on
reconstruction/FVU at one matched-bits point. The experiment
`experiments/dict_frontier/run_dict_frontier.py` carries the full (slower) version; this is the
fast CI version."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from epistemic_geometry import dictionaries as D  # noqa: E402
from epistemic_geometry import metrics  # noqa: E402

_SEEDS = (0, 1, 2, 3, 4)


def _planted_circle(seed, N, d, noise=0.02):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, N)
    u = rng.standard_normal(d); u /= np.linalg.norm(u)
    v = rng.standard_normal(d); v -= (v @ u) * u; v /= np.linalg.norm(v)
    X = np.outer(np.cos(th), u) + np.outer(np.sin(th), v) + noise * rng.standard_normal((N, d))
    return th, X


def _circ_native(model, X_tr, X_te, seed):
    return model.angles(X_tr)[:, 0], model.angles(X_te)[:, 0]


def _small_circle_frontier():
    th, X = _planted_circle(7, 240, 12)
    ntr = 160
    families = [
        {"name": "CircularBlock", "points": ["cb"],
         "make": lambda p, s: D.CircularBlock(n_groups=1, seed=s), "recover": _circ_native},
        # fixed width, k sweeps 1->4: k=1 is under-resourced (cannot carry a 2-D angle), k>=2 can.
        {"name": "TopKSAE", "points": [(12, 1), (12, 2), (12, 4)],
         "make": lambda p, s: D.TopKSAE(width=p[0], k=p[1], seed=s, n_steps=120)},
    ]
    fr = D.identity_frontier(X[:ntr], X[ntr:], th[:ntr], th[ntr:], families, _SEEDS, kind="circle")
    return fr, (th, X, ntr)


def test_frontier_scores_identity_not_reconstruction():
    # The frontier axis must be identity-up-to-isometry, NOT mse/r2. Prove it two ways:
    #   (a) rows carry identity fields and NO reconstruction fields;
    #   (b) a recomputed cell equals a DIRECT call to circular_corr_up_to_isometry_split.
    fr, (th, X, ntr) = _small_circle_frontier()
    row = fr["families"][0]["points"][0]
    for key in ("identity_mean", "identity_sd", "identity_lo", "bits_mean"):
        assert key in row
    for forbidden in ("mse", "r2", "fvu"):
        assert forbidden not in row                                   # not a reconstruction metric
    assert row["identity_lo"] == row["identity_mean"] - 2.0 * row["identity_sd"]  # conservative margin
    assert fr["kind"] == "circle" and row["n_seeds"] == len(_SEEDS)
    # (b) independently reproduce the TopKSAE cell at one seed via the public recovery + metric.
    seed = _SEEDS[0]
    sae = D.TopKSAE(width=12, k=2, seed=seed, n_steps=120).fit(X[:ntr])
    hat_tr, hat_te = D.recover_coordinate_from_codes(sae.encode(X[:ntr]), sae.encode(X[ntr:]),
                                                     n_angles=1, seed=seed)
    direct = metrics.circular_corr_up_to_isometry_split(th[:ntr], hat_tr, th[ntr:], hat_te)
    sae_rows = {r["point"]: r for r in fr["families"][1]["points"]}
    assert abs(sae_rows[(12, 2)]["identity_seeds"][0] - direct) < 1e-9   # frontier IS this metric
    assert -1.0 <= direct <= 1.0


def test_frontier_is_monotone_ish_in_bits_and_block_dominates():
    # The frontier has real rate-distortion structure (not a vacuous flat line at 1.0), is
    # monotone-ish once the SAE is resourced enough to carry the 2-D angle, and the geometry-
    # matched block Pareto-dominates it on identity-vs-bits.
    fr, _ = _small_circle_frontier()
    sae = {r["point"]: r for r in fr["families"][1]["points"]}
    # structure: the under-resourced k=1 SAE fragments the angle; k>=2 recovers it.
    assert sae[(12, 1)]["identity_mean"] < 0.80
    assert sae[(12, 2)]["identity_mean"] > 0.90
    # monotone-ish: going from under-resourced (k=1) to resourced (k=2) RAISES identity a lot,
    # and the resourced points stay high (non-collapsing) as k grows further.
    assert sae[(12, 2)]["identity_mean"] > sae[(12, 1)]["identity_mean"] + 0.3
    resourced = sorted([sae[(12, 2)], sae[(12, 4)]], key=lambda r: r["bits_mean"])
    for a, b in zip(resourced, resourced[1:]):
        assert b["identity_mean"] >= a["identity_mean"] - 0.10        # roughly monotone / saturated
    # block dominance (conservative block identity, optimistic SAE identity).
    dom = D.frontier_dominance(fr, "CircularBlock", "TopKSAE")
    assert dom["block_identity_lo"] > 0.90                            # block robustly near-perfect
    assert dom["block_bits"] < min(r["bits_mean"] for r in fr["families"][1]["points"])
    assert dom["dominates"]                                           # no SAE beats block at <= block bits
    # the SAE's best shot over the whole grid does not spuriously EXCEED the block on identity.
    assert dom["sae_best_identity_mean"] <= dom["block_identity_mean"] + 0.03


def test_recover_coordinate_from_codes_is_train_only_and_leakage_safe():
    # The uniform code-space recovery must be fit on TRAIN and must not fish an identity out of
    # shuffled test labels (mirrors the discipline in test_dictionaries.py).
    th, X = _planted_circle(3, 400, 16)
    ntr = 260
    sae = D.TopKSAE(width=24, k=4, seed=0, n_steps=150).fit(X[:ntr])
    hat_tr, hat_te = D.recover_coordinate_from_codes(sae.encode(X[:ntr]), sae.encode(X[ntr:]),
                                                     n_angles=1, seed=0)
    real = metrics.circular_corr_up_to_isometry_split(th[:ntr], hat_tr, th[ntr:], hat_te)
    rng = np.random.default_rng(99)
    shuf = th[ntr:][rng.permutation(len(th) - ntr)]
    fake = metrics.circular_corr_up_to_isometry_split(th[:ntr], hat_tr, shuf, hat_te)
    assert real > 0.90 and abs(fake) < 0.30


def test_matched_bits_still_reconstruction_based_and_unbroken():
    # M5 is ADDITIVE: the frontier is new, but matched_bits must keep its reconstruction contract.
    th, X = _planted_circle(1, 300, 20)
    Xtr, Xte = X[:200], X[200:]

    class _T:
        isometry, level = "circle", "residue"

    table = D.matched_bits([D.CircularBlock(n_groups=1, seed=0),
                            D.TopKSAE(width=48, k=10, seed=0, n_steps=300)], Xtr, Xte, _T())
    rows = {r["name"]: r for r in table["rows"]}
    for r in rows.values():                                          # matched_bits = reconstruction axis
        assert {"bits", "mse", "r2", "n_atoms"} <= set(r)
    assert rows["CircularBlock"]["bits"] < rows["TopKSAE"]["bits"]   # unchanged behaviour


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok:", fn.__name__)
    print(f"\nall {len(fns)} tests passed")


if __name__ == "__main__":
    _run_all()
