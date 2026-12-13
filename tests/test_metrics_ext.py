#!/usr/bin/env python3
"""Unit tests for the §7 metrics additions (pure numpy; tiny, fast, fully seeded)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from epistemic_geometry import metrics  # noqa: E402


def test_toroidal_corr_clean_planted_torus():
    rng = np.random.default_rng(0)
    t1 = rng.uniform(0, 2 * np.pi, 2000)
    t2 = rng.uniform(0, 2 * np.pi, 2000)
    true2 = np.c_[t1, t2]
    # per-factor O(2) isometry (reflect factor 0, rotate factor 1) + tiny noise
    hat2 = np.c_[-t1 + 0.7, t2 + 1.3] + 0.02 * rng.standard_normal((2000, 2))
    assert metrics.toroidal_corr(true2, hat2) > 0.98
    # a swap of the two factors must still align to ~1
    hat_swapped = np.c_[t2 + 0.4, -t1 + 2.0] + 0.02 * rng.standard_normal((2000, 2))
    assert metrics.toroidal_corr(true2, hat_swapped) > 0.98
    # independent angles -> no toroidal agreement
    rnd = rng.uniform(0, 2 * np.pi, (2000, 2))
    assert metrics.toroidal_corr(true2, rnd) < 0.3


def test_depth_star_monotonic_and_robust():
    L = 10
    layers = np.arange(L)
    early = {int(l): float(np.exp(-((l - 2) ** 2) / 2.0)) for l in layers}
    late = {int(l): float(np.exp(-((l - 7) ** 2) / 2.0)) for l in layers}
    assert metrics.depth_star(late, L) > metrics.depth_star(early, L)
    # peak location sets the fractional depth (~2/9 and ~7/9)
    assert abs(metrics.depth_star(early, L) - 2 / 9) < 0.08
    assert abs(metrics.depth_star(late, L) - 7 / 9) < 0.08
    # robust to a single noisy layer: a lone spike far from the true peak must not win
    rng = np.random.default_rng(1)
    noisy = dict(late)
    noisy[0] = noisy[7] - 0.05  # near-peak distractor at a shallow layer
    for l in layers:
        noisy[int(l)] += 0.01 * rng.standard_normal()
    assert metrics.depth_star(noisy, L) > 0.5


def test_delta_ell_recovers_planted_sign():
    L = 8
    layers = np.arange(L)
    # truth decodability peaks EARLY (layer 2), model confidence peaks LATE (layer 6)
    truth = {int(l): float(np.exp(-((l - 2) ** 2) / 2.0)) for l in layers}
    score = {int(l): float(np.exp(-((l - 6) ** 2) / 2.0)) for l in layers}
    assert metrics.delta_ell(truth, score, L) < 0           # truth shallower than confidence
    assert metrics.delta_ell(score, truth, L) > 0           # symmetric opposite
    assert abs(metrics.delta_ell(truth, truth, L)) < 1e-9    # identical -> zero


def test_delong_ci_brackets_separable_auroc():
    rng = np.random.default_rng(2)
    labels = np.r_[np.ones(120), np.zeros(120)].astype(int)
    scores = np.r_[rng.normal(2.0, 1.0, 120), rng.normal(0.0, 1.0, 120)]
    auc, lo, hi = metrics.delong_ci(scores, labels)
    assert lo <= auc <= hi
    assert auc > 0.9 and 0.0 <= lo <= hi <= 1.0
    # DeLong point estimate must equal the rank-based auroc
    assert abs(auc - metrics.auroc(scores, labels)) < 1e-6
    # empty class -> safe default
    assert metrics.delong_ci(scores, np.ones(240, dtype=int)) == (0.5, 0.0, 1.0)


def test_principal_angles_and_random_null():
    rng = np.random.default_rng(3)
    d = 12
    U = rng.standard_normal((d, 3))
    # identical subspace -> all principal angles ~0
    ang_same = metrics.principal_angles(U, U.copy())
    assert np.all(ang_same < 1e-6)
    # a subspace sharing one direction has a near-zero smallest angle
    V = np.c_[U[:, 0], rng.standard_normal((d, 2))]
    ang_shared = metrics.principal_angles(U, V)
    assert ang_shared[0] < 1e-6
    # the identical-subspace overlap is far below the random-subspace null
    null = metrics.principal_angles_random_null(d, 3, 3, seed=4, n_samples=100)
    assert ang_same.max() < null[:, 0].mean()


def test_wrap_closure_closed_vs_open():
    t = np.linspace(0, 2 * np.pi, 64)              # endpoint at 2*pi included
    closed = np.cos(t)                              # returns to baseline
    assert metrics.wrap_closure(closed) < 0.05
    ramp = t.copy()                                 # does not close
    assert metrics.wrap_closure(ramp) > 0.5


def test_betti_circle_vs_cluster():
    rng = np.random.default_rng(5)
    th = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    circle = np.c_[np.cos(th), np.sin(th)] + 0.02 * rng.standard_normal((80, 2))
    blob = rng.standard_normal((80, 2))
    b_circle = metrics.betti(circle, maxdim=2)
    b_blob = metrics.betti(blob, maxdim=2)
    assert b_circle[0] == 1 and b_circle[1] == 1      # one loop
    assert b_blob[1] == 0                             # no loop in a gaussian blob


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok:", fn.__name__)
    print(f"\nall {len(fns)} tests passed")


if __name__ == "__main__":
    _run_all()
