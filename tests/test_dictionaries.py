#!/usr/bin/env python3
"""Unit tests for epistemic_geometry.dictionaries (pure numpy; tiny, fast, fully seeded)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from epistemic_geometry import dictionaries as D  # noqa: E402
from epistemic_geometry import metrics  # noqa: E402


class _TargetSpec:
    """Duck-typed stand-in for data.targets.TargetSpec (we must NOT import the real one)."""

    def __init__(self, isometry, level="residue"):
        self.isometry = isometry
        self.level = level


def _r2(X, X_hat):
    mse = float(np.mean((X - X_hat) ** 2))
    denom = float(np.mean((X - X.mean(0)) ** 2))
    return 1.0 - mse / denom


def _planted_circle(rng, N, d, noise=0.02):
    th = rng.uniform(0, 2 * np.pi, N)
    u, v = rng.standard_normal(d), rng.standard_normal(d)
    X = np.outer(np.cos(th), u) + np.outer(np.sin(th), v) + noise * rng.standard_normal((N, d))
    return th, X


def test_topksae_reconstructs_lowrank_and_bits_scale():
    rng = np.random.default_rng(0)
    N, d, r = 400, 20, 3
    X = rng.standard_normal((N, r)) @ rng.standard_normal((r, d)) + 0.01 * rng.standard_normal((N, d))
    Xtr, Xte = X[:300], X[300:]
    sae = D.TopKSAE(width=48, k=8, seed=0, n_steps=800).fit(Xtr)
    assert _r2(Xte, sae.decode(sae.encode(Xte))) > 0.95        # train-only fit generalizes
    # n_bits is sensible: a compressible low-rank signal costs fewer bits than pure noise
    noise = rng.standard_normal((N, d))
    sae_noise = D.TopKSAE(width=48, k=8, seed=0, n_steps=800).fit(noise[:300])
    assert sae.n_bits(Xte) < sae_noise.n_bits(noise[300:])
    # more active atoms -> more index+value bits on the same signal
    wide = D.TopKSAE(width=48, k=20, seed=0, n_steps=800).fit(Xtr)
    assert wide.n_bits(Xte) > sae.n_bits(Xte)


def test_circularblock_recovers_planted_circle():
    rng = np.random.default_rng(1)
    th, X = _planted_circle(rng, 400, 24)
    Xtr, Xte = X[:300], X[300:]
    cb = D.CircularBlock(n_groups=1, seed=0).fit(Xtr)
    th_hat = cb.angles(Xte)[:, 0]
    assert metrics.circular_corr_up_to_isometry(th[300:], th_hat) > 0.97
    assert _r2(Xte, cb.decode(cb.encode(Xte))) > 0.95


def test_matched_bits_scalar_needs_more_atoms_than_block():
    rng = np.random.default_rng(2)
    th, X = _planted_circle(rng, 400, 24)
    Xtr, Xte = X[:300], X[300:]
    models = [D.CircularBlock(n_groups=1, seed=0),
              D.TopKSAE(width=64, k=12, seed=0, n_steps=900)]
    table = D.matched_bits(models, Xtr, Xte, _TargetSpec("circle"))
    rows = {r["name"]: r for r in table["rows"]}
    block, scalar = rows["CircularBlock"], rows["TopKSAE"]
    assert table["isometry"] == "circle"                       # target read via duck typing
    # both reconstruct the circle well...
    assert block["r2"] > 0.9 and scalar["r2"] > 0.9
    # ...but the scalar dictionary pays MORE atoms and MORE description-length bits
    assert scalar["n_atoms"] > block["n_atoms"]
    assert scalar["bits"] > block["bits"]


def test_isa_torus_factor_beats_pca():
    rng = np.random.default_rng(3)
    M = 600
    t1 = rng.uniform(0, 2 * np.pi, M)
    t2 = rng.uniform(0, 2 * np.pi, M)
    base = np.stack([np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2)], axis=1)
    Q = np.linalg.qr(rng.standard_normal((4, 4)))[0]           # unknown rotation (equal radii)
    code4d = base @ Q + 0.02 * rng.standard_normal((M, 4))
    true2 = np.c_[t1, t2]
    h1, h2 = D.isa_torus_factor(code4d, seed=0)
    isa = metrics.toroidal_corr(true2, np.c_[h1, h2])
    cc = code4d - code4d.mean(0)
    _, _, Vt = np.linalg.svd(cc, full_matrices=False)
    y = cc @ Vt.T
    pca = metrics.toroidal_corr(true2, np.c_[np.arctan2(y[:, 1], y[:, 0]),
                                             np.arctan2(y[:, 3], y[:, 2])])
    assert isa > 0.95
    assert isa > pca + 0.1                                     # clearly better than raw PCA


def test_torusblock_recovers_planted_torus():
    rng = np.random.default_rng(4)
    M, d = 600, 20
    t1 = rng.uniform(0, 2 * np.pi, M)
    t2 = rng.uniform(0, 2 * np.pi, M)
    bas = [rng.standard_normal(d) for _ in range(4)]
    X = (np.outer(np.cos(t1), bas[0]) + np.outer(np.sin(t1), bas[1])
         + np.outer(np.cos(t2), bas[2]) + np.outer(np.sin(t2), bas[3])
         + 0.02 * rng.standard_normal((M, d)))
    Xtr, Xte = X[:450], X[450:]
    tb = D.TorusBlock(n_groups=1, seed=0).fit(Xtr)
    ang = tb.angles(Xte)[:, 0, :]
    assert metrics.toroidal_corr(np.c_[t1, t2][450:], ang) > 0.9
    assert _r2(Xte, tb.decode(tb.encode(Xte))) > 0.9


def test_euclideanblock_reconstructs_block_sparse():
    rng = np.random.default_rng(5)
    N, d = 400, 24
    X = rng.standard_normal((N, 4)) @ rng.standard_normal((4, d)) + 0.02 * rng.standard_normal((N, d))
    Xtr, Xte = X[:300], X[300:]
    eb = D.EuclideanBlock(n_groups=8, b=3, l0=3, seed=0, n_steps=700).fit(Xtr)
    assert _r2(Xte, eb.decode(eb.encode(Xte))) > 0.9
    assert eb.n_bits(Xte) > 0.0


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok:", fn.__name__)
    print(f"\nall {len(fns)} tests passed")


if __name__ == "__main__":
    _run_all()
