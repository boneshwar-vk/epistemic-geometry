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


def test_matched_bits_fair_on_mismatched_geometry():
    # THE control-integrity test. On a EUCLIDEAN rank-2 blob (geometry the circle does NOT
    # match) the CircularBlock reconstructs poorly while a TopKSAE reconstructs ~perfectly.
    # A fair bit accounting MUST make the curved block LOSE here -- it must not "win at equal
    # bits" purely from zero index bits + a log-cheap residual (the old +1.0 Gaussian floor
    # let exactly that happen: r2=0.79 circular beat r2=1.0 scalar). This guards the
    # curved-as-control doctrine: curved may win ONLY when it genuinely reconstructs as well.
    rng = np.random.default_rng(0)
    N, d = 400, 24
    X = rng.standard_normal((N, 2)) @ rng.standard_normal((2, d)) + 0.02 * rng.standard_normal((N, d))
    Xtr, Xte = X[:300], X[300:]
    table = D.matched_bits([D.CircularBlock(n_groups=1, seed=0),
                            D.TopKSAE(width=64, k=4, seed=0, n_steps=900)],
                           Xtr, Xte, _TargetSpec("none"))
    rows = {r["name"]: r for r in table["rows"]}
    block, scalar = rows["CircularBlock"], rows["TopKSAE"]
    assert block["r2"] < 0.9 and scalar["r2"] > 0.98          # circle mismatches, scalar fits
    assert scalar["bits"] < block["bits"]                     # the matching dictionary wins on bits
    # and the curved block's residual is genuinely penalized (not hidden by a log-cheap floor)
    assert block["bits"] > scalar["bits"] + 20.0


def test_matched_bits_curved_still_wins_on_matched_geometry():
    # Sanity companion to the fairness test: on a GENUINE circle the curved block must still
    # win (fewer bits) -- the fix must not simply break the curved block everywhere.
    rng = np.random.default_rng(1)
    th, X = _planted_circle(rng, 400, 24)
    Xtr, Xte = X[:300], X[300:]
    table = D.matched_bits([D.CircularBlock(n_groups=1, seed=0),
                            D.TopKSAE(width=64, k=12, seed=0, n_steps=900)],
                           Xtr, Xte, _TargetSpec("circle"))
    rows = {r["name"]: r for r in table["rows"]}
    assert rows["CircularBlock"]["r2"] > 0.95 and rows["TopKSAE"]["r2"] > 0.95
    assert rows["CircularBlock"]["bits"] < rows["TopKSAE"]["bits"]


def test_residual_bits_are_floored_monotone_and_scalefree():
    # The fixed residual accounting must: floor at 0 when the residual is below coding
    # precision, grow monotonically with residual variance, and be scale-free. (The old
    # `+1.0` Gaussian floor was absolute, not scale-free, and let real variance hide cheaply.)
    from epistemic_geometry.dictionaries import _residual_bits_per_sample as rb
    rng = np.random.default_rng(2)
    sig = rng.standard_normal((500, 16))
    assert rb(np.zeros((500, 16)), sig) == 0.0               # perfect reconstruction -> 0 bits
    tiny = 1e-4 * rng.standard_normal((500, 16))             # below the Q_BITS precision floor
    assert rb(tiny, sig) == 0.0
    r1 = 0.2 * rng.standard_normal((500, 16))
    r2v = 0.5 * rng.standard_normal((500, 16))
    assert 0.0 < rb(r1, sig) < rb(r2v, sig)                  # strictly increasing in residual
    assert abs(rb(r1, sig) - rb(1000.0 * r1, 1000.0 * sig)) < 1e-6   # scale-free
    # also scale-free end-to-end through a block's n_bits
    _, X = _planted_circle(rng, 400, 24)
    cb = D.CircularBlock(n_groups=1, seed=0)
    b1 = cb.fit(X[:300]).n_bits(X[300:])
    b2 = D.CircularBlock(n_groups=1, seed=0).fit(X[:300] * 1000.0).n_bits(X[300:] * 1000.0)
    assert abs(b1 - b2) < 1e-6


def test_blocks_are_train_only_and_leakage_safe():
    # Unsupervised fits must use TRAIN rows only; encoding TEST must use only train-fit params.
    rng = np.random.default_rng(3)
    th, X = _planted_circle(rng, 500, 24)
    Xtr, Xte = X[:300], X[300:]
    th_tr, th_te = th[:300], th[300:]
    cb = D.CircularBlock(n_groups=1, seed=0).fit(Xtr)
    enc_a = cb.encode(Xte)
    # re-encoding the SAME test rows after fitting a *different* block on more data must be
    # independent of that other fit -- encode depends only on this block's stored train params
    _ = D.CircularBlock(n_groups=2, seed=1).fit(X)            # a fit that DID see test rows
    assert np.allclose(enc_a, cb.encode(Xte))                 # original block unchanged
    # Leakage: recovered angle aligns to truth via TRAIN-fit/TEST-score, but shuffling the
    # test truth labels collapses it (the identity is in the data, not fished from the gauge).
    ah_tr = cb.angles(Xtr)[:, 0]; ah_te = cb.angles(Xte)[:, 0]
    real = metrics.circular_corr_up_to_isometry_split(th_tr, ah_tr, th_te, ah_te)
    shuf = metrics.circular_corr_up_to_isometry_split(th_tr, ah_tr,
                                                      th_te[rng.permutation(len(th_te))], ah_te)
    assert real > 0.95 and abs(shuf) < 0.2
    # A block fit on STRUCTURELESS noise cannot manufacture a circle identity vs unrelated truth
    Xn = rng.standard_normal((400, 24))
    nb = D.CircularBlock(n_groups=1, seed=0).fit(Xn[:250])
    ah = nb.angles(Xn[250:])[:, 0]
    fake = rng.uniform(0, 2 * np.pi, 150)
    assert abs(metrics.circular_corr_up_to_isometry_split(
        fake[:75], nb.angles(Xn[250:325])[:, 0], fake[75:], nb.angles(Xn[325:400])[:, 0])) < 0.3


def test_isa_torus_factor_fit_is_train_only():
    # isa_torus_factor must recover the planted torus on HELD-OUT rows when the transform is
    # fit on train (TorusBlock path), and must NOT align to shuffled test labels.
    rng = np.random.default_rng(4)
    M_ = 700
    t1 = rng.uniform(0, 2 * np.pi, M_); t2 = rng.uniform(0, 2 * np.pi, M_)
    d = 20
    bas = [rng.standard_normal(d) for _ in range(4)]
    X = (np.outer(np.cos(t1), bas[0]) + np.outer(np.sin(t1), bas[1])
         + np.outer(np.cos(t2), bas[2]) + np.outer(np.sin(t2), bas[3])
         + 0.02 * rng.standard_normal((M_, d)))
    tb = D.TorusBlock(n_groups=1, seed=0).fit(X[:500])
    ang_te = tb.angles(X[500:])[:, 0, :]
    true_te = np.c_[t1, t2][500:]
    assert metrics.toroidal_corr_split(ang_te[:100], true_te[:100],
                                       ang_te[100:], true_te[100:]) > 0.85
    sh = true_te[rng.permutation(len(true_te))]
    assert metrics.toroidal_corr_split(ang_te[:100], sh[:100], ang_te[100:], sh[100:]) < 0.3


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok:", fn.__name__)
    print(f"\nall {len(fns)} tests passed")


if __name__ == "__main__":
    _run_all()
