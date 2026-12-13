#!/usr/bin/env python3
"""triad_smoke -- the WEIGHT-FREE GO/NO-GO proof for the C2 (closure/topology) and C3
(truth-vs-confidence) legs of the re-centered trust-axis thesis.

This is the adversarial self-test that makes the novelty "put up a fight": it asserts a GO/NO-GO
MATRIX that must hold DETERMINISTICALLY with fixed seeds, so that a real positive result cannot be
confused with an estimator that fires on anything. No model weights, no cache -- just
``SyntheticAdapter`` activations and the metrics primitives, on CPU.

C3 -- the truth-vs-confidence assembler (`truthconf.assemble_truth_vs_confidence`):

  (C3-GO)   partial coupling (score_truth_coupling=0.5), confidence read from the orthogonal score
            direction, atypical = low typicality (atypical_te = -cos(a)): assembler GO == True --
            money significant (trust residual beats confidence, p<alpha, ci_lo>0) AND geometry
            distinct (ang_obs >> ang_2h, gap bootstrap CI_lo > 0).

  (C3-NOGO two-heads-on-one-latent)  OVERRIDE confidence to a PURE function of truth,
            c = sigmoid(2*cos(a)). Then the confidence direction lies in the truth plane and the
            trust residual carries no extra signal: assembler GO == False, geometry FAILS
            (ang_obs ~= ang_2h, gap CI includes 0). This is the key control distinguishing a real
            second axis from "two views of one latent."

  (C3-NOGO rho->1 entangled)  score_truth_coupling=1.0: confidence tracks typicality, so the
            hi-confidence slice has ~no atypical cases -> slice UNPOWERED -> GO == False.

  (C3-NOGO rho->0 independent)  score_truth_coupling=0.0: confidence independent of truth, so
            c_hat(theta) ~ const and r ~ c (a shifted copy) -> paired delta ~= 0, NOT significant
            (type-I control: the metric must not fire with no truth-residual signal) -> GO == False.

C2 -- closure + topology on known-answer plants (so a wiring/topology bug surfaces on CPU):

  (C2-GO)   steer alpha over [0, 2*pi] (endpoint included, T=33); a CLOSING output
            y(alpha)=[cos,sin]+noise -> `wrap_closure` below the 5th percentile of a matched-random
            (shuffled) band; `betti` on a planted clean circle reads a ring (b1>=1).

  (C2-NOGO) a monotone open-loop output y(alpha)=alpha -> `wrap_closure` NOT below the random band;
            `betti` on a Gaussian blob reads no ring (b1==0).

Runnable two ways: ``python experiments/triad_smoke/run_triad_smoke.py`` (prints a PASS/FAIL table +
a GATE line, exits nonzero on any FAIL) and ``pytest tests/test_triad_smoke.py`` (each check a test).
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_REPO, "src"))

from epistemic_geometry.metrics import betti, wrap_closure  # noqa: E402
from epistemic_geometry.models.synthetic import SyntheticAdapter  # noqa: E402
from epistemic_geometry.truthconf import assemble_truth_vs_confidence  # noqa: E402
from epistemic_geometry.util import rng_for  # noqa: E402

# ---- geometry of the synthetic scenarios ----
_N_TOKENS = 6000
_N_LAYERS = 6
_LAYER = 3            # a mid layer; truth AND score planted to peak here so both are decodable
_D_SINGLE = 16
_TRAIN_FRAC = 0.6
_MIN_CW = 10
_N_BOOT = 300
_N_RANDOM_NULL = 100
_ALPHA = 0.05
_SEED = 0

# ---- C2 primitives ----
_T_SWEEP = 33         # steps over [0, 2*pi] WITH the endpoint
_N_BAND = 300         # matched-random (shuffle) draws
_BETTI_N = 300


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _split(n: int, frac: float = _TRAIN_FRAC):
    """Deterministic 60/40 index split: first ``frac`` are train, the rest test."""
    k = int(round(n * frac))
    idx = np.arange(n)
    return idx[:k], idx[k:]


# --------------------------------------------------------------------------- #
# C3 scenarios
# --------------------------------------------------------------------------- #
def _run_c3(coupling: float, override_two_heads: bool, seed: int = _SEED):
    """Build one SyntheticAdapter scenario and run the C3 assembler on it.

    Truth and score are planted to peak at the SAME mid layer so both are decodable from the hooked
    activation; the confidence latent is the adapter's own orthogonal score direction unless
    ``override_two_heads`` replaces c with a pure function of the truth angle.
    """
    ad = SyntheticAdapter(n_layers=_N_LAYERS, d_single=_D_SINGLE, truth_layer=_LAYER,
                          score_layer=_LAYER, seed=seed, noise=0.4,
                          score_truth_coupling=coupling, name="triad")
    out = ad.run({"n_tokens": _N_TOKENS})
    a = np.asarray(out.truth["theta1"])
    c = np.asarray(out.scores["synth_score"])
    if override_two_heads:
        c = _sigmoid(2.0 * np.cos(a))         # two heads on ONE latent: confidence := f(truth)
    X = ad.hook_single(out, [_LAYER])[_LAYER]
    atypical = -np.cos(a)                      # high (atypical) near a = pi
    tr, te = _split(len(a))
    return assemble_truth_vs_confidence(
        X[tr], X[te], a[tr], a[te], c[tr], c[te], atypical[te],
        hi_conf_quantile=0.75, atypical_quantile=0.75,
        n_random_null=_N_RANDOM_NULL, n_boot=_N_BOOT, alpha=_ALPHA,
        seed=seed, min_cw=_MIN_CW,
    )


# --------------------------------------------------------------------------- #
# C2 primitives
# --------------------------------------------------------------------------- #
def _random_band(y: np.ndarray, n_draws: int = _N_BAND, seed: int = 0, q: float = 5.0):
    """Matched-random null band for `wrap_closure`: shuffle the sweep order ``n_draws`` times and
    return (5th-percentile, mean) of the shuffled closures.

    Shuffling destroys the alpha-ordering while preserving the marginal output distribution, so a
    genuinely closing response sits BELOW this band and a monotone / open response does not.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    rng = rng_for(seed)
    vals = np.empty(int(n_draws), dtype=float)
    for i in range(int(n_draws)):
        vals[i] = wrap_closure(y[rng.permutation(y.shape[0])])
    return float(np.percentile(vals, q)), float(vals.mean())


def _run_c2(seed: int = _SEED):
    """Build the C2 closed/open sweeps and the ring/blob point clouds; return their signatures."""
    alpha = np.linspace(0.0, 2.0 * np.pi, _T_SWEEP)  # endpoint 2*pi INCLUDED

    # (GO) closing loop: y tracks the circle and returns to baseline
    rng = rng_for(seed + 1)
    y_closed = (np.stack([np.cos(alpha), np.sin(alpha)], axis=1)
                + 0.02 * rng.standard_normal((_T_SWEEP, 2)))
    wc_closed = wrap_closure(y_closed)
    band_p5_closed, band_mean_closed = _random_band(y_closed, seed=seed + 2)

    # (NO-GO) monotone open loop: output does not wrap, endpoint gap is maximal
    y_open = alpha.copy()
    wc_open = wrap_closure(y_open)
    band_p5_open, band_mean_open = _random_band(y_open.reshape(-1, 1), seed=seed + 3)

    # betti: a planted clean circle vs a Gaussian blob (reliable circle/blob discriminator)
    rng = rng_for(seed + 10)
    th = rng.uniform(0.0, 2.0 * np.pi, _BETTI_N)
    ring = np.stack([np.cos(th), np.sin(th)], axis=1) + 0.02 * rng.standard_normal((_BETTI_N, 2))
    ring = np.concatenate([ring, 0.01 * rng.standard_normal((_BETTI_N, 3))], axis=1)  # pad dims
    blob = rng.standard_normal((_BETTI_N, 5))
    betti_ring = betti(ring, maxdim=2)
    betti_blob = betti(blob, maxdim=2)

    return {
        "wc_closed": wc_closed, "band_p5_closed": band_p5_closed,
        "band_mean_closed": band_mean_closed,
        "wc_open": wc_open, "band_p5_open": band_p5_open, "band_mean_open": band_mean_open,
        "betti_ring": betti_ring, "betti_blob": betti_blob,
    }


# --------------------------------------------------------------------------- #
# the full run
# --------------------------------------------------------------------------- #
def run() -> dict:
    c3 = {
        "go_partial": _run_c3(coupling=0.5, override_two_heads=False),
        "nogo_two_heads": _run_c3(coupling=0.5, override_two_heads=True),
        "nogo_rho1": _run_c3(coupling=1.0, override_two_heads=False),
        "nogo_rho0": _run_c3(coupling=0.0, override_two_heads=False),
    }
    c2 = _run_c2()
    return {"c3": c3, "c2": c2}


# --------------------------------------------------------------------------- #
# the assertions (shared by __main__ and pytest)
# --------------------------------------------------------------------------- #
def checks(res: dict) -> list:
    """Return a list of (name, ok, detail). Each is also a pytest assertion target."""
    out = []
    c3 = res["c3"]
    c2 = res["c2"]

    def _f(x):
        return "nan" if not np.isfinite(x) else f"{x:+.3f}"

    def c3_detail(r):
        return (f"ang_obs={r.ang_obs:.3f} ang_2h={r.ang_2h:.3f} "
                f"gapCI=[{r.angle_gap_ci[0]:+.3f},{r.angle_gap_ci[1]:+.3f}] geom={r.go_geometry} | "
                f"delta={_f(r.res_paired['delta'])} p1={_f(r.res_paired['p_one_sided'])} "
                f"ci_lo={_f(r.res_paired['ci_lo'])} n_cw={r.n_cw}/{r.slice_n} "
                f"money={r.go_money} | GO={r.go}")

    # (C3-GO) partial coupling -> GO True, geometry distinct AND money significant
    r = c3["go_partial"]
    ok = bool(r.go and r.go_geometry and r.go_money)
    out.append(("c3_go_partial_coupling_is_GO", ok, c3_detail(r)))

    # (C3-NOGO two-heads-on-one-latent) -> GO False, and GEOMETRY fails (ang_obs ~= ang_2h).
    r = c3["nogo_two_heads"]
    geom_fails = (not r.go_geometry)
    # "ang_obs ~= ang_2h": the gap is tiny next to the GO gap (which is ~0.8 rad)
    near = abs(r.ang_obs - r.ang_2h) < 0.15
    ok = bool((not r.go) and geom_fails and near and (not r.go_money))
    out.append(("c3_nogo_two_heads_one_latent", ok, c3_detail(r)
                + f" | |ang_obs-ang_2h|={abs(r.ang_obs - r.ang_2h):.3f}(<0.15)"))

    # (C3-NOGO rho->1 entangled) -> GO False, slice UNPOWERED (few/no atypical in hi-conf slice)
    r = c3["nogo_rho1"]
    unpowered = (r.n_cw < _MIN_CW)
    ok = bool((not r.go) and (not r.go_money) and unpowered)
    out.append(("c3_nogo_rho1_entangled_unpowered", ok, c3_detail(r)
                + f" | unpowered(n_cw<{_MIN_CW})={unpowered}"))

    # (C3-NOGO rho->0 independent) -> GO False, money NOT significant, delta ~= 0 (type-I control)
    r = c3["nogo_rho0"]
    delta = r.res_paired["delta"]
    p1 = r.res_paired["p_one_sided"]
    # delta small and not a significant WIN for the trust residual
    not_sig = (not r.go_money) and ((not np.isfinite(p1)) or (p1 >= _ALPHA) or (delta <= 0.0))
    ok = bool((not r.go) and not_sig)
    out.append(("c3_nogo_rho0_independent_not_significant", ok, c3_detail(r)
                + f" | delta={delta:+.3f}"))

    # (C2-GO) closing loop below the matched-random band
    below = c2["wc_closed"] < c2["band_p5_closed"]
    out.append(("c2_go_closed_loop_below_random_band", bool(below),
                f"wrap_closure={c2['wc_closed']:.4f} < band_p5={c2['band_p5_closed']:.4f} "
                f"(band_mean={c2['band_mean_closed']:.4f}) -> below={below}"))

    # (C2-NOGO) open loop NOT below the band
    not_below = not (c2["wc_open"] < c2["band_p5_open"])
    out.append(("c2_nogo_open_loop_not_closed", bool(not_below),
                f"wrap_closure={c2['wc_open']:.4f} vs band_p5={c2['band_p5_open']:.4f} "
                f"(band_mean={c2['band_mean_open']:.4f}) -> not_below={not_below}"))

    # (C2) betti: ring reads a loop (b1>=1), blob does not (b1==0)
    br, bb = c2["betti_ring"], c2["betti_blob"]
    ring_ok = len(br) > 1 and br[1] >= 1
    blob_ok = len(bb) > 1 and bb[1] == 0
    out.append(("c2_betti_ring_vs_blob", bool(ring_ok and blob_ok),
                f"betti(ring)={br} (b1>=1:{ring_ok}), betti(blob)={bb} (b1==0:{blob_ok})"))

    return out


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def main() -> bool:
    res = run()
    results = checks(res)
    print("=" * 96)
    print("TRIAD-SMOKE -- weight-free GO/NO-GO matrix for the trust-axis thesis (C2 closure + C3 assembler)")
    print("=" * 96)
    all_ok = True
    for name, ok, detail in results:
        all_ok = all_ok and ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<42} {detail}")
    print("-" * 96)
    print("C3 assembler summary (ang_obs/ang_2h, paired DeLong, confidently-wrong slice):")
    hdr = (f"  {'scenario':<16}{'ang_obs':>9}{'ang_2h':>9}{'gap':>8}{'go_geom':>9}"
           f"{'auroc_r':>9}{'auroc_c':>9}{'delta':>9}{'p_1sided':>11}{'n_cw/slice':>12}{'go_money':>10}{'GO':>6}")
    print(hdr)
    for key, label in [("go_partial", "GO rho=0.5"), ("nogo_two_heads", "NOGO 2-heads"),
                       ("nogo_rho1", "NOGO rho=1.0"), ("nogo_rho0", "NOGO rho=0.0")]:
        r = res["c3"][key]
        p1 = r.res_paired["p_one_sided"]
        p1s = "nan" if not np.isfinite(p1) else f"{p1:.3g}"
        print(f"  {label:<16}{r.ang_obs:>9.3f}{r.ang_2h:>9.3f}{r.angle_gap:>8.3f}{str(r.go_geometry):>9}"
              f"{r.auroc_r:>9.3f}{r.auroc_c:>9.3f}{r.res_paired['delta']:>9.3f}{p1s:>11}"
              f"{f'{r.n_cw}/{r.slice_n}':>12}{str(r.go_money):>10}{str(r.go):>6}")
    print("-" * 96)
    c2 = res["c2"]
    print("C2 closure/topology:")
    print(f"  closed loop: wrap_closure={c2['wc_closed']:.4f}  band_p5={c2['band_p5_closed']:.4f}  "
          f"(below band -> GO)")
    print(f"  open   loop: wrap_closure={c2['wc_open']:.4f}  band_p5={c2['band_p5_open']:.4f}  "
          f"(NOT below band -> NO-GO)")
    print(f"  betti(ring)={c2['betti_ring']}  betti(blob)={c2['betti_blob']}")
    print("-" * 96)
    print("GATE triad-smoke:", "GO -> the C2/C3 GO/NO-GO matrix holds (the second axis survives the nulls)."
          if all_ok else "NO-GO -> the GO/NO-GO matrix BROKE (a null fired or the GO case failed; see FAIL above).")
    return all_ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
