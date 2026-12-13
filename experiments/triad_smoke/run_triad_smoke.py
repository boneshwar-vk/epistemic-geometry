#!/usr/bin/env python3
"""triad_smoke -- the WEIGHT-FREE GO/NO-GO proof for the C2 (closure/topology) and C3
(truth-vs-confidence) legs of the re-centered trust-axis thesis.

This is the adversarial self-test that makes the novelty "put up a fight": it asserts a GO/NO-GO
MATRIX that must hold DETERMINISTICALLY with fixed seeds, so a real positive cannot be confused with
an estimator that fires on anything. No weights, no cache -- ``SyntheticAdapter`` activations and the
metrics primitives on CPU. The matrix was hardened after two independent methods reviews flagged a
tilted/circular money baseline and a path-blind closure test; the scenarios below now exercise the
fixes (exogeneity guard, fair baseline, held-out geometry, path-aware closure).

C3 -- the truth-vs-confidence assembler (`truthconf.assemble_truth_vs_confidence`). Confidence is
built with a LEGITIMATE part tied to the truth angle (``cos a``, in the truth plane) and an
UNWARRANTED part ``u`` (the adapter's orthogonal score latent, out of the truth plane). The
confidently-wrong label is EXOGENOUS -- a function of ``u`` (or, for the guard test, of the truth
angle, which must be REFUSED):

  (C3-GO)  confidence = sigmoid(1.5 cos a + 1.3 u); label = high u. The trust residual isolates the
           out-of-plane ``u`` and flags the exogenous confident errors better than the fairly-oriented
           confidence, AND confidence has held-out out-of-plane structure -> GO == True.
  (C3-NOGO two-heads-on-one-latent)  confidence = sigmoid(2 cos a) (NO ``u``): no out-of-plane
           structure, trust residual ~ 0 -> geometry fails AND money fails -> GO == False. The control
           that separates a genuine second axis from "two views of one latent."
  (C3-NOGO label NOT exogenous)  confidence has ``u``, but the label is derived from the TRUTH angle
           (atypical = cos a low). The exogeneity guard must REFUSE it (the trust residual, living in
           the truth basis, would predict a truth-derived label tautologically) -> GO == False.
  (C3-NOGO type-I, label unrelated)  confidence has ``u``, but the (exogenous) label is a random
           permutation -- unrelated to the residual -> money NOT significant -> GO == False.
  (C3-NOGO well-calibrated, no confident errors)  confidence = sigmoid(1.5 cos a - 1.3 u): the model
           is NOT confident when unwarranted, so the hi-confidence slice has ~no confident errors ->
           slice UNPOWERED -> GO == False.

C2 -- closure + topology on known-answer plants (so a wiring/topology bug surfaces on CPU):

  (C2-GO)   steer alpha over [0, 2*pi] (endpoint included); a CLOSING output tracks the circle ->
            `wrap_closure` below a matched-random (shuffle) band, AND the swept trajectory itself
            reads as a loop (`betti` ring + winding ~ 1).
  (C2-NOGO open)  a monotone open output -> `wrap_closure` NOT below the band.
  (C2-NOGO out-and-back)  an out-and-back path 0->far->0: its endpoints coincide so the ENDPOINT-only
            `wrap_closure` is fooled (small), but the PATH is not a loop -- `betti` on the actual
            trajectory reads no ring and winding ~ 0. This is why C2 must test path closure, not just
            the endpoint gap (methods-review finding).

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
_MIN_AUROC = 0.60     # absolute pre-registered lower bar for AUROC(trust residual)
_N_BOOT = 300
_ALPHA = 0.05
_SEED = 0
_K1_TRUTH = 1.5       # legitimate confidence gain (truth / in-plane)
_K2_UNWARRANTED = 1.3  # unwarranted confidence gain (out-of-plane score latent u)

# ---- C2 primitives ----
_T_SWEEP = 49         # steps over [0, 2*pi] WITH the endpoint
_N_BAND = 300         # matched-random (shuffle) draws


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _std(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-9)


def _split(n: int, frac: float = _TRAIN_FRAC):
    """Deterministic 60/40 index split: first ``frac`` are train, the rest test."""
    k = int(round(n * frac))
    idx = np.arange(n)
    return idx[:k], idx[k:]


# --------------------------------------------------------------------------- #
# C3 scenarios -- confidence = legitimate(truth) + unwarranted(out-of-plane u); EXOGENOUS label
# --------------------------------------------------------------------------- #
def _c3_scenario(kind: str, seed: int = _SEED):
    """Build one C3 scenario and run the assembler. ``u`` is the adapter's orthogonal score latent
    (out of the truth plane); the confidently-wrong label is EXOGENOUS (a function of ``u``, except
    the 'label_not_exogenous' control which derives it from the truth angle on purpose)."""
    ad = SyntheticAdapter(n_layers=_N_LAYERS, d_single=_D_SINGLE, truth_layer=_LAYER,
                          score_layer=_LAYER, seed=seed, noise=0.4, name=f"triad_{kind}")
    out = ad.run({"n_tokens": _N_TOKENS})
    a = np.asarray(out.truth["theta1"], dtype=float)
    u = _std(np.asarray(out.truth["score_latent"], dtype=float))  # unwarranted, ⟂ truth plane
    X = ad.hook_single(out, [_LAYER])[_LAYER]
    rng = rng_for(seed + 7)

    c_full = _sigmoid(_K1_TRUTH * np.cos(a) + _K2_UNWARRANTED * u)      # legit + unwarranted
    y_over = (u >= np.quantile(u, 0.75)).astype(float)                 # exogenous confident errors

    if kind == "go":
        c, y = c_full, y_over
    elif kind == "two_heads":
        c, y = _sigmoid(2.0 * np.cos(a)), y_over                        # NO out-of-plane u
    elif kind == "label_not_exogenous":
        c = c_full
        y = (np.cos(a) <= np.quantile(np.cos(a), 0.25)).astype(float)   # label derived from TRUTH
    elif kind == "type1_unrelated":
        c, y = c_full, rng.permutation(y_over)                          # exogenous but unrelated
    elif kind == "wellcalibrated":
        c, y = _sigmoid(_K1_TRUTH * np.cos(a) - _K2_UNWARRANTED * u), y_over  # confident <=> correct
    else:
        raise ValueError(f"unknown C3 scenario {kind!r}")

    tr, te = _split(len(a))
    return assemble_truth_vs_confidence(
        X[tr], X[te], a[tr], a[te], c[tr], c[te], y[te],
        hi_conf_quantile=0.75, atypical_quantile=0.75,
        n_boot=_N_BOOT, alpha=_ALPHA, seed=seed, min_cw=_MIN_CW, min_auroc=_MIN_AUROC,
    )


# --------------------------------------------------------------------------- #
# C2 primitives
# --------------------------------------------------------------------------- #
def _winding(y: np.ndarray) -> float:
    """Signed winding number of a 2-D trajectory about its centroid (turns). ~+-1 for one loop
    around the centre, ~0 for an out-and-back or open path."""
    y = np.asarray(y, dtype=float)
    v = y - y.mean(axis=0, keepdims=True)
    ang = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    return float((ang[-1] - ang[0]) / (2.0 * np.pi))


def _random_band(y: np.ndarray, n_draws: int = _N_BAND, seed: int = 0, q: float = 5.0):
    """Matched-random null band for `wrap_closure`: shuffle the sweep order ``n_draws`` times and
    return (qth-percentile, mean) of the shuffled closures. Shuffling destroys the alpha-ordering
    while preserving the marginal output distribution."""
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    rng = rng_for(seed)
    vals = np.empty(int(n_draws), dtype=float)
    for i in range(int(n_draws)):
        vals[i] = wrap_closure(y[rng.permutation(y.shape[0])])
    return float(np.percentile(vals, q)), float(vals.mean())


def _pad(xy: np.ndarray, rng, k: int = 3, eps: float = 0.01) -> np.ndarray:
    """Embed a 2-D trajectory in higher dim with tiny noise (so betti's PCA sees the real plane)."""
    return np.concatenate([xy, eps * rng.standard_normal((xy.shape[0], k))], axis=1)


def _run_c2(seed: int = _SEED):
    """Build the C2 sweeps (closing / open / out-and-back) and ring/blob clouds; return signatures."""
    alpha = np.linspace(0.0, 2.0 * np.pi, _T_SWEEP)  # endpoint 2*pi INCLUDED
    rng = rng_for(seed + 1)

    # (GO) closing loop: y tracks the circle and returns to baseline
    y_closed = (np.stack([np.cos(alpha), np.sin(alpha)], axis=1)
                + 0.02 * rng.standard_normal((_T_SWEEP, 2)))
    wc_closed = wrap_closure(y_closed)
    band_p5_closed, band_mean_closed = _random_band(y_closed, seed=seed + 2)
    wind_closed = _winding(y_closed)
    betti_closed = betti(_pad(y_closed, rng_for(seed + 20)), maxdim=2)

    # (NO-GO) monotone open loop: output does not wrap, endpoint gap is maximal
    y_open = alpha.copy()
    wc_open = wrap_closure(y_open)
    band_p5_open, _ = _random_band(y_open.reshape(-1, 1), seed=seed + 3)

    # (NO-GO) OUT-AND-BACK: endpoints coincide (endpoint-only closure is FOOLED), but not a loop.
    t = np.concatenate([np.linspace(0.0, 1.0, _T_SWEEP // 2),
                        np.linspace(1.0, 0.0, _T_SWEEP - _T_SWEEP // 2)])
    y_outback = np.stack([t, 0.3 * t * (1.0 - t)], axis=1)  # out along x and back, slight bow
    y_outback = y_outback + 0.01 * rng_for(seed + 4).standard_normal(y_outback.shape)
    wc_outback = wrap_closure(y_outback)                    # SMALL -> endpoint test fooled
    wind_outback = _winding(y_outback)                      # ~0 -> path test catches it
    betti_outback = betti(_pad(y_outback, rng_for(seed + 21)), maxdim=2)

    # betti: a planted clean circle vs a Gaussian blob (reliable circle/blob discriminator)
    rngb = rng_for(seed + 10)
    th = rngb.uniform(0.0, 2.0 * np.pi, 300)
    ring = np.stack([np.cos(th), np.sin(th)], axis=1) + 0.02 * rngb.standard_normal((300, 2))
    ring = _pad(ring, rngb)
    blob = rngb.standard_normal((300, 5))
    betti_ring = betti(ring, maxdim=2)
    betti_blob = betti(blob, maxdim=2)

    return {
        "wc_closed": wc_closed, "band_p5_closed": band_p5_closed,
        "band_mean_closed": band_mean_closed, "wind_closed": wind_closed, "betti_closed": betti_closed,
        "wc_open": wc_open, "band_p5_open": band_p5_open,
        "wc_outback": wc_outback, "wind_outback": wind_outback, "betti_outback": betti_outback,
        "betti_ring": betti_ring, "betti_blob": betti_blob,
    }


# --------------------------------------------------------------------------- #
# the full run
# --------------------------------------------------------------------------- #
def run() -> dict:
    c3 = {
        "go": _c3_scenario("go"),
        "two_heads": _c3_scenario("two_heads"),
        "label_not_exogenous": _c3_scenario("label_not_exogenous"),
        "type1_unrelated": _c3_scenario("type1_unrelated"),
        "wellcalibrated": _c3_scenario("wellcalibrated"),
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
        return (f"rho_perp={r.rho_perp:+.3f} CI=[{_f(r.rho_perp_ci[0])},{_f(r.rho_perp_ci[1])}] "
                f"geom={r.go_geometry} | exo={r.exogenous_ok}(r2={r.label_angle_r2:.2f}) "
                f"auroc_r={r.auroc_r:.3f}[lo{_f(r.auroc_r_lo)}] vs fair_c={r.auroc_c_fair:.3f} "
                f"pairedCI_lo={_f(r.res_paired['ci_lo'])} n_cw={r.n_cw}/{r.slice_n} "
                f"money={r.go_money} | GO={r.go}")

    # (C3-GO) -> GO True: held-out out-of-plane structure AND trust residual beats fair confidence
    r = c3["go"]
    ok = bool(r.go and r.go_geometry and r.go_money and r.exogenous_ok)
    out.append(("c3_go_real_second_axis_is_GO", ok, c3_detail(r)))

    # (C3-NOGO two-heads-on-one-latent) -> GO False; geometry fails (no out-of-plane structure)
    r = c3["two_heads"]
    ok = bool((not r.go) and (not r.go_geometry) and (not r.go_money))
    out.append(("c3_nogo_two_heads_one_latent", ok, c3_detail(r)))

    # (C3-NOGO label NOT exogenous) -> GO False; the exogeneity guard REFUSES the truth-derived label
    r = c3["label_not_exogenous"]
    ok = bool((not r.go) and (not r.exogenous_ok) and (not r.go_money))
    out.append(("c3_nogo_label_not_exogenous_refused", ok, c3_detail(r)))

    # (C3-NOGO type-I, exogenous but unrelated label) -> GO False; money not significant
    r = c3["type1_unrelated"]
    ok = bool((not r.go) and r.exogenous_ok and (not r.go_money))
    out.append(("c3_nogo_type1_label_unrelated_not_significant", ok, c3_detail(r)))

    # (C3-NOGO well-calibrated, no confident errors) -> GO False; slice unpowered
    r = c3["wellcalibrated"]
    unpowered = (r.n_cw < _MIN_CW)
    ok = bool((not r.go) and (not r.go_money) and unpowered)
    out.append(("c3_nogo_wellcalibrated_no_confident_errors", ok, c3_detail(r)
                + f" | unpowered(n_cw<{_MIN_CW})={unpowered}"))

    # (C2-GO) closing loop below the matched-random band AND the swept trajectory reads as a loop
    below = c2["wc_closed"] < c2["band_p5_closed"]
    loop = (len(c2["betti_closed"]) > 1 and c2["betti_closed"][1] >= 1
            and abs(c2["wind_closed"]) >= 0.8)
    out.append(("c2_go_closed_loop_below_band_and_winds", bool(below and loop),
                f"wrap_closure={c2['wc_closed']:.4f} < band_p5={c2['band_p5_closed']:.4f}; "
                f"betti={c2['betti_closed']} winding={c2['wind_closed']:+.3f} -> below={below} loop={loop}"))

    # (C2-NOGO) open loop NOT below the band
    not_below = not (c2["wc_open"] < c2["band_p5_open"])
    out.append(("c2_nogo_open_loop_not_closed", bool(not_below),
                f"wrap_closure={c2['wc_open']:.4f} vs band_p5={c2['band_p5_open']:.4f} -> not_below={not_below}"))

    # (C2) PATH closure catches the out-and-back that endpoint-only closure is FOOLED by
    endpoint_fooled = c2["wc_outback"] < c2["band_p5_closed"]   # small endpoint gap looks "closed"
    path_catches = ((len(c2["betti_outback"]) <= 1 or c2["betti_outback"][1] == 0)
                    and abs(c2["wind_outback"]) < 0.3)
    out.append(("c2_path_closure_catches_out_and_back", bool(endpoint_fooled and path_catches),
                f"wrap_closure(out-back)={c2['wc_outback']:.4f} (endpoint_fooled={endpoint_fooled}) "
                f"but betti={c2['betti_outback']} winding={c2['wind_outback']:+.3f} -> path_catches={path_catches}"))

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
    print("=" * 104)
    print("TRIAD-SMOKE -- weight-free GO/NO-GO matrix for the trust-axis thesis (C2 closure + C3 assembler)")
    print("=" * 104)
    all_ok = True
    for name, ok, detail in results:
        all_ok = all_ok and ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<44} {detail}")
    print("-" * 104)
    print("C3 assembler summary (held-out geometry rho_perp, exogeneity guard, confidently-wrong ROC):")
    hdr = (f"  {'scenario':<22}{'rho_perp':>9}{'geom':>6}{'exo(r2)':>10}{'auroc_r':>9}"
           f"{'fair_c':>8}{'pairCIlo':>10}{'n_cw/slice':>12}{'money':>7}{'GO':>6}")
    print(hdr)
    for key, label in [("go", "GO real-2nd-axis"), ("two_heads", "NOGO two-heads"),
                       ("label_not_exogenous", "NOGO non-exogenous"),
                       ("type1_unrelated", "NOGO type-I"),
                       ("wellcalibrated", "NOGO calibrated")]:
        r = res["c3"][key]
        ci = r.res_paired["ci_lo"]
        cis = "nan" if not np.isfinite(ci) else f"{ci:+.3f}"
        print(f"  {label:<22}{r.rho_perp:>9.3f}{str(r.go_geometry):>6}"
              f"{f'{r.exogenous_ok}({r.label_angle_r2:.2f})':>10}{r.auroc_r:>9.3f}"
              f"{r.auroc_c_fair:>8.3f}{cis:>10}{f'{r.n_cw}/{r.slice_n}':>12}"
              f"{str(r.go_money):>7}{str(r.go):>6}")
    print("-" * 104)
    c2 = res["c2"]
    print("C2 closure/topology (endpoint `wrap_closure` + PATH closure on the swept trajectory):")
    print(f"  closed  : wrap_closure={c2['wc_closed']:.4f} < band_p5={c2['band_p5_closed']:.4f}  "
          f"betti={c2['betti_closed']} winding={c2['wind_closed']:+.3f}  -> GO")
    print(f"  open    : wrap_closure={c2['wc_open']:.4f} vs band_p5={c2['band_p5_open']:.4f}  -> NO-GO")
    print(f"  outback : wrap_closure={c2['wc_outback']:.4f} (endpoint fooled) BUT "
          f"betti={c2['betti_outback']} winding={c2['wind_outback']:+.3f}  -> NO-GO (path)")
    print(f"  betti(ring)={c2['betti_ring']}  betti(blob)={c2['betti_blob']}")
    print("-" * 104)
    print("GATE triad-smoke:", "GO -> the C2/C3 GO/NO-GO matrix holds (the second axis survives the nulls)."
          if all_ok else "NO-GO -> the GO/NO-GO matrix BROKE (a null fired or the GO case failed; see FAIL above).")
    return all_ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
