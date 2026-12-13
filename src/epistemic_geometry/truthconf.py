"""truthconf -- the C3 assembler: physical truth vs. model confidence as DISTINCT axes.

The paper's headline claim is that a model stores a *physical truth* coordinate in a direction
distinct from its own *confidence*, and that a **trust residual** read off the recovered truth
coordinate flags the model's confidently-wrong outputs better than confidence alone. This module
assembles that claim from pre-split activations into a single, leakage-safe GO/NO-GO verdict with
two load-bearing legs:

  * GEOMETRY -- "confidence is not merely a readout of the truth coordinate." We measure the
    principal angle between the recovered 2-D truth plane ``U_truth`` and the 1-D confidence
    direction ``w_conf``.

      CAVEAT (why raw orthogonality is NOT evidence): two *random* high-dimensional subspaces are
      near-orthogonal with overwhelming probability, so a large observed principal angle, taken
      alone, proves nothing -- it is what the random null `principal_angles_random_null` already
      predicts. The load-bearing control is therefore NOT raw orthogonality but the
      **two-heads-on-one-latent null**: we synthesize the part of confidence that is a pure
      function of the truth coordinate, ``c_theta = c_hat(theta)``, fit a confidence direction to
      THAT (``w_conf_2h``), and note that because ``c_theta`` is a deterministic function of
      ``theta`` its direction sits inside ``U_truth`` -- up to the mild nonlinearity of the wrapped
      recovered angle -- so its principal angle ``ang_2h`` is SMALL (idealized limit 0; in practice
      a modest angle well below ``ang_obs`` when a genuine second axis exists).
      GO_geometry asks whether the OBSERVED confidence direction is MORE separated from the truth
      plane than this one-latent null -- i.e. whether ``ang_obs - ang_2h`` is bootstrap-positive.
      That is the test that distinguishes "a genuine second axis" from "two views of one latent."

  * MONEY -- the confidently-wrong ROC. Inside the HIGH-confidence slice we ask whether the trust
    residual ``r = c - c_hat(theta)`` ranks the ATYPICAL ("confidently wrong") cases above the
    rest BETTER than confidence itself, using the paired, correlated-ROC DeLong test
    (`delong_test_paired`) on the SAME cases. GO_money requires a positive, significant difference
    on a powered slice.

Everything is gauge-fit on TRAIN and scored on TEST (leakage-safe). Pure numpy, deterministic
(`rng_for(seed)`). This is the function the weights-time ``eg-truthconf`` calls with X read from a
CacheReader (see `assemble_truth_vs_confidence_from_cache`).

FAIL CLOSED: any NaN in the paired test, or an empty / unpowered confidently-wrong slice, forces
GO_money (and therefore GO) to False -- the gate never manufactures significance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from epistemic_geometry.metrics import (circular_design, delong_test_paired, fit_linear,
                                        fit_trust_model, predict_confidence,
                                        principal_angles, principal_angles_random_null,
                                        recover_circular_angle, trust_residual, auroc)
from epistemic_geometry.util import MATH, as_math, rng_for

__all__ = [
    "TruthConfResult",
    "assemble_truth_vs_confidence",
    "assemble_truth_vs_confidence_from_cache",
]


# --------------------------------------------------------------------------- #
# result container
# --------------------------------------------------------------------------- #
@dataclass
class TruthConfResult:
    """Everything the C3 assembler computes, plus the GO/NO-GO verdict.

    Geometry leg: ``ang_obs`` (observed truth-plane vs confidence-direction principal angle, rad),
    ``ang_2h`` (two-heads-on-one-latent null angle, rad -> ~0 by construction), ``angle_gap``
    (= ang_obs - ang_2h, the train point estimate), ``angle_gap_ci`` ((lo, hi) bootstrap CI of the
    gap), ``random_null`` ({"mean", "p5", "p95"} of the matched random-subspace null, radians,
    CONTEXT ONLY -- see module docstring). ``go_geometry`` is True iff the bootstrap lower CI of the
    gap is strictly positive.

    Money leg: ``beta`` (the fitted c_hat(theta) coefficients), ``auroc_r`` / ``auroc_c`` (trust
    residual vs confidence AUROC on the hi-confidence slice), ``res_paired`` (the full
    `delong_test_paired` dict), ``n_cw`` (# confidently-wrong positives in the slice), ``slice_n``
    (slice size). ``go_money`` is True iff delta>0 AND ci_lo>0 AND p_one_sided<alpha on a powered
    slice (both classes >= ``min_cw``), and False on any NaN/empty slice (fail closed).

    Supporting: ``matched_auroc`` (confidence-matched separation, not gated). ``go`` = go_geometry
    AND go_money; ``go_reason`` a one-line human summary.
    """
    # geometry
    ang_obs: float
    ang_2h: float
    angle_gap: float
    angle_gap_ci: tuple
    random_null: dict
    go_geometry: bool
    # money
    beta: np.ndarray
    auroc_r: float
    auroc_c: float
    res_paired: dict
    n_cw: int
    slice_n: int
    go_money: bool
    # supporting
    matched_auroc: float
    # overall
    go: bool
    go_reason: str
    # diagnostics (not part of the gate)
    d: int = 0
    n_tr: int = 0
    n_te: int = 0
    extras: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        """A JSON-ish summary for reports (numpy arrays -> lists / floats)."""
        return {
            "ang_obs": float(self.ang_obs),
            "ang_2h": float(self.ang_2h),
            "angle_gap": float(self.angle_gap),
            "angle_gap_ci": [float(self.angle_gap_ci[0]), float(self.angle_gap_ci[1])],
            "random_null": {k: float(v) for k, v in self.random_null.items()},
            "go_geometry": bool(self.go_geometry),
            "beta": [float(x) for x in np.asarray(self.beta).ravel()],
            "auroc_r": float(self.auroc_r),
            "auroc_c": float(self.auroc_c),
            "res_paired": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                           for k, v in self.res_paired.items()},
            "n_cw": int(self.n_cw),
            "slice_n": int(self.slice_n),
            "go_money": bool(self.go_money),
            "matched_auroc": float(self.matched_auroc),
            "go": bool(self.go),
            "go_reason": self.go_reason,
            "d": int(self.d), "n_tr": int(self.n_tr), "n_te": int(self.n_te),
        }


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _single_angle(U_a: np.ndarray, u_b: np.ndarray) -> float:
    """Principal angle (rad) between a subspace ``U_a`` (d, k) and a 1-D direction ``u_b`` (d,).

    `principal_angles` returns min(k_a, k_b) angles ascending; here k_b == 1 so we take the one
    angle. Small -> the direction lies in the subspace; ~pi/2 -> orthogonal to it.
    """
    pa = principal_angles(U_a, np.asarray(u_b, dtype=MATH).ravel())
    return float(pa[0])


def _as_binary_atypical(atypical_te: np.ndarray, atypical_quantile: float) -> np.ndarray:
    """Coerce the test atypicality signal to a binary 'confidently-wrong' label over ALL test rows.

    Accepts either an already-binary array (values in {0, 1}) -- used verbatim -- or a continuous
    score, in which case positives are the rows at or above its ``atypical_quantile`` upper
    quantile (higher = more atypical). The threshold is computed on the FULL test set (as in MPU-0),
    then subset to the hi-confidence slice by the caller, so the slice's positive rate reflects how
    atypicality co-occurs with high confidence.
    """
    a = as_math(atypical_te).ravel()
    uniq = np.unique(a[np.isfinite(a)])
    is_binary = uniq.size <= 2 and np.all(np.isin(uniq, (0.0, 1.0)))
    if is_binary:
        return (a >= 0.5).astype(int)
    thr = float(np.quantile(a, float(atypical_quantile)))
    return (a >= thr).astype(int)


def _bootstrap_indices(n: int, cluster_ids: np.ndarray | None, rng: np.random.Generator):
    """One bootstrap resample of row positions in [0, n).

    Case bootstrap (``cluster_ids`` is None): draw n rows with replacement. Cluster bootstrap:
    draw the UNIQUE cluster ids with replacement and concatenate their member rows, so correlated
    rows move together (the honest unit of resampling when rows share a cluster).
    """
    if cluster_ids is None:
        return rng.integers(0, n, size=n)
    cluster_ids = np.asarray(cluster_ids)
    uniq = np.unique(cluster_ids)
    members = {c: np.nonzero(cluster_ids == c)[0] for c in uniq}
    picked = uniq[rng.integers(0, len(uniq), size=len(uniq))]
    return np.concatenate([members[c] for c in picked]) if len(picked) else np.arange(n)


# --------------------------------------------------------------------------- #
# the assembler
# --------------------------------------------------------------------------- #
def assemble_truth_vs_confidence(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    theta_truth_tr: np.ndarray,
    theta_truth_te: np.ndarray,
    c_tr: np.ndarray,
    c_te: np.ndarray,
    atypical_te: np.ndarray,
    *,
    hi_conf_quantile: float = 0.75,
    atypical_quantile: float = 0.75,
    n_random_null: int = 200,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
    cluster_ids_te: np.ndarray | None = None,
    min_cw: int = 10,
) -> TruthConfResult:
    """Assemble the truth-vs-confidence GO/NO-GO verdict from pre-split activations.

    Parameters
    ----------
    X_tr, X_te : (N, d) activations at ONE layer (train / test).
    theta_truth_tr, theta_truth_te : (N,) exogenous physical truth angle (radians).
    c_tr, c_te : (N,) model confidence scalar.
    atypical_te : (N,) truth-atypicality signal on TEST (higher = more atypical/"wrong"). A binary
        array is used as-is; a continuous score is thresholded at ``atypical_quantile`` (upper tail)
        to define the confidently-wrong positive label.
    hi_conf_quantile : confidence quantile defining the high-confidence slice (default 0.75).
    atypical_quantile : upper-tail quantile defining atypical positives when ``atypical_te`` is
        continuous (default 0.75).
    n_random_null : draws for the (context-only) random-subspace principal-angle null.
    n_boot : bootstrap resamples for the angle-gap CI.
    alpha : significance level for the paired DeLong test and the (1-alpha) CIs.
    seed : master seed (determinism via `rng_for`).
    cluster_ids_te : optional (N,) cluster labels on TEST for a cluster bootstrap.
    min_cw : minimum count in EACH class of the hi-confidence slice for it to be "powered"
        (default 10 for the synthetic smoke). The pre-registered real-data target is ~45-55 cases.

    Returns
    -------
    TruthConfResult with the geometry leg, the money leg, the supporting matched-separation AUROC,
    and the overall GO verdict (go = go_geometry AND go_money).

    Leakage safety: ``B_truth`` (truth plane), ``w_conf`` (confidence direction) and ``beta`` (trust
    model) are ALL fit on TRAIN and only scored on TEST. The bootstrap refits the confidence
    directions on TEST resamples to characterise the angle-gap's uncertainty while keeping the truth
    plane frozen from TRAIN.
    """
    X_tr = as_math(X_tr); X_te = as_math(X_te)
    theta_truth_tr = as_math(theta_truth_tr).ravel()
    theta_truth_te = as_math(theta_truth_te).ravel()
    c_tr = as_math(c_tr).ravel(); c_te = as_math(c_te).ravel()
    d = int(X_tr.shape[1])
    n_tr, n_te = int(X_tr.shape[0]), int(X_te.shape[0])

    # ---- 1. truth plane U_truth and recovered truth coordinate (fit on TRAIN) ------------- #
    Y_truth_tr = np.column_stack([np.cos(theta_truth_tr), np.sin(theta_truth_tr)])
    B_truth = fit_linear(X_tr, Y_truth_tr)          # (d, 2): X -> [cos theta, sin theta]
    theta_hat_tr = recover_circular_angle(X_tr @ B_truth)
    theta_hat_te = recover_circular_angle(X_te @ B_truth)

    # ---- 2. confidence direction w_conf (the activation direction predicting c; fit on TRAIN) #
    w_conf = fit_linear(X_tr, c_tr)                 # (d,)

    # ---- 3. trust model beta and trust residual r on TEST --------------------------------- #
    beta = fit_trust_model(theta_hat_tr, c_tr)      # c_hat(theta) = beta . [1, cos, sin]
    r_te = trust_residual(theta_hat_te, c_te, beta) # c - c_hat(theta) on TEST

    # ---- 4. GEOMETRY: observed angle vs the two-heads-on-one-latent null ------------------ #
    ang_obs = _single_angle(B_truth, w_conf)
    # the part of confidence that is a PURE function of theta -> its direction lies in U_truth.
    c_theta_tr = predict_confidence(theta_hat_tr, beta)
    w_conf_2h = fit_linear(X_tr, c_theta_tr)        # (d,)
    ang_2h = _single_angle(B_truth, w_conf_2h)
    angle_gap = float(ang_obs - ang_2h)

    # matched random-subspace null (CONTEXT ONLY: near-orthogonal by construction, not evidence).
    rn = principal_angles_random_null(d, 2, 1, int(seed), int(n_random_null)).ravel()
    random_null = {
        "mean": float(np.mean(rn)),
        "p5": float(np.percentile(rn, 5)),
        "p95": float(np.percentile(rn, 95)),
    }

    # bootstrap the angle gap over TEST: refit the confidence directions on each resample, keep the
    # TRAIN truth plane frozen. The gap's lower CI must clear zero for GO_geometry.
    rng = rng_for(int(seed))
    gaps = np.empty(int(n_boot), dtype=MATH)
    c_theta_te = predict_confidence(theta_hat_te, beta)
    ok = 0
    for i in range(int(n_boot)):
        idx = _bootstrap_indices(n_te, cluster_ids_te, rng)
        Xb = X_te[idx]
        w_obs_b = fit_linear(Xb, c_te[idx])
        w_2h_b = fit_linear(Xb, c_theta_te[idx])
        try:
            g = _single_angle(B_truth, w_obs_b) - _single_angle(B_truth, w_2h_b)
        except np.linalg.LinAlgError:
            g = np.nan
        gaps[i] = g
        ok += 1
    gaps = gaps[np.isfinite(gaps)]
    if gaps.size:
        ci_lo = float(np.percentile(gaps, 100.0 * (alpha / 2.0)))
        ci_hi = float(np.percentile(gaps, 100.0 * (1.0 - alpha / 2.0)))
    else:
        ci_lo = ci_hi = float("nan")
    angle_gap_ci = (ci_lo, ci_hi)
    go_geometry = bool(np.isfinite(ci_lo) and ci_lo > 0.0)

    # ---- 5. MONEY: confidently-wrong ROC on the hi-confidence slice ----------------------- #
    atypical_bin = _as_binary_atypical(atypical_te, atypical_quantile)
    if atypical_bin.shape[0] != n_te:
        raise ValueError("atypical_te must have the same length as the TEST set")
    hi_thr = float(np.quantile(c_te, float(hi_conf_quantile)))
    sl = c_te >= hi_thr
    slice_n = int(sl.sum())
    labels = atypical_bin[sl]
    n_cw = int(labels.sum())
    n_neg = int(slice_n - n_cw)

    auroc_r = float("nan")
    auroc_c = float("nan")
    res_paired = {
        "auroc_a": float("nan"), "auroc_b": float("nan"), "delta": float("nan"),
        "se": float("nan"), "z": float("nan"), "p_one_sided": float("nan"),
        "p_two_sided": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
        "m": n_cw, "n": n_neg,
    }
    powered = (slice_n > 0) and (n_cw >= int(min_cw)) and (n_neg >= int(min_cw))
    if slice_n > 0:
        auroc_r = auroc(r_te[sl], labels)
        auroc_c = auroc(c_te[sl], labels)
        res_paired = delong_test_paired(r_te[sl], c_te[sl], labels, alpha=alpha)

    delta = res_paired["delta"]
    p1 = res_paired["p_one_sided"]
    mci_lo = res_paired["ci_lo"]
    money_finite = all(np.isfinite([delta, p1, mci_lo]))
    go_money = bool(
        powered and money_finite and (delta > 0.0) and (mci_lo > 0.0) and (p1 < alpha)
    )
    # FAIL CLOSED: empty slice or any NaN in the paired test can never be GO.
    if (slice_n == 0) or (not money_finite):
        go_money = False

    # ---- 6. supporting: confidence-matched separation (NOT gated) ------------------------- #
    matched_auroc = _matched_separation(c_te, theta_hat_te, atypical_bin)

    # ---- 7. overall verdict --------------------------------------------------------------- #
    go = bool(go_geometry and go_money)
    go_reason = _reason(go, go_geometry, go_money, ang_obs, ang_2h, ci_lo,
                        delta, p1, mci_lo, n_cw, n_neg, slice_n, min_cw)

    return TruthConfResult(
        ang_obs=float(ang_obs), ang_2h=float(ang_2h), angle_gap=angle_gap,
        angle_gap_ci=angle_gap_ci, random_null=random_null, go_geometry=go_geometry,
        beta=np.asarray(beta, dtype=MATH), auroc_r=float(auroc_r), auroc_c=float(auroc_c),
        res_paired=res_paired, n_cw=n_cw, slice_n=slice_n, go_money=go_money,
        matched_auroc=float(matched_auroc), go=go, go_reason=go_reason,
        d=d, n_tr=n_tr, n_te=n_te,
        extras={"hi_thr": hi_thr, "n_neg_slice": n_neg, "powered": powered,
                "n_boot_used": int(gaps.size)},
    )


def _matched_separation(c_te: np.ndarray, theta_hat_te: np.ndarray, atypical_bin: np.ndarray,
                        n_bins: int = 4) -> float:
    """Confidence-matched separation: pooled mean AUROC of a recovered-typicality proxy predicting
    the atypical label WITHIN confidence-matched bins.

    Within each quantile bin of confidence, confidence is ~constant, so any remaining separation of
    atypical cases must come from the recovered truth coordinate, not from confidence. The proxy
    ``-cos(theta_hat)`` is high near theta = pi (atypical). Bins lacking both classes are skipped;
    returns 0.5 (chance) if no bin is scorable. Lightweight and NOT part of the GO gate.
    """
    c_te = as_math(c_te).ravel()
    proxy = -np.cos(as_math(theta_hat_te).ravel())
    labels = np.asarray(atypical_bin).astype(int).ravel()
    n = c_te.shape[0]
    if n < n_bins * 2:
        return 0.5
    edges = np.quantile(c_te, np.linspace(0.0, 1.0, n_bins + 1))
    bin_id = np.clip(np.digitize(c_te, edges[1:-1]), 0, n_bins - 1)
    aurocs = []
    for b in range(n_bins):
        m = bin_id == b
        yb = labels[m]
        if yb.sum() > 0 and (len(yb) - yb.sum()) > 0:
            aurocs.append(auroc(proxy[m], yb))
    return float(np.mean(aurocs)) if aurocs else 0.5


def _reason(go, go_geom, go_money, ang_obs, ang_2h, ci_lo, delta, p1, mci_lo,
            n_cw, n_neg, slice_n, min_cw) -> str:
    """One-line human-readable GO/NO-GO explanation."""
    if go:
        return (f"GO: geometry distinct (ang_obs={ang_obs:.3f} >> ang_2h={ang_2h:.3f}, "
                f"gap CI_lo={ci_lo:+.3f}>0) AND money significant "
                f"(delta={delta:+.3f}, p1={p1:.3g}<alpha, ci_lo={mci_lo:+.3f}>0, "
                f"n_cw={n_cw}/{slice_n}).")
    parts = ["NO-GO:"]
    if not go_geom:
        parts.append(f"geometry NOT distinct (ang_obs={ang_obs:.3f} vs ang_2h={ang_2h:.3f}, "
                     f"gap CI_lo={ci_lo:+.3f} not>0)")
    if not go_money:
        if slice_n == 0:
            parts.append("money slice EMPTY (fail-closed)")
        elif n_cw < min_cw or n_neg < min_cw:
            parts.append(f"money slice UNPOWERED (n_cw={n_cw}, n_neg={n_neg}, need>={min_cw} each)")
        elif not np.isfinite(delta) or not np.isfinite(p1):
            parts.append("money DeLong NaN (fail-closed)")
        else:
            parts.append(f"money NOT significant (delta={delta:+.3f}, p1={p1:.3g}, "
                         f"ci_lo={mci_lo:+.3f})")
    return " ".join(parts)


# --------------------------------------------------------------------------- #
# cache-backed wrapper (what the weights-time eg-truthconf calls)
# --------------------------------------------------------------------------- #
def assemble_truth_vs_confidence_from_cache(
    reader,
    layer: int,
    truth_col: str,
    confidence_col: str,
    atypical_col: str,
    *,
    split_train: str = "train",
    split_test: str = "test",
    cluster_col: str | None = "cluster_id",
    **kwargs,
) -> TruthConfResult:
    """Read ``X_tr/X_te`` at ``layer`` from a ``CacheReader`` and run `assemble_truth_vs_confidence`.

    ``truth_col`` / ``confidence_col`` / ``atypical_col`` are columns of the per-row meta DataFrame
    returned by ``reader.read_single(layer, split_tag=...)``. If ``cluster_col`` is present in the
    TEST meta it is passed through as ``cluster_ids_te`` for a cluster bootstrap. All other keyword
    arguments pass straight to `assemble_truth_vs_confidence`.
    """
    Xtr, mtr = reader.read_single(layer, split_tag=split_train)
    Xte, mte = reader.read_single(layer, split_tag=split_test)
    theta_tr = np.asarray(mtr[truth_col], dtype=MATH)
    theta_te = np.asarray(mte[truth_col], dtype=MATH)
    c_tr = np.asarray(mtr[confidence_col], dtype=MATH)
    c_te = np.asarray(mte[confidence_col], dtype=MATH)
    atypical_te = np.asarray(mte[atypical_col], dtype=MATH)
    cluster_ids_te = None
    if cluster_col is not None and cluster_col in getattr(mte, "columns", []):
        cluster_ids_te = np.asarray(mte[cluster_col])
    return assemble_truth_vs_confidence(
        Xtr, Xte, theta_tr, theta_te, c_tr, c_te, atypical_te,
        cluster_ids_te=cluster_ids_te, **kwargs,
    )
