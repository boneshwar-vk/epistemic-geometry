"""truthconf -- the C3 assembler: physical truth vs. model confidence as DISTINCT axes.

The paper's headline *causal* story is C2 (periodic closure); C3 is the trust-axis claim: a model
stores a *physical truth* coordinate in a direction distinct from its own *confidence*, and a
**trust residual** read off the recovered truth coordinate flags the model's confidently-wrong
outputs better than confidence alone. This module assembles that claim from pre-split activations
into one leakage-safe GO/NO-GO verdict with two load-bearing legs, hardened against the two
failure modes two independent methods reviews flagged (estimand mismatch; tilted/circular baseline):

  * GEOMETRY -- "confidence carries structure the truth coordinate does not."
    We fit the 2-D truth plane ``U_truth`` and the confidence direction ``w_conf`` on TRAIN, take the
    part of ``w_conf`` ORTHOGONAL to the truth plane, and ask -- on HELD-OUT TEST -- whether that
    out-of-plane direction still predicts confidence (partial correlation ``rho_perp`` of confidence
    with the out-of-plane projection, after removing the in-plane-explainable confidence).

      Why held-out, why partial: a confidence direction can look near-orthogonal to the truth plane
      purely by overfitting TRAIN sampling noise; such a direction does NOT reproduce on held-out
      TEST, so ``rho_perp`` evaluated on TEST (with the direction frozen from TRAIN) cannot be fooled
      by it. Point estimate AND bootstrap CI are BOTH computed on TEST, so the point always lies
      inside its interval (the earlier angle-gap gate reported a point above its own CI -- fixed).
      Raw orthogonality is NOT used as evidence: two random high-dim subspaces are near-orthogonal,
      which is why we test out-of-plane *predictivity on held-out data*, not the raw angle. The
      principal angles ``ang_obs`` / ``ang_2h`` are retained as DESCRIPTIVE context only (not gated).

  * MONEY -- the confidently-wrong ROC, de-tilted and de-circularised.
    Inside the HIGH-confidence slice we ask whether the trust residual ``r = c - c_hat(theta)`` ranks
    the confidently-wrong cases above the rest. Three guards, all from the reviews:
      1. EXOGENEITY: the confidently-wrong label must NOT be a function of the recovered truth
         coordinate (else ``r``, which lives in the truth basis, predicts it tautologically). We fit
         the label on a Fourier basis of ``theta_hat`` and REFUSE (go_money=False) if that R^2 is high.
         On real data ``atypical`` must be an exogenous wrongness signal (predicted != deposited
         phi/psi, or held-out Delta-G error), never derived from the recovered angle.
      2. FAIR BASELINE: inside ``c``'s own upper quantile the raw confidence is range-restricted and
         often anti-oriented (AUROC below chance), so "r beats c" is near-automatic and meaningless.
         We compare ``r`` against the FAIRLY-ORIENTED confidence (oriented to be as predictive as
         possible -- conservative for our claim) via the paired correlated-ROC DeLong test.
      3. ABSOLUTE THRESHOLD: we also require an absolute, pre-registered lower bound on AUROC(r)
         (DeLong CI), so the verdict is not only "better than a baseline" but "actually good".
    ``c_hat`` is fit with a K-harmonic Fourier basis (not a single harmonic): a one-latent confidence
    read NONLINEARLY off the dihedral would otherwise leave higher harmonics that masquerade as a
    second axis. The K-harmonic trust model makes the two-heads-on-one-latent control misspecification
    -robust.

Everything is gauge-fit on TRAIN and scored on TEST. Pure numpy, deterministic (`rng_for(seed)`).
This is the function the weights-time ``eg-truthconf`` calls with X from a CacheReader (see
`assemble_truth_vs_confidence_from_cache`).

FAIL CLOSED: a non-exogenous label, an empty / unpowered slice, or any NaN in the paired test forces
GO_money (and therefore GO) to False -- the gate never manufactures significance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from epistemic_geometry.metrics import (auroc, delong_ci, delong_test_paired, fit_linear,
                                        principal_angles, recover_circular_angle)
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

    Geometry leg (held-out out-of-plane predictivity): ``rho_perp`` (partial correlation of
    confidence with the out-of-plane confidence direction, on HELD-OUT TEST), ``rho_perp_ci``
    ((lo, hi) TEST-bootstrap CI -- the point lies inside it by construction), ``go_geometry`` (True
    iff rho_perp_ci lo > 0). ``ang_obs`` / ``ang_2h`` are DESCRIPTIVE principal angles (rad), not
    gated.

    Money leg: ``beta`` (K-harmonic c_hat(theta) coefficients), ``auroc_r`` (trust-residual AUROC on
    the hi-confidence slice), ``auroc_r_lo`` (its DeLong CI lower bound), ``auroc_c_fair`` (the
    FAIRLY-ORIENTED confidence baseline AUROC, >= 0.5 by construction), ``res_paired`` (the full
    `delong_test_paired` dict, r vs fairly-oriented c), ``n_cw`` / ``slice_n``, ``exogenous_ok`` /
    ``label_angle_r2`` (the exogeneity guard), ``orient`` (+/-1 baseline orientation). ``go_money``
    is True iff exogenous AND powered AND auroc_r_lo > min_auroc AND the paired CI excludes 0.

    Supporting: ``matched_auroc`` (confidence-matched separation, synthetic diagnostic, NOT gated).
    ``go`` = go_geometry AND go_money; ``go_reason`` a one-line human summary.
    """
    # geometry (held-out out-of-plane predictivity)
    rho_perp: float
    rho_perp_ci: tuple
    go_geometry: bool
    ang_obs: float          # descriptive only
    ang_2h: float           # descriptive only
    # money
    beta: np.ndarray
    auroc_r: float
    auroc_r_lo: float
    auroc_c_fair: float
    res_paired: dict
    n_cw: int
    slice_n: int
    exogenous_ok: bool
    label_angle_r2: float
    orient: float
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
            "rho_perp": float(self.rho_perp),
            "rho_perp_ci": [float(self.rho_perp_ci[0]), float(self.rho_perp_ci[1])],
            "go_geometry": bool(self.go_geometry),
            "ang_obs": float(self.ang_obs),
            "ang_2h": float(self.ang_2h),
            "beta": [float(x) for x in np.asarray(self.beta).ravel()],
            "auroc_r": float(self.auroc_r),
            "auroc_r_lo": float(self.auroc_r_lo),
            "auroc_c_fair": float(self.auroc_c_fair),
            "res_paired": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                           for k, v in self.res_paired.items()},
            "n_cw": int(self.n_cw),
            "slice_n": int(self.slice_n),
            "exogenous_ok": bool(self.exogenous_ok),
            "label_angle_r2": float(self.label_angle_r2),
            "orient": float(self.orient),
            "go_money": bool(self.go_money),
            "matched_auroc": float(self.matched_auroc),
            "go": bool(self.go),
            "go_reason": self.go_reason,
            "d": int(self.d), "n_tr": int(self.n_tr), "n_te": int(self.n_te),
        }


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _harmonic_design(theta: np.ndarray, n_harmonics: int) -> np.ndarray:
    """Fourier design matrix [1, cos t, sin t, cos 2t, sin 2t, ..., cos Kt, sin Kt].

    A single harmonic (K=1) is the classic c_hat = beta.[1,cos,sin]; K>1 lets the trust model
    absorb a confidence that is a NONLINEAR (but still single-latent) function of the dihedral, so
    the two-heads-on-one-latent control is not fooled by harmonic misspecification.
    """
    theta = as_math(theta).ravel()
    cols = [np.ones_like(theta)]
    for k in range(1, int(n_harmonics) + 1):
        cols.append(np.cos(k * theta))
        cols.append(np.sin(k * theta))
    return np.stack(cols, axis=1)


def _fit_trust_kh(theta_hat_tr: np.ndarray, c_tr: np.ndarray, n_harmonics: int) -> np.ndarray:
    """Fit c_hat(theta) on a K-harmonic Fourier basis (TRAIN). Returns beta."""
    return fit_linear(_harmonic_design(theta_hat_tr, n_harmonics), as_math(c_tr).ravel())


def _predict_trust_kh(theta_hat: np.ndarray, beta: np.ndarray, n_harmonics: int) -> np.ndarray:
    """Predicted confidence c_hat(theta) from the K-harmonic trust model."""
    return _harmonic_design(theta_hat, n_harmonics) @ np.asarray(beta, dtype=MATH)


def _r2_angle_fit(theta_hat: np.ndarray, y: np.ndarray, n_harmonics: int) -> float:
    """R^2 of predicting ``y`` from a K-harmonic Fourier basis of ``theta_hat``.

    The exogeneity guard: if a confidently-wrong label is (nearly) a deterministic function of the
    recovered truth coordinate, this R^2 approaches 1 -- and the trust residual, which lives in the
    truth basis, would predict it tautologically. A genuinely exogenous wrongness signal has R^2
    near 0.
    """
    y = as_math(y).ravel()
    D = _harmonic_design(theta_hat, n_harmonics)
    beta = fit_linear(D, y)
    resid = y - D @ beta
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(max(0.0, 1.0 - ss_res / ss_tot))


def _single_angle(U_a: np.ndarray, u_b: np.ndarray) -> float:
    """Principal angle (rad) between a subspace ``U_a`` (d, k) and a 1-D direction ``u_b`` (d,).

    Descriptive only (the gate uses held-out out-of-plane predictivity, not this angle).
    """
    pa = principal_angles(U_a, np.asarray(u_b, dtype=MATH).ravel())
    return float(pa[0])


def _partial_corr_out_of_plane(c: np.ndarray, s: np.ndarray, in_plane: np.ndarray) -> float:
    """Signed partial correlation of confidence ``c`` with an out-of-plane projection ``s``, after
    removing the part of each linearly explainable by the in-plane coordinates ``in_plane`` (n, k).

    ~0 when confidence carries no out-of-plane structure (the two-heads-on-one-latent limit);
    positive when the confidence direction's out-of-plane component genuinely predicts confidence.
    """
    c = as_math(c).ravel()
    s = as_math(s).ravel()
    D = np.column_stack([np.ones(c.shape[0], dtype=MATH), as_math(in_plane)])
    c_res = c - D @ fit_linear(D, c)
    s_res = s - D @ fit_linear(D, s)
    denom = float(np.linalg.norm(c_res) * np.linalg.norm(s_res))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(c_res, s_res) / denom)


def _as_binary_atypical(atypical_te: np.ndarray, atypical_quantile: float) -> np.ndarray:
    """Coerce the test atypicality signal to a binary 'confidently-wrong' label over ALL test rows.

    Accepts an already-binary array (used verbatim) or a continuous score (positives = rows at or
    above its ``atypical_quantile`` upper quantile). The threshold is on the FULL test set, then the
    caller subsets to the hi-confidence slice. This label must be EXOGENOUS to the recovered truth
    coordinate (enforced downstream by the exogeneity guard).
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

    Case bootstrap (``cluster_ids`` is None): draw n rows with replacement. Cluster bootstrap: draw
    the UNIQUE cluster ids with replacement and concatenate their member rows, so correlated rows
    move together (the honest unit of resampling when rows share a cluster).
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
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
    cluster_ids_te: np.ndarray | None = None,
    min_cw: int = 10,
    min_auroc: float = 0.60,
    max_label_angle_r2: float = 0.5,
    n_harmonics: int = 3,
) -> TruthConfResult:
    """Assemble the truth-vs-confidence GO/NO-GO verdict from pre-split activations.

    Parameters
    ----------
    X_tr, X_te : (N, d) activations at ONE layer (train / test).
    theta_truth_tr, theta_truth_te : (N,) exogenous physical truth angle (radians).
    c_tr, c_te : (N,) model confidence scalar.
    atypical_te : (N,) EXOGENOUS truth-wrongness signal on TEST (higher = more wrong). MUST be
        independent of the recovered truth coordinate (enforced by the exogeneity guard); on real
        data use predicted!=deposited phi/psi or held-out Delta-G error, never a function of the
        recovered angle. Binary -> used as-is; continuous -> thresholded at ``atypical_quantile``.
    hi_conf_quantile, atypical_quantile : slice / label quantiles (PRE-REGISTERED; default 0.75).
    n_boot : bootstrap resamples (geometry rho_perp CI).
    alpha : the paired-DeLong / CI level. NOTE the money gate uses the (1-alpha) two-sided CI
        excluding 0, i.e. an effective one-sided level of alpha/2 (0.025 by default) -- a single,
        honestly-stated condition, not the three redundant conditions of the earlier version.
    seed : master seed (determinism via `rng_for`).
    cluster_ids_te : optional (N,) cluster labels on TEST for a cluster bootstrap.
    min_cw : minimum count in EACH class of the hi-confidence slice to be "powered" (default 10 for
        the synthetic smoke; the pre-registered real-data target is ~45-55 cases).
    min_auroc : absolute pre-registered lower bar the trust-residual AUROC's DeLong CI must clear.
    max_label_angle_r2 : exogeneity guard -- refuse if the label is explained by a K-harmonic fit of
        the recovered angle above this R^2 (default 0.5).
    n_harmonics : harmonics in the trust model / exogeneity fit (default 3; >1 makes the two-heads
        control misspecification-robust).

    Returns
    -------
    TruthConfResult with the (held-out) geometry leg, the de-tilted money leg, the supporting
    matched-separation AUROC, and the overall verdict (go = go_geometry AND go_money).

    Leakage safety: ``B_truth`` (truth plane), ``w_conf`` (confidence direction) and ``beta`` (trust
    model) are ALL fit on TRAIN. The geometry statistic and its bootstrap CI are BOTH evaluated on
    TEST with those directions frozen, so the point estimate lies inside its own interval and a
    direction overfit to TRAIN noise cannot reproduce on held-out TEST.
    """
    X_tr = as_math(X_tr); X_te = as_math(X_te)
    theta_truth_tr = as_math(theta_truth_tr).ravel()
    theta_truth_te = as_math(theta_truth_te).ravel()
    c_tr = as_math(c_tr).ravel(); c_te = as_math(c_te).ravel()
    d = int(X_tr.shape[1])
    n_tr, n_te = int(X_tr.shape[0]), int(X_te.shape[0])

    # ---- 1. truth plane U_truth and recovered truth coordinate (fit on TRAIN) ------------- #
    Y_truth_tr = np.column_stack([np.cos(theta_truth_tr), np.sin(theta_truth_tr)])
    B_truth = fit_linear(X_tr, Y_truth_tr)              # (d, 2): X -> [cos theta, sin theta]
    Q_truth, _ = np.linalg.qr(B_truth)                  # (d, 2) orthonormal basis of the truth plane
    theta_hat_tr = recover_circular_angle(X_tr @ B_truth)
    theta_hat_te = recover_circular_angle(X_te @ B_truth)

    # ---- 2. confidence direction w_conf and its OUT-OF-PLANE part (fit on TRAIN) ----------- #
    w_conf = fit_linear(X_tr, c_tr)                     # (d,)
    w_in = Q_truth @ (Q_truth.T @ w_conf)               # projection onto the truth plane
    w_perp = w_conf - w_in
    perp_norm = float(np.linalg.norm(w_perp))

    # ---- 3. K-harmonic trust model and trust residual on TEST ------------------------------ #
    beta = _fit_trust_kh(theta_hat_tr, c_tr, n_harmonics)
    r_te = c_te - _predict_trust_kh(theta_hat_te, beta, n_harmonics)   # c - c_hat(theta) on TEST

    # ---- 4. GEOMETRY: held-out out-of-plane predictivity of confidence --------------------- #
    # descriptive angles (NOT gated): the two-heads-on-one-latent reference direction.
    ang_obs = _single_angle(B_truth, w_conf)
    c_theta_tr = _predict_trust_kh(theta_hat_tr, beta, n_harmonics)
    if float(np.var(c_theta_tr)) > 1e-12:
        w_conf_2h = fit_linear(X_tr, c_theta_tr)
        ang_2h = _single_angle(B_truth, w_conf_2h)
    else:
        ang_2h = float("nan")                            # ill-defined when c_hat(theta) ~ const

    in_te = X_te @ Q_truth                               # (n_te, 2) in-plane coordinates on TEST
    if perp_norm < 1e-9:
        rho_perp, rho_lo, rho_hi, go_geometry = 0.0, float("nan"), float("nan"), False
    else:
        u_perp = w_perp / perp_norm
        s_te = X_te @ u_perp                             # out-of-plane projection on TEST
        rho_perp = _partial_corr_out_of_plane(c_te, s_te, in_te)
        rng = rng_for(int(seed))
        boots = np.empty(int(n_boot), dtype=MATH)
        for i in range(int(n_boot)):
            idx = _bootstrap_indices(n_te, cluster_ids_te, rng)
            boots[i] = _partial_corr_out_of_plane(c_te[idx], s_te[idx], in_te[idx])
        boots = boots[np.isfinite(boots)]
        if boots.size:
            rho_lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
            rho_hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
        else:
            rho_lo = rho_hi = float("nan")
        go_geometry = bool(np.isfinite(rho_lo) and rho_lo > 0.0)
    rho_perp_ci = (rho_lo, rho_hi)

    # ---- 5. MONEY: confidently-wrong ROC, de-tilted + exogeneity-guarded ------------------- #
    atypical_bin = _as_binary_atypical(atypical_te, atypical_quantile)
    if atypical_bin.shape[0] != n_te:
        raise ValueError("atypical_te must have the same length as the TEST set")
    # EXOGENEITY guard: the label must not be a (K-harmonic) function of the recovered coordinate.
    label_angle_r2 = _r2_angle_fit(theta_hat_te, atypical_bin, n_harmonics)
    exogenous_ok = bool(label_angle_r2 < float(max_label_angle_r2))

    hi_thr = float(np.quantile(c_te, float(hi_conf_quantile)))
    sl = c_te >= hi_thr
    slice_n = int(sl.sum())
    labels = atypical_bin[sl]
    n_cw = int(labels.sum())
    n_neg = int(slice_n - n_cw)
    powered = (slice_n > 0) and (n_cw >= int(min_cw)) and (n_neg >= int(min_cw))

    auroc_r = float("nan")
    auroc_r_lo = float("nan")
    auroc_c_fair = float("nan")
    orient = 1.0
    res_paired = {
        "auroc_a": float("nan"), "auroc_b": float("nan"), "delta": float("nan"),
        "se": float("nan"), "z": float("nan"), "p_one_sided": float("nan"),
        "p_two_sided": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
        "m": n_cw, "n": n_neg,
    }
    if slice_n > 0 and n_cw > 0 and n_neg > 0:
        r_sl, c_sl = r_te[sl], c_te[sl]
        auroc_r = float(auroc(r_sl, labels))
        a_c_raw = float(auroc(c_sl, labels))
        # FAIRLY-ORIENTED baseline: orient confidence to be as predictive as possible (>=0.5).
        # This is conservative for our claim (it STRENGTHENS the baseline) and fixes the
        # range-restriction artefact where raw c scored below chance inside its own slice.
        orient = 1.0 if a_c_raw >= 0.5 else -1.0
        c_fair = orient * c_sl
        auroc_c_fair = float(auroc(c_fair, labels))
        res_paired = delong_test_paired(r_sl, c_fair, labels, alpha=alpha)
        _, auroc_r_lo, _ = delong_ci(r_sl, labels, alpha=alpha)   # absolute AUROC(r) lower bound

    mci_lo = res_paired["ci_lo"]
    # Single, honestly-stated money condition: exogenous + powered + AUROC(r) clears an absolute
    # bar + r beats the fairly-oriented confidence baseline (paired-DeLong CI excludes 0). The CI
    # exclusion alone implies delta>0 and one-sided p<alpha/2, so it is stated as ONE condition.
    go_money = bool(
        exogenous_ok and powered
        and np.isfinite(auroc_r_lo) and (auroc_r_lo > float(min_auroc))
        and np.isfinite(mci_lo) and (mci_lo > 0.0)
    )

    # ---- 6. supporting: confidence-matched separation (synthetic diagnostic, NOT gated) ---- #
    matched_auroc = _matched_separation(c_te, theta_hat_te, atypical_bin)

    # ---- 7. overall verdict --------------------------------------------------------------- #
    go = bool(go_geometry and go_money)
    go_reason = _reason(go, go_geometry, go_money, rho_perp, rho_lo, exogenous_ok, label_angle_r2,
                        auroc_r, auroc_r_lo, min_auroc, auroc_c_fair, mci_lo,
                        n_cw, n_neg, slice_n, min_cw)

    return TruthConfResult(
        rho_perp=float(rho_perp), rho_perp_ci=rho_perp_ci, go_geometry=go_geometry,
        ang_obs=float(ang_obs), ang_2h=float(ang_2h),
        beta=np.asarray(beta, dtype=MATH), auroc_r=float(auroc_r), auroc_r_lo=float(auroc_r_lo),
        auroc_c_fair=float(auroc_c_fair), res_paired=res_paired, n_cw=n_cw, slice_n=slice_n,
        exogenous_ok=exogenous_ok, label_angle_r2=float(label_angle_r2), orient=float(orient),
        go_money=go_money, matched_auroc=float(matched_auroc), go=go, go_reason=go_reason,
        d=d, n_tr=n_tr, n_te=n_te,
        extras={"hi_thr": hi_thr, "n_neg_slice": n_neg, "powered": powered,
                "perp_norm": perp_norm, "n_harmonics": int(n_harmonics),
                "alpha_effective_one_sided": float(alpha / 2.0)},
    )


def _matched_separation(c_te: np.ndarray, theta_hat_te: np.ndarray, atypical_bin: np.ndarray,
                        n_bins: int = 4) -> float:
    """Confidence-matched separation (SYNTHETIC DIAGNOSTIC, NOT gated).

    Within each quantile bin of confidence (where confidence is ~constant), pooled mean AUROC of a
    recovered-truth-coordinate proxy predicting the atypical label. The proxy ``-cos(theta_hat)`` is
    specific to the synthetic plant (atypical near theta=pi) and is NOT meaningful on real data,
    where this leg should be re-derived from the task's own typicality measure. Kept only as a
    weight-free sanity readout. Returns 0.5 if no bin is scorable.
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


def _reason(go, go_geom, go_money, rho_perp, rho_lo, exo_ok, label_r2, auroc_r, auroc_r_lo,
            min_auroc, auroc_c_fair, mci_lo, n_cw, n_neg, slice_n, min_cw) -> str:
    """One-line human-readable GO/NO-GO explanation."""
    if go:
        return (f"GO: confidence has held-out out-of-plane structure (rho_perp={rho_perp:+.3f}, "
                f"CI_lo={rho_lo:+.3f}>0) AND trust residual flags exogenous confident errors "
                f"(AUROC_r={auroc_r:.3f} [CI_lo {auroc_r_lo:.3f}>{min_auroc:.2f}] beats fair "
                f"confidence {auroc_c_fair:.3f}, paired CI_lo={mci_lo:+.3f}>0, n_cw={n_cw}/{slice_n}).")
    parts = ["NO-GO:"]
    if not go_geom:
        parts.append(f"geometry: no held-out out-of-plane confidence structure "
                     f"(rho_perp={rho_perp:+.3f}, CI_lo={rho_lo:+.3f} not>0)")
    if not go_money:
        if not exo_ok:
            parts.append(f"money: label NOT exogenous (R^2(label~theta_hat)={label_r2:.2f} too high "
                         f"-- a truth-derived label makes the trust-residual win circular)")
        elif slice_n == 0 or n_cw == 0 or n_neg == 0:
            parts.append("money: slice EMPTY/degenerate (fail-closed)")
        elif n_cw < min_cw or n_neg < min_cw:
            parts.append(f"money: slice UNPOWERED (n_cw={n_cw}, n_neg={n_neg}, need>={min_cw} each)")
        elif not np.isfinite(auroc_r_lo) or auroc_r_lo <= min_auroc:
            parts.append(f"money: AUROC_r below absolute bar (CI_lo={auroc_r_lo:.3f} <= {min_auroc:.2f})")
        else:
            parts.append(f"money: trust residual does NOT beat fair confidence "
                         f"(AUROC_r={auroc_r:.3f} vs {auroc_c_fair:.3f}, paired CI_lo={mci_lo:+.3f})")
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
    returned by ``reader.read_single(layer, split_tag=...)``. ``atypical_col`` MUST hold an EXOGENOUS
    wrongness signal (model-is-wrong / Delta-G error), never a function of the recovered coordinate;
    the assembler's exogeneity guard will refuse (go_money=False) a label it can reconstruct from
    ``theta_hat``. If ``cluster_col`` is present in the TEST meta it is passed through as
    ``cluster_ids_te`` for a cluster bootstrap. Other kwargs pass to `assemble_truth_vs_confidence`.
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
