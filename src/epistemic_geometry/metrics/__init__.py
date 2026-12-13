"""metrics: circular/toroidal correlation, identifiability-up-to-isometry, trust residual, AUROC.

Pure-numpy, dependency-light. These are the measurement primitives reused by every phase:
- identity up to isometry: did we recover *the* physical angle (not just a reconstructing subspace)?
- trust residual: the part of the model's confidence NOT explained by the recovered truth coordinate.

All functions operate on numpy arrays and take radians for angles.
"""
from __future__ import annotations

from math import erf

import numpy as np

from epistemic_geometry.util import MATH, as_math, rng_for

__all__ = [
    "recover_circular_angle",
    "fit_circular_isometry",
    "apply_circular_isometry",
    "circular_corr_up_to_isometry",
    "circular_corr_up_to_isometry_split",
    "circular_correlation",
    "circular_design",
    "fit_linear",
    "fit_trust_model",
    "predict_confidence",
    "trust_residual",
    "auroc",
    # --- §7 additions ---
    "toroidal_corr",
    "toroidal_corr_split",
    "principal_angles",
    "principal_angles_random_null",
    "wrap_closure",
    "delong_ci",
    "delong_test_paired",
    "betti",
    "depth_star",
    "peak_prominence",
    "delta_ell",
]


# --------------------------------------------------------------------------- #
# Circular coordinate recovery and identifiability up to isometry
# --------------------------------------------------------------------------- #
def recover_circular_angle(code2d: np.ndarray) -> np.ndarray:
    """Angle (radians, in (-pi, pi]) of a 2-D block code, i.e. atan2(y, x)."""
    code2d = np.asarray(code2d, dtype=float)
    return np.arctan2(code2d[..., 1], code2d[..., 0])


def fit_circular_isometry(theta_true: np.ndarray, theta_hat: np.ndarray) -> tuple[float, float]:
    """Best element of O(2) aligning a recovered angle to the true angle.

    Returns (s, phi0) with s in {+1, -1} and offset phi0 maximizing
    E[cos(theta_true - (s*theta_hat + phi0))]. Fit this on TRAIN, score on TEST.
    """
    theta_true = np.asarray(theta_true, dtype=float)
    theta_hat = np.asarray(theta_hat, dtype=float)
    best = (-2.0, 1.0, 0.0)  # (score, s, phi0)
    for s in (1.0, -1.0):
        ang = s * theta_hat
        phi0 = np.arctan2(np.mean(np.sin(theta_true - ang)), np.mean(np.cos(theta_true - ang)))
        score = float(np.mean(np.cos(theta_true - (ang + phi0))))
        if score > best[0]:
            best = (score, s, phi0)
    return best[1], best[2]


def apply_circular_isometry(theta_hat: np.ndarray, s: float, phi0: float) -> np.ndarray:
    """Apply a fitted O(2) element; result wrapped to (-pi, pi]."""
    out = s * np.asarray(theta_hat, dtype=float) + phi0
    return (out + np.pi) % (2 * np.pi) - np.pi


def circular_corr_up_to_isometry(theta_true: np.ndarray, theta_hat: np.ndarray) -> float:
    """Mean cosine agreement after the best O(2) alignment, in [-1, 1].

    ~1 means the recovered angle IS the true angle up to an unimportant rotation/reflection
    (identity up to isometry). This is the C1 identity metric.

    WARNING (gauge fishing): this fits the O(2) gauge (s, phi0) on the SAME points it scores,
    so on SMALL samples it inflates the null -- two *independent* angle sets score a positive
    mean |corr| (~0.21 at N=30, ~0.13 at N=80, ~0.08 at N=200), comparable to the +-0.15 GO
    margin. For any headline/held-out number use `circular_corr_up_to_isometry_split`, which
    fits the gauge on TRAIN and scores on TEST (contract docs/interfaces.md 5, item 4). Keep
    this fit+score-on-same form only for large-N invariance checks, never for a GO decision.
    """
    theta_true = np.asarray(theta_true, dtype=float)
    theta_hat = np.asarray(theta_hat, dtype=float)
    s, phi0 = fit_circular_isometry(theta_true, theta_hat)
    return float(np.mean(np.cos(theta_true - apply_circular_isometry(theta_hat, s, phi0))))


def circular_corr_up_to_isometry_split(theta_true_tr: np.ndarray, theta_hat_tr: np.ndarray,
                                       theta_true_te: np.ndarray, theta_hat_te: np.ndarray) -> float:
    """Leakage-safe identity-up-to-isometry: fit the O(2) gauge on TRAIN, score on TEST.

    Fits (s, phi0) that best aligns `theta_hat_tr` to `theta_true_tr`, then returns the mean
    cosine agreement on the held-out TEST pair under that FIXED gauge. This is the form the
    contract requires for any reported/headline C1 number: because the gauge is frozen from
    train, it cannot fish a spurious alignment out of the test points, so under the null
    (hat independent of truth) it sits at ~0 for any N -- unlike `circular_corr_up_to_isometry`.
    """
    s, phi0 = fit_circular_isometry(np.asarray(theta_true_tr, dtype=MATH),
                                    np.asarray(theta_hat_tr, dtype=MATH))
    aligned = apply_circular_isometry(np.asarray(theta_hat_te, dtype=MATH), s, phi0)
    return float(np.mean(np.cos(np.asarray(theta_true_te, dtype=MATH) - aligned)))


def circular_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Jammalamadaka-Sarma circular correlation coefficient in [-1, 1]."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    abar = np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a)))
    bbar = np.arctan2(np.mean(np.sin(b)), np.mean(np.cos(b)))
    sa, sb = np.sin(a - abar), np.sin(b - bbar)
    denom = np.sqrt(np.sum(sa ** 2) * np.sum(sb ** 2))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(sa * sb) / denom)


# --------------------------------------------------------------------------- #
# Trust residual (confidence not explained by the recovered truth coordinate)
# --------------------------------------------------------------------------- #
def circular_design(theta: np.ndarray) -> np.ndarray:
    """Design matrix [1, cos(theta), sin(theta)] for regressing a scalar on a circular coordinate."""
    theta = np.asarray(theta, dtype=float)
    return np.stack([np.ones_like(theta), np.cos(theta), np.sin(theta)], axis=1)


def fit_linear(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ordinary least squares coefficients for X @ beta ~= y (lstsq)."""
    beta, *_ = np.linalg.lstsq(np.asarray(X, float), np.asarray(y, float), rcond=None)
    return beta


def fit_trust_model(theta_hat_train: np.ndarray, c_train: np.ndarray) -> np.ndarray:
    """Fit c_hat(theta) = beta . [1, cos theta, sin theta] on TRAIN. Returns beta."""
    return fit_linear(circular_design(theta_hat_train), c_train)


def predict_confidence(theta_hat: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Predicted confidence from the recovered coordinate, c_hat(theta)."""
    return circular_design(theta_hat) @ np.asarray(beta, float)


def trust_residual(theta_hat: np.ndarray, c: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """r = c - c_hat(theta): the part of confidence NOT explained by the truth coordinate.

    Large positive r = the model is more confident than the recovered truth coordinate warrants
    (the 'confidently wrong' signature). beta is fit on train via `fit_trust_model`.
    """
    return np.asarray(c, float) - predict_confidence(theta_hat, beta)


# --------------------------------------------------------------------------- #
# AUROC (rank-based; no sklearn dependency)
# --------------------------------------------------------------------------- #
def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve for `scores` predicting binary `labels` (1=positive).

    Rank-based (Mann-Whitney U) with tie handling. Returns 0.5 when a class is empty.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            avg = (ranks[order[i]] + ranks[order[j]]) / 2.0
            ranks[order[i:j + 1]] = avg
        i = j + 1
    sum_pos = ranks[pos].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# --------------------------------------------------------------------------- #
# §7 Metrics additions (all math fp32/float64; see docs/interfaces.md)
# --------------------------------------------------------------------------- #
def toroidal_corr(true2: np.ndarray, hat2: np.ndarray) -> float:
    """Toroidal identity-up-to-isometry agreement for a 2-torus (two angles each).

    `true2`, `hat2` are `(N, 2)` arrays of angles (radians). The isometry group of
    T^2 is O(2) x O(2) composed with a possible swap of the two circle factors; we
    maximize the mean per-factor cosine agreement over both factor assignments,
    aligning each circle independently (reuses `fit_circular_isometry`). Returns the
    mean of the two aligned circular correlations, in [-1, 1]; ~1 means the recovered
    torus coordinates ARE the true ones up to an unimportant per-factor rotation/
    reflection and factor relabelling.
    """
    true2 = as_math(true2)
    hat2 = as_math(hat2)
    if true2.ndim != 2 or true2.shape[1] != 2 or hat2.shape != true2.shape:
        raise ValueError("toroidal_corr expects true2, hat2 of shape (N, 2)")

    def _aligned_cos(a, b):
        s, phi0 = fit_circular_isometry(a, b)
        return float(np.mean(np.cos(a - apply_circular_isometry(b, s, phi0))))

    best = -2.0
    for perm in ((0, 1), (1, 0)):  # identity or swap the two circle factors
        c0 = _aligned_cos(true2[:, 0], hat2[:, perm[0]])
        c1 = _aligned_cos(true2[:, 1], hat2[:, perm[1]])
        best = max(best, 0.5 * (c0 + c1))
    return best


def toroidal_corr_split(true2_tr: np.ndarray, hat2_tr: np.ndarray,
                        true2_te: np.ndarray, hat2_te: np.ndarray) -> float:
    """Leakage-safe toroidal identity: fit the O(2)xO(2)+swap gauge on TRAIN, score on TEST.

    Chooses the factor assignment and the two per-circle O(2) gauges on the TRAIN pair, then
    scores the mean per-factor cosine agreement on the held-out TEST pair under that FIXED
    choice. Same rationale as `circular_corr_up_to_isometry_split`: both the per-factor gauge
    AND the factor-swap are fished from TEST by `toroidal_corr`, so for a reported torus-identity
    number use this split form. Returns the mean of the two aligned circular correlations.
    """
    true2_tr = as_math(true2_tr); hat2_tr = as_math(hat2_tr)
    true2_te = as_math(true2_te); hat2_te = as_math(hat2_te)
    for arr in (true2_tr, hat2_tr, true2_te, hat2_te):
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("toroidal_corr_split expects (N, 2) arrays")

    def _gauges_and_trainscore(perm):
        gauges, train_total = [], 0.0
        for f in (0, 1):
            s, phi0 = fit_circular_isometry(true2_tr[:, f], hat2_tr[:, perm[f]])
            gauges.append((s, phi0))
            aligned_tr = apply_circular_isometry(hat2_tr[:, perm[f]], s, phi0)
            train_total += float(np.mean(np.cos(true2_tr[:, f] - aligned_tr)))
        return gauges, 0.5 * train_total

    # pick BOTH the factor-swap and the per-circle gauges on TRAIN (no test fishing)...
    best_perm, best_gauges, best_train = (0, 1), None, -2.0
    for perm in ((0, 1), (1, 0)):
        gauges, train_score = _gauges_and_trainscore(perm)
        if train_score > best_train:
            best_train, best_perm, best_gauges = train_score, perm, gauges
    # ...then score the frozen choice on TEST.
    total = 0.0
    for f in (0, 1):
        s, phi0 = best_gauges[f]
        aligned = apply_circular_isometry(hat2_te[:, best_perm[f]], s, phi0)
        total += float(np.mean(np.cos(true2_te[:, f] - aligned)))
    return 0.5 * total


def principal_angles(U_truth: np.ndarray, U_conf: np.ndarray) -> np.ndarray:
    """Principal angles (radians, ascending) between two subspaces.

    `U_truth` is `(d, k_truth)`, `U_conf` is `(d, k_conf)`; columns span each
    subspace and need not be orthonormal (we orthonormalize with QR first). Returns
    an array of length `min(k_truth, k_conf)` of angles in `[0, pi/2]`; small angles
    mean the two subspaces share directions (the truth subspace and the confidence
    subspace overlap). Compare against `principal_angles_random_null` for significance.
    """
    A = as_math(U_truth)
    B = as_math(U_conf)
    if A.ndim == 1:
        A = A[:, None]
    if B.ndim == 1:
        B = B[:, None]
    if A.shape[0] != B.shape[0]:
        raise ValueError("principal_angles: subspaces must live in the same ambient dim")
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    return np.sort(np.arccos(s))


def principal_angles_random_null(d: int, k_truth: int, k_conf: int, seed: int,
                                 n_samples: int = 200) -> np.ndarray:
    """Matched-norm random null for `principal_angles`.

    Draws `n_samples` pairs of random Gaussian subspaces of the SAME ambient
    dimension `d` and the SAME dimensions `k_truth`, `k_conf`, orthonormalizes them
    (matching the norm/geometry of the observed bases), and returns the principal
    angles for each draw as an array of shape `(n_samples, min(k_truth, k_conf))`.
    An observed set of principal angles is "real" only if it sits below this null.
    """
    rng = rng_for(seed)
    m = min(int(k_truth), int(k_conf))
    out = np.empty((int(n_samples), m), dtype=float)
    for i in range(int(n_samples)):
        A = rng.standard_normal((int(d), int(k_truth)))
        B = rng.standard_normal((int(d), int(k_conf)))
        out[i] = principal_angles(A, B)
    return out


def wrap_closure(outputs_over_2pi: np.ndarray) -> float:
    """Return-to-baseline residual after sweeping a circular coordinate through 2*pi.

    `outputs_over_2pi` holds a model output sampled while a circular coordinate is
    driven once around the loop from 0 to 2*pi (first axis = sweep; it may be scalar
    `(T,)` or vector `(T, d)` per step, with the endpoint at 2*pi included). Returns
    the endpoint gap ||out(2*pi) - out(0)|| normalized by the RMS variation of the
    output over the loop, so it is scale-free: ~0 for a genuinely periodic/closing
    response, order 1 or more for a response that fails to return to baseline.
    """
    y = as_math(outputs_over_2pi)
    if y.ndim == 1:
        y = y[:, None]
    if y.shape[0] < 2:
        return 0.0
    gap = float(np.linalg.norm(y[-1] - y[0]))
    scale = float(np.sqrt(np.mean(np.sum((y - y.mean(axis=0)) ** 2, axis=1))))
    if scale < 1e-12:
        return 0.0
    return gap / scale


# ----- DeLong CI for AUROC (proper DeLong variance, pure numpy) ------------- #
def _midrank(x: np.ndarray) -> np.ndarray:
    """1-based midranks with tie averaging (Sun & Xu fast-DeLong primitive)."""
    J = np.argsort(x, kind="mergesort")
    Z = x[J]
    N = len(x)
    T = np.empty(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(N, dtype=float)
    out[J] = T
    return out


def _norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation; no scipy)."""
    if p <= 0.0:
        return -np.inf
    if p >= 1.0:
        return np.inf
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    dd = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
          3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = np.sqrt(-2 * np.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((dd[0] * q + dd[1]) * q + dd[2]) * q + dd[3]) * q + 1)
    if p > phigh:
        q = np.sqrt(-2 * np.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((dd[0] * q + dd[1]) * q + dd[2]) * q + dd[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def _norm_cdf(z: float) -> float:
    """Forward standard-normal CDF Phi(z) via math.erf (no scipy).

    `_norm_ppf` is the INVERSE CDF; p-values need the forward CDF, so this is its
    companion: Phi(z) = 0.5 * (1 + erf(z / sqrt(2))).
    """
    return 0.5 * (1.0 + erf(float(z) / np.sqrt(2.0)))


def _delong_components(scores: np.ndarray, labels: np.ndarray) -> tuple:
    """Fast-DeLong structural components for ONE predictor on binary labels.

    Returns `(auc, v10, v01, m, n)`: the DeLong AUC point estimate (clipped to [0,1]),
    the per-positive structural components `v10` (length m = #positives) and per-negative
    components `v01` (length n = #negatives), and the class counts. Positives are
    `labels == 1`, negatives `labels == 0`, concatenated in order `[pos, neg]` so the
    midranks match `delong_ci` exactly. A degenerate class (m == 0 or n == 0) returns
    `(0.5, empty, empty, m, n)`. Shared by `delong_ci` (single-ROC CI) and
    `delong_test_paired` (correlated two-ROC covariance), guaranteeing both read the AUC
    and its variance components from identical midrank bookkeeping.
    """
    scores = as_math(scores)
    labels = np.asarray(labels).astype(int)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return 0.5, np.empty(0, dtype=MATH), np.empty(0, dtype=MATH), m, n
    tx = _midrank(pos)
    ty = _midrank(neg)
    tz = _midrank(np.concatenate([pos, neg]))
    tzx, tzy = tz[:m], tz[m:]
    auc = float(tzx.sum() / m - (m + 1) / 2.0) / n
    v10 = (tzx - tx) / n          # structural components over positives
    v01 = 1.0 - (tzy - ty) / m    # structural components over negatives
    auc = float(min(max(auc, 0.0), 1.0))
    return auc, v10, v01, m, n


def delong_ci(scores: np.ndarray, labels: np.ndarray, alpha: float = 0.05) -> tuple:
    """AUROC with a DeLong confidence interval: returns `(auroc, lo, hi)`.

    Uses the fast-DeLong structural components (Sun & Xu midrank form) for the
    AUC variance, then a Wald interval on the AUC clipped to [0, 1]. `scores` are
    larger-is-more-positive; `labels` are binary (1 = positive). Intended for the
    confidently-wrong slice. A degenerate class returns `(0.5, 0.0, 1.0)`; perfect
    separation (zero variance) collapses the interval to the point estimate.
    """
    auc, v10, v01, m, n = _delong_components(scores, labels)
    if m == 0 or n == 0:
        return 0.5, 0.0, 1.0
    s10 = np.var(v10, ddof=1) if m > 1 else 0.0
    s01 = np.var(v01, ddof=1) if n > 1 else 0.0
    var = s10 / m + s01 / n
    if var <= 0.0:
        return auc, auc, auc
    z = _norm_ppf(1.0 - alpha / 2.0)
    half = z * np.sqrt(var)
    return auc, float(max(0.0, auc - half)), float(min(1.0, auc + half))


def delong_test_paired(scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray,
                       alpha: float = 0.05) -> dict:
    """One- and two-sided DeLong test that AUROC(scores_a) > AUROC(scores_b) on the SAME
    labeled cases (fast-DeLong correlated-ROC covariance). scores larger = more positive;
    labels binary (1=positive). 'a' is the candidate (trust residual), 'b' the baseline
    (confidence head).

    This is the CORRELATED-ROC comparison: because both AUCs are estimated on the same
    cases, their estimators are dependent and the variance of the difference must subtract
    `2*cov(auc_a, auc_b)`. Comparing two independent single-ROC confidence intervals (e.g.
    two `delong_ci` calls) ignores that covariance and is the WRONG, underpowered test.

    Returns a dict with keys: "auroc_a", "auroc_b", "delta" (= a - b), "se" (SE of the
    difference, >=0), "z", "p_one_sided" (P(delta<=0) under H0 = 1 - Phi(z)), "p_two_sided",
    "ci_lo", "ci_hi" ((1-alpha) Wald CI on delta), "m" (#positive), "n" (#negative).

    Guard doctrine ("never manufacture significance"): a degenerate class, a non-positive /
    non-finite SE, or identical predictors (delta 0, var 0) yield z and all p-values and the
    CI as NaN -- never p=1.0 and never p=0.0 -- so the downstream GO gate (delta>0 AND
    ci_lo>0 AND p_one_sided<alpha) correctly fails closed.
    """
    scores_a = as_math(scores_a)
    scores_b = as_math(scores_b)
    labels = np.asarray(labels).astype(int)
    if scores_a.shape[0] != labels.shape[0] or scores_b.shape[0] != labels.shape[0]:
        raise ValueError(
            "delong_test_paired: scores_a, scores_b, labels must have equal length "
            f"(got {scores_a.shape[0]}, {scores_b.shape[0]}, {labels.shape[0]})")

    auc_a, v10_a, v01_a, m, n = _delong_components(scores_a, labels)
    auc_b, v10_b, v01_b, m_b, n_b = _delong_components(scores_b, labels)
    # m, n are identical across predictors because the labels are shared (m == m_b, n == n_b).

    nan = float("nan")
    if m == 0 or n == 0:
        return {
            "auroc_a": 0.5, "auroc_b": 0.5,
            "delta": 0.0, "se": 0.0,
            "z": nan, "p_one_sided": nan, "p_two_sided": nan,
            "ci_lo": nan, "ci_hi": nan,
            "m": int(m), "n": int(n),
        }

    delta = float(auc_a - auc_b)

    # fast-DeLong correlated covariance of (auc_a, auc_b):
    #   S10 = 2x2 cov (ddof=1) of the per-positive components, S01 = same over negatives.
    S10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1) if m > 1 else np.zeros((2, 2), dtype=MATH)
    S01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1) if n > 1 else np.zeros((2, 2), dtype=MATH)
    cov = S10 / m + S01 / n                 # 2x2 covariance matrix of (auc_a, auc_b)
    var_delta = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se = float(np.sqrt(var_delta)) if (var_delta > 0.0 and np.isfinite(var_delta)) else 0.0

    if se > 0.0 and np.isfinite(se):
        z = delta / se
        p_one_sided = 1.0 - _norm_cdf(z)              # small => a beats b
        p_two_sided = 2.0 * (1.0 - _norm_cdf(abs(z)))
        zc = _norm_ppf(1.0 - alpha / 2.0)
        half = zc * se
        ci_lo, ci_hi = delta - half, delta + half
    else:
        z = p_one_sided = p_two_sided = ci_lo = ci_hi = nan

    return {
        "auroc_a": float(auc_a), "auroc_b": float(auc_b),
        "delta": delta, "se": se,
        "z": float(z), "p_one_sided": float(p_one_sided), "p_two_sided": float(p_two_sided),
        "ci_lo": float(ci_lo), "ci_hi": float(ci_hi),
        "m": int(m), "n": int(n),
    }


def betti(points: np.ndarray, maxdim: int = 2) -> tuple:
    """Light topological signature: estimated Betti numbers `(b0, b1, ..., b_maxdim)`.

    LIMITATION: this is NOT persistent homology. No PH dependency (ripser/gudhi) is
    required or used; if you need rigorous persistence, install one and replace this. It is a
    coarse cluster-vs-circle signature, only a heuristic, and must never be reported as a Betti
    number:
      - b0: connected components of a kNN graph at a data-driven radius.
      - b1/b2: a "ring" test (near-constant radius + full angular coverage + an empty centre)
        applied to the top-2 and next-2 PCA planes. b1 = number of PCA planes that read as a
        ring; b2 = 1 iff b1 >= 2 (a crude "two independent loops" proxy, NOT a cavity test).

    What it can and cannot see. A single clean circle reads as (1, 1, 0) and an unstructured
    blob as (1, 0, 0) -- those are reliable. A 2-torus is detected ONLY when its two circle
    factors fall in SEPARATE, variance-ORDERED PCA planes (e.g. after `isa_torus_factor`, or
    with distinct radii); a symmetric equal-radius 2-torus has degenerate (equal-variance) PCA
    planes, so the top-2/next-2 planes are arbitrary mixtures that do NOT read as rings and it
    reports (1, 0, 0) -- a FALSE NEGATIVE, not a torus signature. Do not use `betti` to *claim*
    a torus; use it only as a weak circle/blob discriminator, and confirm toroidal structure
    with `toroidal_corr` / `isa_torus_factor`.
    """
    X = as_math(points)
    if X.ndim != 2:
        raise ValueError("betti expects points of shape (N, d)")
    N = X.shape[0]
    b0 = _n_components(X)
    b = [b0, 0, 0]
    if maxdim >= 1 and N >= 8:
        Xc = X - X.mean(axis=0)
        # PCA directions
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        planes = []
        for a, bb in ((0, 1), (2, 3)):
            if bb < Vt.shape[0]:
                planes.append(Xc @ Vt[[a, bb]].T)
        rings = sum(1 for p in planes if _is_ring(p))
        b[1] = rings
        if maxdim >= 2:
            b[2] = 1 if rings >= 2 else 0
    return tuple(b[:maxdim + 1])


def _n_components(X: np.ndarray) -> int:
    """Connected components of a kNN graph at a data-driven radius (union-find)."""
    N = X.shape[0]
    if N <= 1:
        return N
    d2 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    nn = np.sqrt(d2.min(axis=1))
    radius = float(np.median(nn) * 2.5 + 1e-9)
    parent = list(range(N))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    iu, ju = np.where(d2 <= radius ** 2)
    for a, bb in zip(iu.tolist(), ju.tolist()):
        ra, rb = find(a), find(bb)
        if ra != rb:
            parent[ra] = rb
    return len({find(a) for a in range(N)})


def _is_ring(xy: np.ndarray) -> bool:
    """Heuristic: do 2-D points form a ring (constant radius, full angle, empty centre)?"""
    xy = as_math(xy)
    r = np.linalg.norm(xy, axis=1)
    rmed = float(np.median(r))
    if rmed < 1e-9:
        return False
    radius_cv = float(np.std(r) / rmed)                 # low for a clean ring
    ang = np.arctan2(xy[:, 1], xy[:, 0])
    hist, _ = np.histogram(ang, bins=12, range=(-np.pi, np.pi))
    full_coverage = bool(np.all(hist > 0))              # no empty arc
    empty_centre = float(r.min()) > 0.35 * rmed         # points avoid the centre
    return radius_cv < 0.35 and full_coverage and empty_centre


def _depth_smooth(by_layer: dict):
    """Shared front-end for depth_star / peak_prominence: sorted layers, values, and a
    symmetric 3-point binomial smoothing of the values (edge-replicated).

    The kernel [0.25, 0.5, 0.25] is SYMMETRIC, hence location-preserving: it attenuates a
    lone 1-layer spike without shifting the position of a genuine (symmetric) peak. This is
    deliberate -- the peak ORDERING, and therefore the SIGN of delta_ell, must not depend on
    the smoothing kernel. (The earlier builder note that "flat averaging flipped the sign on
    few-layer data" was a symptom of unhandled flat/tie curves, not of the kernel weights;
    that is fixed below by explicit flat/plateau handling, so the sign is now kernel-robust --
    see tests/test_metrics_ext.py::test_depth_star_kernel_invariant_sign.)
    """
    if not by_layer:
        raise ValueError("depth_star: empty by_layer")
    layers = np.array(sorted(by_layer), dtype=MATH)
    vals = np.array([by_layer[int(k)] for k in layers], dtype=MATH)
    n = len(vals)
    if n == 1:
        return layers, vals, vals.copy()
    pad = np.r_[vals[0], vals, vals[-1]]
    sm = 0.25 * pad[:-2] + 0.5 * pad[1:-1] + 0.25 * pad[2:]
    return layers, vals, sm


def peak_prominence(by_layer: dict) -> float:
    """Relative prominence of the decodability peak, in [0, 1] -- a degeneracy flag.

    Returns `spread / (spread + mad)` of the smoothed curve, where `spread = max - min`
    and `mad` is the median absolute deviation from the median. It is ~0 for a flat /
    degenerate (non-decodable OR decodable-everywhere) curve and approaches 1 for a sharply
    localized peak; scale-free. `depth_star` returns the NEUTRAL midpoint 0.5 for a flat
    curve, so the pipeline should use this to GREY OUT low-prominence cells rather than trust
    their `depth_star` / `delta_ell` (see plan_1_complete.md 5.3 "grey under-powered cells").
    """
    _, _, sm = _depth_smooth(by_layer)
    if sm.size < 2:
        return 0.0
    spread = float(sm.max() - sm.min())
    if spread <= 0.0:
        return 0.0
    mad = float(np.median(np.abs(sm - np.median(sm))))
    return float(spread / (spread + mad + 1e-12))


def depth_star(by_layer: dict, L: int, frac: float = 0.9) -> float:
    """COMMITMENT / saturation-onset depth (M1): the earliest fractional depth at which a
    quantity's decodability first reaches `frac` of the way from its baseline to its asymptote.

    This is the estimand the plan (plan_1_complete.md 5.3/5.4) always promised -- "commitment /
    saturation depth" -- NOT a decodability *peak*. The distinction is the whole ball game and
    was the headline-threatening bug found in review:

      The OLD estimator returned the smoothed-curve ARGMAX (with a plateau->mean-index rule).
      For a monotone-SATURATING curve (rises, then plateaus high) the argmax sits at the LAST
      layer, and the plateau rule drifted broad plateaus toward 0.5 -- so for essentially any
      rising-then-flat score the peak read LATE, manufacturing `delta_ell < 0` from curve SHAPE
      rather than from anything epistemic. A commitment-ONSET estimator instead asks *where does
      the signal become (nearly) fully available*, which is what "the model commits X at depth l"
      means, and it distinguishes onset from plateau-end: a curve that reaches 90% of its
      asymptote at layer 2 then plateaus to layer 10 commits at ~2, not ~10.

    Both the truth leg and the score leg go through the SAME onset estimator, so there is no
    built-in asymmetry: `delta_ell < 0` genuinely means truth commits SHALLOWER than the
    confidence signal, not that one curve shape was read differently from the other.

    Definition (robust to per-layer noise and smoothing kernel):
      * smooth with the symmetric 3-point kernel; `baseline = min(sm)`, `asymptote = max(sm)`.
      * `spread = asymptote - baseline`; if `spread <= 0` the curve is flat/degenerate -> return
        the NEUTRAL midpoint 0.5 (never the shallow end), and grey the cell out upstream via
        `peak_prominence`.
      * `threshold = baseline + frac * spread`; `depth*` = the FIRST left-to-right crossing of
        `threshold`, linearly interpolated between the bracketing layers for sub-layer
        resolution. (A curve already above threshold at layer 0 -- e.g. a decreasing curve, i.e.
        the quantity is available from the start -- commits at ~0.)

    Returns fractional depth `l* / (L - 1)` in [0, 1]. Operates in FRACTIONAL depth, but note
    (review R1): fractional depth is only commensurable WITHIN an architecture; cross-model
    comparison of `depth*` is qualitative, not a subtractable number. `frac` is exposed so the
    paper can report sign-robustness across the commitment threshold.
    """
    layers, _, sm = _depth_smooth(by_layer)
    n = len(sm)
    denomL = max(int(L) - 1, 1)
    if n == 1:
        return float(np.clip(layers[0] / denomL, 0.0, 1.0))
    baseline = float(sm.min())
    asymptote = float(sm.max())
    spread = asymptote - baseline
    if spread <= 0.0:
        # flat / degenerate: no commitment point -> neutral midpoint, never the shallow end.
        return 0.5
    threshold = baseline + float(np.clip(frac, 0.0, 1.0)) * spread
    # first left-to-right index at or above threshold = onset of commitment.
    above = np.where(sm >= threshold)[0]
    i = int(above[0])
    if i == 0:
        onset_idx = 0.0  # already committed at the first cached layer
    else:
        # linear interpolation of the crossing between layer i-1 (below) and i (>=threshold)
        lo_v, hi_v = float(sm[i - 1]), float(sm[i])
        t = 0.0 if hi_v == lo_v else (threshold - lo_v) / (hi_v - lo_v)
        onset_idx = (i - 1) + float(np.clip(t, 0.0, 1.0))
    onset_layer = float(np.interp(onset_idx, np.arange(n, dtype=MATH), layers))
    return float(np.clip(onset_layer / denomL, 0.0, 1.0))


def delta_ell(truth_by_layer: dict, score_by_layer: dict, L: int, frac: float = 0.9) -> float:
    """WITHIN-MODEL depth gap in fractional depth (M1): depth*(truth) - depth*(score), where
    depth* is the COMMITMENT-onset depth (see `depth_star`).

    Negative when the physical truth coordinate commits EARLIER (shallower) than the confidence
    signal; positive when truth commits later. Both onsets are located with `depth_star` on the
    SAME layer count `L` and the same `frac`.

    SCOPE (review R1/R3, resolved in plan_1_critique_and_revision 3.1): this is a WITHIN-
    architecture statistic. depth* is only commensurable within one stack, so `delta_ell` must
    be subtracted only when truth and score are read from the SAME model's layers. A cross-model
    "gap" (truth in model A minus a confidence signal borrowed from model B) is reported only
    qualitatively, never as this subtraction.

    `delta_ell` is only meaningful when BOTH curves have a localized commitment (not flat): a
    flat curve contributes depth* = 0.5, but such a cell must still be GREYED OUT upstream via
    `peak_prominence` (plan 5.3), not reported as a headline Delta-ell.
    """
    return depth_star(truth_by_layer, L, frac=frac) - depth_star(score_by_layer, L, frac=frac)
