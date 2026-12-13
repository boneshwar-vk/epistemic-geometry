"""metrics: circular/toroidal correlation, identifiability-up-to-isometry, trust residual, AUROC.

Pure-numpy, dependency-light. These are the measurement primitives reused by every phase:
- identity up to isometry: did we recover *the* physical angle (not just a reconstructing subspace)?
- trust residual: the part of the model's confidence NOT explained by the recovered truth coordinate.

All functions operate on numpy arrays and take radians for angles.
"""
from __future__ import annotations

import numpy as np

from epistemic_geometry.util import as_math, rng_for

__all__ = [
    "recover_circular_angle",
    "fit_circular_isometry",
    "apply_circular_isometry",
    "circular_corr_up_to_isometry",
    "circular_correlation",
    "circular_design",
    "fit_linear",
    "fit_trust_model",
    "predict_confidence",
    "trust_residual",
    "auroc",
    # --- §7 additions ---
    "toroidal_corr",
    "principal_angles",
    "principal_angles_random_null",
    "wrap_closure",
    "delong_ci",
    "betti",
    "depth_star",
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
    (identity up to isometry). This is the C1 identity metric. If a train/test split is wanted,
    fit the isometry with `fit_circular_isometry` on train and score mean cos on test.
    """
    theta_true = np.asarray(theta_true, dtype=float)
    theta_hat = np.asarray(theta_hat, dtype=float)
    s, phi0 = fit_circular_isometry(theta_true, theta_hat)
    return float(np.mean(np.cos(theta_true - apply_circular_isometry(theta_hat, s, phi0))))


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


def delong_ci(scores: np.ndarray, labels: np.ndarray, alpha: float = 0.05) -> tuple:
    """AUROC with a DeLong confidence interval: returns `(auroc, lo, hi)`.

    Uses the fast-DeLong structural components (Sun & Xu midrank form) for the
    AUC variance, then a Wald interval on the AUC clipped to [0, 1]. `scores` are
    larger-is-more-positive; `labels` are binary (1 = positive). Intended for the
    confidently-wrong slice. A degenerate class returns `(0.5, 0.0, 1.0)`; perfect
    separation (zero variance) collapses the interval to the point estimate.
    """
    scores = as_math(scores)
    labels = np.asarray(labels).astype(int)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return 0.5, 0.0, 1.0
    tx = _midrank(pos)
    ty = _midrank(neg)
    tz = _midrank(np.concatenate([pos, neg]))
    tzx, tzy = tz[:m], tz[m:]
    auc = float(tzx.sum() / m - (m + 1) / 2.0) / n
    v10 = (tzx - tx) / n          # structural components over positives
    v01 = 1.0 - (tzy - ty) / m    # structural components over negatives
    s10 = np.var(v10, ddof=1) if m > 1 else 0.0
    s01 = np.var(v01, ddof=1) if n > 1 else 0.0
    var = s10 / m + s01 / n
    auc = float(min(max(auc, 0.0), 1.0))
    if var <= 0.0:
        return auc, auc, auc
    z = _norm_ppf(1.0 - alpha / 2.0)
    half = z * np.sqrt(var)
    return auc, float(max(0.0, auc - half)), float(min(1.0, auc + half))


def betti(points: np.ndarray, maxdim: int = 2) -> tuple:
    """Light topological signature: estimated Betti numbers `(b0, b1, ..., b_maxdim)`.

    LIMITATION: this is NOT persistent homology. No PH dependency (ripser/gudhi) is
    required or used; if you need rigorous persistence, install one and replace this.
    This estimator returns a coarse cluster-vs-circle-vs-torus signature tuned for the
    clean geometries produced by the circular/torus blocks:
      - b0: connected components of a kNN graph at a data-driven radius.
      - b1/b2: detected from "ring" structure (constant radius + full angular
        coverage + an empty centre) in the top-2 and next-2 PCA planes. A single
        clean circle reads as (1, 1, 0), a clean 2-torus as (1, 2, 1), and an
        unstructured blob/cluster as (1, 0, 0).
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


def depth_star(by_layer: dict, L: int) -> float:
    """Fractional depth of the decodability peak (M1), robust to per-layer noise.

    `by_layer` maps raw layer index -> decodability score; `L` is the model's layer
    count. The scores are lightly smoothed (3-point moving average) before the peak
    is located, and the peak is refined to sub-layer resolution by parabolic
    interpolation of its two neighbours, so a single noisy layer cannot swing the
    estimate. Returns the peak's fractional depth `l* / (L - 1)` in [0, 1]; a peak at
    a later layer gives a larger value.
    """
    if not by_layer:
        raise ValueError("depth_star: empty by_layer")
    layers = np.array(sorted(by_layer), dtype=float)
    vals = np.array([by_layer[int(k)] for k in layers], dtype=float)
    n = len(vals)
    if n == 1:
        peak_layer = layers[0]
    else:
        # center-weighted 3-point smoothing with edge replication (denoise without
        # washing out a genuinely sharp peak on few-layer models)
        pad = np.r_[vals[0], vals, vals[-1]]
        sm = 0.25 * pad[:-2] + 0.5 * pad[1:-1] + 0.25 * pad[2:]
        i = int(np.argmax(sm))
        peak_idx = float(i)
        if 0 < i < n - 1:
            denom = sm[i - 1] - 2 * sm[i] + sm[i + 1]
            if denom < 0:  # concave -> genuine interior peak
                delta = 0.5 * (sm[i - 1] - sm[i + 1]) / denom
                peak_idx = i + float(np.clip(delta, -1.0, 1.0))
        peak_layer = float(np.interp(peak_idx, np.arange(n, dtype=float), layers))
    denomL = max(int(L) - 1, 1)
    return float(np.clip(peak_layer / denomL, 0.0, 1.0))


def delta_ell(truth_by_layer: dict, score_by_layer: dict, L: int) -> float:
    """Depth gap in fractional depth (M1): depth*(truth) - depth*(score).

    Negative when the truth coordinate peaks EARLIER (shallower) than the model's
    self-confidence signal; positive when truth peaks later. Both peaks are located
    with `depth_star` on the SAME layer count `L`.
    """
    return depth_star(truth_by_layer, L) - depth_star(score_by_layer, L)
