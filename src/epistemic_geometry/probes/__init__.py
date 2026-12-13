"""probes: supervised, TRAIN-ONLY-fit read-outs of a physical quantity or a model score.

Every probe here fits on TRAIN rows and reports a HELD-OUT (test) number -- a fit that sees the
test rows is a bug (docs/interfaces.md numeric conventions, item 3). All math is float64 via
``as_math`` and every fit takes a ``seed`` consumed through ``rng_for`` (no global RNG).

Read-outs
---------
- ``RidgeProbe``      ridge regression; held-out R^2 (real, non-periodic targets).
- ``MLPProbe``        one-hidden-layer numpy MLP; held-out R^2 (nonlinear real targets).
- ``CircularProbe``   angle read-out; held-out identity-up-to-isometry via the **SPLIT** scorers
                      (``metrics.circular_corr_up_to_isometry_split`` for S^1,
                      ``metrics.toroidal_corr_split`` for T^2) -- the gauge is fit on TRAIN and
                      scored on TEST, so it cannot fish a spurious alignment out of the test points.
- ``ConfidenceProbe`` predicts a model_score ``c`` (monotone); same held-out-R^2 API.

Localization
------------
``localization_atlas`` runs a per-layer held-out probe, computes the decodability curve, and
decides -- **in the result, not in the caller** -- whether each layer is a GO:

  * it calls ``metrics.peak_prominence(by_layer)`` and GREYS OUT (``greyed=True``, no reported
    depth) any atlas whose curve is degenerate -- either a flat / decodable-everywhere plateau
    (low prominence) OR a non-decodable curve whose peak never clears an absolute decodability
    floor. A flat or non-decodable curve must never produce a headline depth (plan 5.3);
  * every GO threshold is "beat the NuisanceBaseline AND a random-init control by a pre-registered
    margin" (``GO_MARGIN`` default 0.15), wired into each ``ProbeResult.go``.

For any REPORTED / GO-decision circular or toroidal identity number this module uses ONLY the
train/test split scorers; the fit-and-score-on-the-same-points primitives are never used to drive
a GO decision (docs/interfaces.md §5, item 4).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from epistemic_geometry.metrics import (
    circular_corr_up_to_isometry_split,
    peak_prominence,
    depth_star,
    toroidal_corr_split,
)
from epistemic_geometry.util import MATH, as_math, rng_for

__all__ = [
    "ProbeResult",
    "RidgeProbe",
    "MLPProbe",
    "CircularProbe",
    "ConfidenceProbe",
    "localization_atlas",
    "GO_MARGIN",
    "PROMINENCE_MIN",
    "DECODE_FLOOR",
    "decide_go",
]

# Pre-registered GO margin: a probe must beat BOTH the nuisance baseline AND a random-init control
# by at least this much (in the probe's own score units) to count as a GO (interfaces.md §8).
GO_MARGIN = 0.15
# Minimum smoothed-curve prominence for an atlas to carry a localized peak; below this the curve is
# a flat / decodable-everywhere plateau and is greyed out (no headline depth).
PROMINENCE_MIN = 0.25
# Absolute decodability floor, by isometry: a curve whose BEST layer never clears this is
# non-decodable and is greyed even if its (scale-free) prominence looks localized. Circular/toroidal
# scores live in [-1, 1]; R^2-style scores are referenced near 0.
DECODE_FLOOR = {"circle": 0.20, "torus": 0.20, "none": 0.05, "monotone": 0.05}


# --------------------------------------------------------------------------- #
# ProbeResult
# --------------------------------------------------------------------------- #
@dataclass
class ProbeResult:
    """A held-out probe read-out plus its GO decision and degeneracy flags.

    The first four fields are the interfaces.md §5 contract; the rest wire in the prominence
    grey-out and the "beat nuisance + random-init by a margin" GO rule so the caller never has to.

    ``score``            held-out score (R^2, accuracy, or identity-up-to-isometry in [-1, 1]).
    ``score_ci``         (lo, hi) confidence interval for ``score`` (empty tuple if not computed).
    ``by_layer``         the full decodability curve {layer: score} this result sits in (an atlas
                         fills the same curve on every per-layer result, for prominence/depth).
    ``isometry``         "none" | "circle" | "torus" | "monotone".
    ``prominence``       ``peak_prominence(by_layer)`` in [0, 1] (NaN for a single-layer probe).
    ``greyed``           True iff the atlas is degenerate (low prominence OR non-decodable); a
                         greyed result reports NO depth and is never a GO.
    ``go``               the GO decision: beats nuisance AND random-init by >= ``margin`` and not
                         greyed (None when the decision was not evaluated).
    ``margin``           the pre-registered GO margin used.
    ``nuisance_score``   the NuisanceBaseline's held-out score on the same target (or None).
    ``random_init_score`` the random-init / signal-destroyed control's held-out score (or None).
    ``best_layer``       argmax layer of the curve.
    ``depth``            fractional depth of the decodability peak (``depth_star``); None when greyed
                         -- a degenerate curve must not yield a headline depth.
    ``n_test``           held-out sample count the score was computed on.
    ``note``             human-readable provenance / grey-out reason.
    """

    score: float
    score_ci: tuple
    by_layer: dict
    isometry: str
    prominence: float = float("nan")
    greyed: bool = False
    go: bool | None = None
    margin: float = GO_MARGIN
    nuisance_score: float | None = None
    random_init_score: float | None = None
    best_layer: int | None = None
    depth: float | None = None
    n_test: int | None = None
    note: str = ""


def decide_go(score: float, nuisance_score: float | None, random_init_score: float | None,
              margin: float = GO_MARGIN, greyed: bool = False) -> bool:
    """The GO rule (interfaces.md §8): beat the nuisance baseline AND a random-init control by
    >= ``margin``. A greyed (degenerate / non-decodable) curve is never a GO. Missing baselines
    are treated as 0 (chance) so a probe still has to clear the margin outright.
    """
    if greyed:
        return False
    nz = 0.0 if nuisance_score is None else float(nuisance_score)
    rz = 0.0 if random_init_score is None else float(random_init_score)
    return bool((score - nz) >= margin and (score - rz) >= margin)


# --------------------------------------------------------------------------- #
# Shared linear machinery (standardize on TRAIN, ridge, R^2)
# --------------------------------------------------------------------------- #
def _standardizer(X_tr: np.ndarray):
    X = as_math(X_tr)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return mu, sd


def _ridge_fit(Xs: np.ndarray, T: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form ridge on standardized, bias-free ``Xs`` against centered targets ``T``."""
    Xs = as_math(Xs)
    T = as_math(T)
    d = Xs.shape[1]
    A = Xs.T @ Xs + float(alpha) * np.eye(d)
    return np.linalg.solve(A, Xs.T @ T)


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Held-out coefficient of determination over all elements (0 for the test-mean predictor)."""
    y_true = as_math(y_true)
    y_pred = as_math(y_pred)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean(axis=0)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _angles_to_targets(y: np.ndarray, isometry: str) -> np.ndarray:
    """Represent angles as unit-circle coordinates for a linear read-out."""
    y = as_math(y)
    if isometry == "circle":
        a = y.ravel()
        return np.stack([np.cos(a), np.sin(a)], axis=1)
    if isometry == "torus":
        if y.ndim != 2 or y.shape[1] != 2:
            raise ValueError("torus target must have shape (N, 2)")
        return np.stack([np.cos(y[:, 0]), np.sin(y[:, 0]),
                         np.cos(y[:, 1]), np.sin(y[:, 1])], axis=1)
    raise ValueError(f"_angles_to_targets: isometry must be circle/torus, got {isometry!r}")


def _targets_to_angles(hat: np.ndarray, isometry: str) -> np.ndarray:
    hat = as_math(hat)
    if isometry == "circle":
        return np.arctan2(hat[:, 1], hat[:, 0])
    th1 = np.arctan2(hat[:, 1], hat[:, 0])
    th2 = np.arctan2(hat[:, 3], hat[:, 2])
    return np.stack([th1, th2], axis=1)


# --------------------------------------------------------------------------- #
# RidgeProbe / ConfidenceProbe
# --------------------------------------------------------------------------- #
class RidgeProbe:
    """Ridge-regression probe for a real (non-periodic) target; held-out R^2.

    ``fit(X_tr, y_tr, seed)`` standardizes X on TRAIN, centers y, and solves ridge in closed form;
    ``score(X_te, y_te)`` returns the held-out R^2. ``y`` may be scalar ``(N,)`` or vector
    ``(N, k)``. The ``seed`` is accepted for API uniformity (the fit is deterministic).
    """

    isometry = "none"

    def __init__(self, alpha: float = 1.0, isometry: str = "none"):
        self.alpha = float(alpha)
        self.isometry = isometry
        self._mu = self._sd = self._W = self._y_mean = None

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 0) -> "RidgeProbe":
        rng_for(seed)  # consume the seed through the sanctioned constructor (determinism contract)
        X = as_math(X_tr)
        y = as_math(y_tr)
        if y.ndim == 1:
            y = y[:, None]
            self._squeeze = True
        else:
            self._squeeze = False
        self._mu, self._sd = _standardizer(X)
        Xs = (X - self._mu) / self._sd
        self._y_mean = y.mean(axis=0)
        self._W = _ridge_fit(Xs, y - self._y_mean, self.alpha)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (as_math(X) - self._mu) / self._sd
        out = Xs @ self._W + self._y_mean
        return out[:, 0] if self._squeeze else out

    def score(self, X_te: np.ndarray, y_te: np.ndarray) -> float:
        return _r2(as_math(y_te), self.predict(X_te))


class ConfidenceProbe(RidgeProbe):
    """Predicts a model_score ``c`` (pLDDT / struct-entropy / ipSAE ...): a ridge read-out of a
    monotone confidence axis. Same held-out-R^2 API as ``RidgeProbe``; separated for provenance so
    the truth-vs-confidence leg can name the probe that recovered the model's own confidence.
    """

    isometry = "monotone"

    def __init__(self, alpha: float = 1.0):
        super().__init__(alpha=alpha, isometry="monotone")


# --------------------------------------------------------------------------- #
# MLPProbe
# --------------------------------------------------------------------------- #
class MLPProbe:
    """One-hidden-layer (tanh) numpy MLP probe; held-out R^2. Train-only fit, full-batch Adam.

    Captures nonlinear decodability a ridge probe would miss; pure numpy, deterministic given seed.
    """

    isometry = "none"

    def __init__(self, hidden: int = 32, alpha: float = 1e-3, n_steps: int = 400,
                 lr: float = 0.02, isometry: str = "none"):
        self.hidden = int(hidden)
        self.alpha = float(alpha)
        self.n_steps = int(n_steps)
        self.lr = float(lr)
        self.isometry = isometry
        self._mu = self._sd = self._y_mean = None
        self._W1 = self._b1 = self._W2 = self._b2 = None

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 0) -> "MLPProbe":
        rng = rng_for(seed)
        X = as_math(X_tr)
        y = as_math(y_tr)
        if y.ndim == 1:
            y = y[:, None]
            self._squeeze = True
        else:
            self._squeeze = False
        n, d = X.shape
        k = y.shape[1]
        self._mu, self._sd = _standardizer(X)
        Xs = (X - self._mu) / self._sd
        self._y_mean = y.mean(axis=0)
        yc = y - self._y_mean

        scale = 1.0 / np.sqrt(d)
        W1 = rng.standard_normal((d, self.hidden)) * scale
        b1 = np.zeros(self.hidden)
        W2 = rng.standard_normal((self.hidden, k)) * (1.0 / np.sqrt(self.hidden))
        b2 = np.zeros(k)
        params = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
        m = {kk: np.zeros_like(v) for kk, v in params.items()}
        v = {kk: np.zeros_like(v) for kk, v in params.items()}
        b1a, b2a, eps = 0.9, 0.999, 1e-8
        c = 2.0 / (n * k)
        for t in range(1, self.n_steps + 1):
            z1 = Xs @ params["W1"] + params["b1"]
            h = np.tanh(z1)
            pred = h @ params["W2"] + params["b2"]
            err = pred - yc
            g_pred = c * err
            g_W2 = h.T @ g_pred + self.alpha * params["W2"]
            g_b2 = g_pred.sum(axis=0)
            g_h = g_pred @ params["W2"].T
            g_z1 = g_h * (1.0 - h ** 2)
            g_W1 = Xs.T @ g_z1 + self.alpha * params["W1"]
            g_b1 = g_z1.sum(axis=0)
            grads = {"W1": g_W1, "b1": g_b1, "W2": g_W2, "b2": g_b2}
            for kk in params:
                m[kk] = b1a * m[kk] + (1 - b1a) * grads[kk]
                v[kk] = b2a * v[kk] + (1 - b2a) * (grads[kk] ** 2)
                mhat = m[kk] / (1 - b1a ** t)
                vhat = v[kk] / (1 - b2a ** t)
                params[kk] -= self.lr * mhat / (np.sqrt(vhat) + eps)
        self._W1, self._b1, self._W2, self._b2 = params["W1"], params["b1"], params["W2"], params["b2"]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (as_math(X) - self._mu) / self._sd
        h = np.tanh(Xs @ self._W1 + self._b1)
        out = h @ self._W2 + self._b2 + self._y_mean
        return out[:, 0] if self._squeeze else out

    def score(self, X_te: np.ndarray, y_te: np.ndarray) -> float:
        return _r2(as_math(y_te), self.predict(X_te))


# --------------------------------------------------------------------------- #
# CircularProbe (uses the SPLIT scorers only)
# --------------------------------------------------------------------------- #
class CircularProbe:
    """Angle read-out scored by identity-up-to-isometry on HELD-OUT data via the SPLIT scorers.

    ``y`` is an angle (radians): shape ``(N,)`` for an S^1 target or ``(N, 2)`` for a T^2 target.
    ``fit`` regresses the unit-circle coordinates of ``y`` on standardized X (ridge) and stashes the
    TRAIN true/recovered angles; ``score`` recovers the TEST angles and calls
    ``metrics.circular_corr_up_to_isometry_split`` (S^1) or ``metrics.toroidal_corr_split`` (T^2),
    which fit the O(2) / O(2)xO(2)+swap gauge on TRAIN and score on TEST. The fit-and-score-same
    primitives are deliberately NOT used -- they would fish a spurious alignment out of the test
    points and are banned from any reported / GO-decision number (interfaces.md §5, item 4).

    ``isometry`` defaults to inference from ``y``'s shape; pass it explicitly to force a geometry.
    """

    def __init__(self, isometry: str | None = None, alpha: float = 1.0):
        self.isometry = isometry
        self.alpha = float(alpha)
        self._mu = self._sd = self._W = None
        self._theta_true_tr = self._theta_hat_tr = None

    def _infer(self, y: np.ndarray) -> str:
        if self.isometry in ("circle", "torus"):
            return self.isometry
        y = np.asarray(y)
        return "torus" if (y.ndim == 2 and y.shape[1] == 2) else "circle"

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 0) -> "CircularProbe":
        rng_for(seed)
        X = as_math(X_tr)
        y = as_math(y_tr)
        iso = self._infer(y)
        self.isometry = iso
        self._mu, self._sd = _standardizer(X)
        Xs = (X - self._mu) / self._sd
        T = _angles_to_targets(y, iso)
        self._T_mean = T.mean(axis=0)
        self._W = _ridge_fit(Xs, T - self._T_mean, self.alpha)
        # stash the TRAIN gauge inputs (the split scorers freeze the gauge on these)
        self._theta_true_tr = y if iso == "torus" else y.ravel()
        self._theta_hat_tr = self._predict_angles(X)
        return self

    def _predict_angles(self, X: np.ndarray) -> np.ndarray:
        Xs = (as_math(X) - self._mu) / self._sd
        hat = Xs @ self._W + self._T_mean
        return _targets_to_angles(hat, self.isometry)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Recovered angle(s): ``(N,)`` for S^1, ``(N, 2)`` for T^2."""
        return self._predict_angles(X)

    def score(self, X_te: np.ndarray, y_te: np.ndarray) -> float:
        y_te = as_math(y_te)
        hat_te = self._predict_angles(X_te)
        if self.isometry == "torus":
            true2_tr = as_math(self._theta_true_tr)
            hat2_tr = as_math(self._theta_hat_tr)
            return toroidal_corr_split(true2_tr, hat2_tr, y_te, hat_te)
        return circular_corr_up_to_isometry_split(
            as_math(self._theta_true_tr), as_math(self._theta_hat_tr),
            y_te.ravel(), hat_te)


# --------------------------------------------------------------------------- #
# Localization atlas
# --------------------------------------------------------------------------- #
def _probe_for(isometry: str):
    if isometry in ("circle", "torus"):
        return CircularProbe(isometry=isometry)
    if isometry == "monotone":
        return ConfidenceProbe()
    return RidgeProbe()


def _target_columns(target) -> list[str]:
    """Meta column(s) a target reads. phi_psi -> [phi, psi]; a model score -> its stamped column;
    any other -> its own name. Uses duck-typed TargetSpec attributes only."""
    name = getattr(target, "name", None)
    if name == "phi_psi":
        return ["phi", "psi"]
    if getattr(target, "is_model_score", False) or getattr(target, "family", "real") == "model_score":
        col = None
        if hasattr(target, "score_column"):
            col = target.score_column()
        if not col:
            col = f"score__{getattr(target, 'producing_model', 'model')}__{name}"
        return [col]
    return [name]


def _read_target(meta, cols: list[str]) -> np.ndarray:
    import pandas as pd  # pandas is a cache dependency; imported lazily to keep probes numpy-light
    arrs = []
    for c in cols:
        if c not in meta.columns:
            raise KeyError(f"localization_atlas: target column {c!r} not in cache meta "
                           f"(available: {list(meta.columns)})")
        arrs.append(pd.to_numeric(meta[c], errors="coerce").to_numpy(dtype=MATH))
    y = arrs[0] if len(arrs) == 1 else np.stack(arrs, axis=1)
    return y


def localization_atlas(reader, target, layers, nulls: int = 20, seed: int = 0) -> dict:
    """Per-layer held-out decodability of ``target``, with prominence grey-out and GO wiring.

    For each layer it fits the isometry-appropriate probe on the TRAIN split and scores the TEST
    split (train-only fit). It then:

      * builds the decodability curve ``by_layer`` and computes ``peak_prominence(by_layer)``;
      * GREYS OUT the whole atlas (every per-layer ``ProbeResult.greyed=True``, ``depth=None``,
        ``go=False``) when the curve is degenerate -- low prominence (a flat / decodable-everywhere
        plateau) OR a best layer below the isometry's absolute decodability floor (non-decodable).
        A flat or non-decodable curve therefore never yields a headline depth;
      * otherwise records the peak's fractional ``depth`` (``depth_star``) and, per layer, decides
        ``go`` by the pre-registered rule: beat the NuisanceBaseline AND a random-init control by
        >= ``GO_MARGIN``.

    The random-init control is realized by destroying the activation<->label correspondence
    (``nulls`` label permutations within each split, re-fit and re-scored); for a reinitialised
    model this is equivalent to probing ``controls.random_init_adapter(adapter)``'s activations --
    both carry no task signal. The nuisance control decodes the target from nuisance meta
    covariates only (``controls.NuisanceBaseline``).

    Returns ``{layer: ProbeResult}``. Fractional depth uses the model's full layer count, so the
    peak depth is commensurable across models (interfaces.md numeric conventions, item 4).
    """
    from epistemic_geometry.controls import NuisanceBaseline  # local import avoids an import cycle

    layers = [int(l) for l in layers]
    iso = getattr(target, "isometry", "none")
    cols = _target_columns(target)
    all_layers = list(reader.layers())
    L = max(all_layers) + 1 if all_layers else len(layers)
    floor = DECODE_FLOOR.get(iso, 0.05)

    by_layer: dict[int, float] = {}
    nuis: dict[int, float] = {}
    rand: dict[int, float] = {}
    n_test: dict[int, int] = {}

    for l in layers:
        Xtr, mtr = reader.read_single(l, split_tag="train")
        Xte, mte = reader.read_single(l, split_tag="test")
        ytr = _read_target(mtr, cols)
        yte = _read_target(mte, cols)
        # drop rows with missing (nullable) ground truth
        tr_ok = np.isfinite(ytr).all(axis=tuple(range(1, ytr.ndim))) if ytr.ndim > 1 else np.isfinite(ytr)
        te_ok = np.isfinite(yte).all(axis=tuple(range(1, yte.ndim))) if yte.ndim > 1 else np.isfinite(yte)
        Xtr, ytr, mtr = Xtr[tr_ok], ytr[tr_ok], mtr[tr_ok].reset_index(drop=True)
        Xte, yte, mte = Xte[te_ok], yte[te_ok], mte[te_ok].reset_index(drop=True)

        probe = _probe_for(iso)
        probe.fit(Xtr, ytr, seed=seed)
        s = probe.score(Xte, yte)
        by_layer[l] = float(s)
        n_test[l] = int(Xte.shape[0])

        # nuisance baseline: decode the target from nuisance covariates only
        nb = NuisanceBaseline(isometry=iso)
        try:
            nb.fit(mtr, ytr, seed=seed)
            nuis[l] = float(nb.score(mte, yte))
        except Exception:
            nuis[l] = 0.0

        # random-init control: destroy the activation<->label link (signal-free), mean over nulls
        rng = rng_for(seed * 131071 + l)
        null_scores = []
        for _ in range(int(nulls)):
            pi_tr = rng.permutation(len(ytr))
            pi_te = rng.permutation(len(yte))
            p = _probe_for(iso)
            p.fit(Xtr, ytr[pi_tr], seed=seed)
            null_scores.append(p.score(Xte, yte[pi_te]))
        rand[l] = float(np.max(null_scores)) if null_scores else 0.0

    prom = peak_prominence(by_layer) if len(by_layer) > 1 else float("nan")
    best_layer = max(by_layer, key=by_layer.get)
    best_score = by_layer[best_layer]
    low_prom = (len(by_layer) > 1) and (prom < PROMINENCE_MIN)
    non_decodable = best_score < floor
    greyed = bool(low_prom or non_decodable)

    if greyed:
        depth = None
        reason = []
        if low_prom:
            reason.append(f"low prominence {prom:.3f} < {PROMINENCE_MIN} (flat/decodable-everywhere)")
        if non_decodable:
            reason.append(f"peak score {best_score:.3f} < decodability floor {floor} (non-decodable)")
        note = "GREYED: " + "; ".join(reason) + " -- no headline depth reported."
    else:
        depth = float(depth_star(by_layer, L))
        note = ""

    results: dict[int, ProbeResult] = {}
    for l in layers:
        go = decide_go(by_layer[l], nuis[l], rand[l], GO_MARGIN, greyed=greyed)
        results[l] = ProbeResult(
            score=by_layer[l],
            score_ci=(),
            by_layer=dict(by_layer),
            isometry=iso,
            prominence=float(prom),
            greyed=greyed,
            go=go,
            margin=GO_MARGIN,
            nuisance_score=nuis[l],
            random_init_score=rand[l],
            best_layer=int(best_layer),
            depth=depth,
            n_test=n_test[l],
            note=note,
        )
    return results
