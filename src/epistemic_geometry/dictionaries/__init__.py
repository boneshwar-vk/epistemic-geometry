"""dictionaries: scalar TopK SAE, Euclidean BSF blocks, circular S^1 and torus T^2 blocks.

The curved read-outs (`CircularBlock`, `TorusBlock`) use a FIXED unit-circle / unit-torus
code geometry and are mostly *fitted* (their subspaces and per-factor decoders are solved,
not trained by SGD); the flat dictionaries (`TopKSAE`, `EuclideanBlock`) are trained with a
small pure-numpy Adam loop. These are CONTROLS: the curved geometry is the hypothesis, the
scalar/Euclidean dictionaries are the straw men it must beat *at equal description length*
(`matched_bits`), never at equal width.

Conventions (docs/interfaces.md): all math in float64 (`as_math`); every fit takes a `seed`
and uses `rng_for(seed)` only; unsupervised fits see TRAIN rows only. No torch.
"""
from __future__ import annotations

import numpy as np

from epistemic_geometry.metrics import (circular_corr_up_to_isometry_split,
                                        recover_circular_angle, toroidal_corr_split)
from epistemic_geometry.util import as_math, rng_for

__all__ = [
    "TopKSAE",
    "EuclideanBlock",
    "CircularBlock",
    "TorusBlock",
    "matched_bits",
    "isa_torus_factor",
    "Q_BITS",
    # --- M5: identity-up-to-isometry frontier (additive; matched_bits is untouched) ---
    "recover_coordinate_from_codes",
    "identity_frontier",
    "frontier_dominance",
]

# Bits spent quantizing one real coefficient / one angle in the description length.
Q_BITS = 8
_LOG2E = np.log2(np.e)


# --------------------------------------------------------------------------- #
# Description-length helpers (shared bit accounting; never counts width)
# --------------------------------------------------------------------------- #
def _residual_bits_per_sample(resid: np.ndarray, signal: np.ndarray) -> float:
    """Coding cost of the reconstruction residual, in bits per sample, referenced to the
    SAME quantization precision the value-bits use (`Q_BITS`) and to the signal's own scale.

    WHY NOT a bare Gaussian differential entropy (the old `0.5*d*log2(2*pi*e*var + 1.0)`):
    differential entropy grows only LOGARITHMICALLY with the residual variance, while the code
    bits a dictionary saves by dropping a coordinate are LINEAR. So a curved block could DUMP
    real variance into a log-cheap residual and still "win at equal bits" even on data whose
    geometry it does not match (an r2=0.79 CircularBlock beating an r2=1.0 TopKSAE on a
    Euclidean blob) -- the matched-bits control would be vacuous. The arbitrary `+1.0` floor
    was absolute (not scale-free) and made any residual below ~0.1 variance nearly free.

    Fair accounting: describe the residual to the same per-dimension resolution to which the
    retained coefficients are quantized. With `Q_BITS` bits per coordinate over a dynamic range
    set by the signal's own std, the quantization step is `delta^2 = var(signal) / 2^(2*Q_BITS)`.
    Residual bits per dim = `0.5 * max(log2(var_resid / delta^2), 0)`, floored at 0 once the
    residual drops below that resolution (already perfect to the coding precision). This is
    scale-free (invariant to rescaling X), never negative, and a dictionary that leaves
    variance unmodelled now pays for it in the SAME currency as the code it saved -- so curved
    beats flat ONLY when it genuinely reconstructs as well (see
    tests/test_dictionaries.py::test_matched_bits_fair_on_mismatched_geometry).
    """
    resid = as_math(resid)
    signal = as_math(signal)
    d = resid.shape[1]
    var_resid = float(np.mean(resid ** 2))
    sig_var = float(np.mean((signal - signal.mean(axis=0)) ** 2))
    delta2 = sig_var / float(2 ** (2 * Q_BITS))
    if delta2 <= 0.0 or var_resid <= delta2:
        return 0.0
    return 0.5 * d * float(np.log2(var_resid / delta2))


def _mse_r2(X: np.ndarray, X_hat: np.ndarray) -> tuple:
    X = as_math(X)
    X_hat = as_math(X_hat)
    resid = X - X_hat
    mse = float(np.mean(resid ** 2))
    denom = float(np.mean((X - X.mean(axis=0)) ** 2))
    r2 = 1.0 - mse / denom if denom > 1e-12 else 0.0
    return mse, r2


def _topk_rows(a: np.ndarray, k: int) -> np.ndarray:
    """Keep the top-`k` entries of each row (by value) and zero the rest."""
    a = as_math(a)
    if k >= a.shape[1]:
        return a
    out = np.zeros_like(a)
    idx = np.argpartition(-a, k - 1, axis=1)[:, :k]
    rows = np.arange(a.shape[0])[:, None]
    out[rows, idx] = a[rows, idx]
    return out


class _Adam:
    """Minimal Adam optimizer over a dict of numpy arrays (pure numpy, deterministic)."""

    def __init__(self, params: dict, lr: float = 0.02, b1: float = 0.9, b2: float = 0.999):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, 1e-8
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict) -> None:
        self.t += 1
        for k in params:
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            mhat = self.m[k] / (1 - self.b1 ** self.t)
            vhat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


# --------------------------------------------------------------------------- #
# Scalar TopK SAE
# --------------------------------------------------------------------------- #
class TopKSAE:
    """Scalar Top-K sparse autoencoder (the flat / scalar control dictionary).

    `width` latent atoms, `k` active per sample. Encoder `ReLU(W_enc(x - b_dec) + b_enc)`
    then a per-sample Top-K mask; decoder `z @ W_dec + b_dec` with UNIT-NORM decoder atoms
    (rows of `W_dec`). Trained full-batch with Adam on TRAIN rows only; a dead-feature guard
    resamples atoms that never activate onto high-residual examples (the aux role of BatchTopK
    / the standard SAE dead-latent fix). Pure numpy; no torch.
    """

    def __init__(self, width: int, k: int, seed: int, n_steps: int = 1200,
                 lr: float = 0.03, resample_every: int = 150):
        self.width = int(width)
        self.k = int(k)
        self.seed = int(seed)
        self.n_steps = int(n_steps)
        self.lr = float(lr)
        self.resample_every = int(resample_every)
        self.W_enc = self.b_enc = self.W_dec = self.b_dec = None

    def _normalize_dec(self) -> None:
        norms = np.linalg.norm(self.W_dec, axis=1, keepdims=True)
        self.W_dec /= np.maximum(norms, 1e-8)

    def fit(self, X_tr: np.ndarray) -> "TopKSAE":
        rng = rng_for(self.seed)
        X = as_math(X_tr)
        n, d = X.shape
        self.b_dec = X.mean(axis=0)
        H = X - self.b_dec
        scale = float(np.sqrt(np.mean(H ** 2)) + 1e-8)
        self.W_dec = rng.standard_normal((self.width, d))
        self._normalize_dec()
        self.W_enc = (self.W_dec.T / scale).copy()        # tied-ish init
        self.b_enc = np.zeros(self.width)
        opt = _Adam({"W_enc": self.W_enc, "b_enc": self.b_enc, "W_dec": self.W_dec}, lr=self.lr)
        params = {"W_enc": self.W_enc, "b_enc": self.b_enc, "W_dec": self.W_dec}
        c = 2.0 / (n * d)
        for step in range(self.n_steps):
            pre = H @ params["W_enc"] + params["b_enc"]
            a = np.maximum(pre, 0.0)
            z = _topk_rows(a, self.k)
            mask = z != 0
            recon = z @ params["W_dec"]
            err = recon - H
            d_recon = c * err
            g_W_dec = z.T @ d_recon
            d_z = d_recon @ params["W_dec"].T
            d_pre = d_z * mask * (pre > 0)
            g_W_enc = H.T @ d_pre
            g_b_enc = d_pre.sum(axis=0)
            opt.step(params, {"W_enc": g_W_enc, "b_enc": g_b_enc, "W_dec": g_W_dec})
            self.W_enc, self.b_enc, self.W_dec = params["W_enc"], params["b_enc"], params["W_dec"]
            self._normalize_dec()
            if self.resample_every and (step + 1) % self.resample_every == 0 and step < self.n_steps - self.resample_every:
                self._resample_dead(H, params, rng)
        return self

    def _resample_dead(self, H: np.ndarray, params: dict, rng) -> None:
        z = _topk_rows(np.maximum(H @ params["W_enc"] + params["b_enc"], 0.0), self.k)
        dead = np.where((z != 0).sum(axis=0) == 0)[0]
        if dead.size == 0:
            return
        resid = H - z @ params["W_dec"]
        energy = np.linalg.norm(resid, axis=1)
        energy = energy / (energy.sum() + 1e-12)
        for j in dead:
            i = int(rng.choice(H.shape[0], p=energy))
            v = resid[i]
            nv = v / (np.linalg.norm(v) + 1e-8)
            params["W_dec"][j] = nv
            params["W_enc"][:, j] = nv

    def encode(self, X: np.ndarray) -> np.ndarray:
        H = as_math(X) - self.b_dec
        a = np.maximum(H @ self.W_enc + self.b_enc, 0.0)
        return _topk_rows(a, self.k)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return as_math(codes) @ self.W_dec + self.b_dec

    def n_bits(self, X: np.ndarray) -> float:
        """Description length (bits per sample): index + quantized-value + residual."""
        X = as_math(X)
        codes = self.encode(X)
        X_hat = self.decode(codes)
        k_eff = float((codes != 0).sum()) / X.shape[0]
        idx_bits = k_eff * float(np.log2(max(self.width, 2)))
        val_bits = k_eff * Q_BITS
        return idx_bits + val_bits + _residual_bits_per_sample(X - X_hat, X)


# --------------------------------------------------------------------------- #
# Euclidean BSF block (group Top-K)
# --------------------------------------------------------------------------- #
class EuclideanBlock:
    """Block-sparse Euclidean dictionary (BSF-style): `n_groups` blocks of width `b`,
    with group Top-K keeping the `l0` most energetic blocks per sample.

    Same train-only Adam fit and unit-norm decoder atoms as `TopKSAE`, but sparsity is at
    the *group* level (a whole b-dim block is on or off). This is the flat-but-structured
    control between the scalar SAE and the curved blocks.
    """

    def __init__(self, n_groups: int, b: int, l0: int, seed: int, n_steps: int = 1200,
                 lr: float = 0.03):
        self.n_groups = int(n_groups)
        self.b = int(b)
        self.l0 = int(l0)
        self.seed = int(seed)
        self.n_steps = int(n_steps)
        self.lr = float(lr)
        self.width = self.n_groups * self.b
        self.W_enc = self.b_enc = self.W_dec = self.b_dec = None

    def _normalize_dec(self) -> None:
        norms = np.linalg.norm(self.W_dec, axis=1, keepdims=True)
        self.W_dec /= np.maximum(norms, 1e-8)

    def _group_topk(self, a: np.ndarray) -> np.ndarray:
        n = a.shape[0]
        g = a.reshape(n, self.n_groups, self.b)
        energy = np.linalg.norm(g, axis=2)                 # (n, n_groups)
        if self.l0 >= self.n_groups:
            keep = np.ones_like(energy, dtype=bool)
        else:
            idx = np.argpartition(-energy, self.l0 - 1, axis=1)[:, :self.l0]
            keep = np.zeros_like(energy, dtype=bool)
            keep[np.arange(n)[:, None], idx] = True
        return (g * keep[:, :, None]).reshape(n, self.width)

    def fit(self, X_tr: np.ndarray) -> "EuclideanBlock":
        rng = rng_for(self.seed)
        X = as_math(X_tr)
        n, d = X.shape
        self.b_dec = X.mean(axis=0)
        H = X - self.b_dec
        scale = float(np.sqrt(np.mean(H ** 2)) + 1e-8)
        self.W_dec = rng.standard_normal((self.width, d))
        self._normalize_dec()
        self.W_enc = (self.W_dec.T / scale).copy()
        self.b_enc = np.zeros(self.width)
        params = {"W_enc": self.W_enc, "b_enc": self.b_enc, "W_dec": self.W_dec}
        opt = _Adam(params, lr=self.lr)
        c = 2.0 / (n * d)
        for _ in range(self.n_steps):
            pre = H @ params["W_enc"] + params["b_enc"]
            z = self._group_topk(pre)                      # linear blocks (sign kept)
            mask = z != 0
            err = z @ params["W_dec"] - H
            d_recon = c * err
            g_W_dec = z.T @ d_recon
            d_pre = (d_recon @ params["W_dec"].T) * mask
            g_W_enc = H.T @ d_pre
            g_b_enc = d_pre.sum(axis=0)
            opt.step(params, {"W_enc": g_W_enc, "b_enc": g_b_enc, "W_dec": g_W_dec})
            self.W_enc, self.b_enc, self.W_dec = params["W_enc"], params["b_enc"], params["W_dec"]
            self._normalize_dec()
        return self

    def encode(self, X: np.ndarray) -> np.ndarray:
        pre = (as_math(X) - self.b_dec) @ self.W_enc + self.b_enc
        return self._group_topk(pre)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return as_math(codes) @ self.W_dec + self.b_dec

    def n_bits(self, X: np.ndarray) -> float:
        X = as_math(X)
        codes = self.encode(X)
        X_hat = self.decode(codes)
        active_groups = (np.linalg.norm(codes.reshape(X.shape[0], self.n_groups, self.b), axis=2) != 0)
        g_eff = float(active_groups.sum()) / X.shape[0]
        idx_bits = g_eff * float(np.log2(max(self.n_groups, 2)))
        val_bits = g_eff * self.b * Q_BITS
        return idx_bits + val_bits + _residual_bits_per_sample(X - X_hat, X)


# --------------------------------------------------------------------------- #
# Curved blocks: fixed unit-circle / unit-torus geometry (mostly fitted)
# --------------------------------------------------------------------------- #
class CircularBlock:
    """Fixed S^1 read-out: `n_groups` circular factors peeled off the residual in turn.

    For each group we take the top-2 principal plane of the current residual, read the
    angle there, SNAP to the unit circle (code = [cos theta, sin theta] -- radius is
    discarded, that is the fixed geometry), and FIT a least-squares decoder [cos, sin] -> R
    for that group before peeling it off. No SGD: subspaces come from SVD, decoders from
    lstsq. Train-only fit. Code layout is (N, 2*n_groups); `recover_circular_angle` on each
    [cos, sin] pair gives that group's angle.
    """

    def __init__(self, n_groups: int, seed: int):
        self.n_groups = int(n_groups)
        self.seed = int(seed)
        self.U = []      # list of (d, 2) encoder subspaces
        self.D = []      # list of (2, d) decoders
        self.b_dec = None

    def fit(self, X_tr: np.ndarray) -> "CircularBlock":
        X = as_math(X_tr)
        self.b_dec = X.mean(axis=0)
        R = X - self.b_dec
        self.U, self.D = [], []
        for _ in range(self.n_groups):
            _, _, Vt = np.linalg.svd(R, full_matrices=False)
            U = Vt[:2].T                                   # (d, 2)
            theta = np.arctan2(R @ U[:, 1], R @ U[:, 0])
            C = np.stack([np.cos(theta), np.sin(theta)], axis=1)
            D, *_ = np.linalg.lstsq(C, R, rcond=None)      # (2, d)
            self.U.append(U)
            self.D.append(D)
            R = R - C @ D
        return self

    def _angles(self, X: np.ndarray) -> list:
        R = as_math(X) - self.b_dec
        codes = []
        for U, D in zip(self.U, self.D):
            theta = np.arctan2(R @ U[:, 1], R @ U[:, 0])
            C = np.stack([np.cos(theta), np.sin(theta)], axis=1)
            codes.append(C)
            R = R - C @ D
        return codes

    def encode(self, X: np.ndarray) -> np.ndarray:
        return np.concatenate(self._angles(X), axis=1)     # (N, 2*n_groups)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        codes = as_math(codes)
        out = np.broadcast_to(self.b_dec, (codes.shape[0], self.b_dec.shape[0])).copy()
        for g, D in enumerate(self.D):
            out = out + codes[:, 2 * g:2 * g + 2] @ D
        return out

    def angles(self, X: np.ndarray) -> np.ndarray:
        """Per-group recovered angles, shape (N, n_groups)."""
        return np.stack([recover_circular_angle(C) for C in self._angles(X)], axis=1)

    def n_bits(self, X: np.ndarray) -> float:
        X = as_math(X)
        X_hat = self.decode(self.encode(X))
        val_bits = self.n_groups * 1 * Q_BITS              # one angle per circle (intrinsic dim 1)
        return val_bits + _residual_bits_per_sample(X - X_hat, X)


class TorusBlock:
    """Fixed T^2 read-out: `n_groups` torus factors, each two coupled angles.

    Per group: take the top-4 principal subspace of the residual, run the unsupervised
    `isa_torus_factor` to split it into two independent circle planes, read both angles,
    snap each to the unit circle, and FIT a least-squares decoder
    [cos t1, sin t1, cos t2, sin t2] -> R before peeling. Mostly fitted (SVD + ISA + lstsq),
    not trained. Code layout (N, 4*n_groups).
    """

    def __init__(self, n_groups: int, seed: int):
        self.n_groups = int(n_groups)
        self.seed = int(seed)
        self.U = []       # (d, 4) subspaces
        self.iso = []     # isa transforms
        self.D = []       # (4, d) decoders
        self.b_dec = None

    def fit(self, X_tr: np.ndarray) -> "TorusBlock":
        X = as_math(X_tr)
        self.b_dec = X.mean(axis=0)
        R = X - self.b_dec
        self.U, self.iso, self.D = [], [], []
        for g in range(self.n_groups):
            _, _, Vt = np.linalg.svd(R, full_matrices=False)
            U = Vt[:4].T
            z4 = R @ U
            transform = _isa_fit(z4, self.seed + g)
            t1, t2 = _isa_apply(transform, z4)
            C = np.stack([np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2)], axis=1)
            D, *_ = np.linalg.lstsq(C, R, rcond=None)
            self.U.append(U)
            self.iso.append(transform)
            self.D.append(D)
            R = R - C @ D
        return self

    def _codes(self, X: np.ndarray) -> list:
        R = as_math(X) - self.b_dec
        out = []
        for U, transform, D in zip(self.U, self.iso, self.D):
            t1, t2 = _isa_apply(transform, R @ U)
            C = np.stack([np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2)], axis=1)
            out.append(C)
            R = R - C @ D
        return out

    def encode(self, X: np.ndarray) -> np.ndarray:
        return np.concatenate(self._codes(X), axis=1)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        codes = as_math(codes)
        out = np.broadcast_to(self.b_dec, (codes.shape[0], self.b_dec.shape[0])).copy()
        for g, D in enumerate(self.D):
            out = out + codes[:, 4 * g:4 * g + 4] @ D
        return out

    def angles(self, X: np.ndarray) -> np.ndarray:
        """Per-group torus angles, shape (N, n_groups, 2)."""
        cs = self._codes(X)
        return np.stack([np.stack([recover_circular_angle(C[:, :2]),
                                   recover_circular_angle(C[:, 2:])], axis=1) for C in cs], axis=1)

    def n_bits(self, X: np.ndarray) -> float:
        X = as_math(X)
        X_hat = self.decode(self.encode(X))
        val_bits = self.n_groups * 2 * Q_BITS              # two angles per torus
        return val_bits + _residual_bits_per_sample(X - X_hat, X)


# --------------------------------------------------------------------------- #
# Matched-description-length comparison (never equal width)
# --------------------------------------------------------------------------- #
def matched_bits(models: list, X_tr: np.ndarray, X_te: np.ndarray, target) -> dict:
    """Fit each dictionary on TRAIN and compare them at equal DESCRIPTION LENGTH, not width.

    `models` is a list of already-constructed dictionaries (each with
    fit/encode/decode/n_bits). `target` is a duck-typed TargetSpec read only for its
    `.isometry` and `.level` attributes (we do NOT import data.targets). Returns a table

        {"rows": [ {name, bits, mse, r2, n_atoms, width, isometry, level}, ... ],
         "isometry": ..., "level": ...}

    where `bits` is the per-sample description length (index + quantized-value + residual)
    and `n_atoms` is the mean number of active atoms per test sample. The comparison axis is
    `bits`: a scalar SAE must spend more atoms/bits than a curved block to reach the same
    distortion on data whose true geometry matches the block.
    """
    isometry = getattr(target, "isometry", "none")
    level = getattr(target, "level", "residue")
    X_tr = as_math(X_tr)
    X_te = as_math(X_te)
    rows = []
    for mdl in models:
        mdl.fit(X_tr)                                       # train-only
        codes = mdl.encode(X_te)
        X_hat = mdl.decode(codes)
        mse, r2 = _mse_r2(X_te, X_hat)
        n_atoms = float((as_math(codes) != 0).sum()) / X_te.shape[0]
        rows.append({
            "name": type(mdl).__name__,
            "bits": float(mdl.n_bits(X_te)),
            "mse": mse,
            "r2": r2,
            "n_atoms": n_atoms,
            "width": int(getattr(mdl, "width", codes.shape[1])),
            "isometry": isometry,
            "level": level,
        })
    return {"rows": rows, "isometry": isometry, "level": level}


# --------------------------------------------------------------------------- #
# M5: identity-up-to-isometry FRONTIER (not reconstruction/FVU)
#
# WHY this exists (reviewer C, R6 / plan_1 §2 M5 and §3.1-A): `matched_bits` above compares
# dictionaries on RECONSTRUCTION (mse/r2) at ONE matched-bits point from ONE SAE fit. The C1
# claim is IDENTITY-up-to-isometry: did the code recover *the* physical angle up to the O(2)
# (circle) / product-O(2) (torus) gauge? A single under-resourced/under-trained SAE "fragments
# an angle into arcs" partly BECAUSE it is under-trained, so a one-point MSE comparison invites
# "you measured reconstruction, not identity." The honest control is a rate-distortion FRONTIER:
# sweep the SAE over (width, k) AND >=5 seeds, give it its best shot, and read the IDENTITY score
# (`metrics.circular_corr_up_to_isometry_split` / `metrics.toroidal_corr_split`) as a function of
# the code bits already defined by `n_bits`. The geometry-matched block should reach high identity
# at LOW bits and Pareto-dominate the SAE frontier -- the comparison is now fair (the SAE is given
# its best shot) and the axis is identity, never FVU.
# --------------------------------------------------------------------------- #
def recover_coordinate_from_codes(codes_tr: np.ndarray, codes_te: np.ndarray,
                                  n_angles: int = 1, seed: int = 0) -> tuple:
    """Fair, UNIFORM recovery of a circular (`n_angles=1`) or toroidal (`n_angles=2`) coordinate
    from ANY dictionary's code matrix, fit TRAIN-only and applied to TEST.

    This is the identity-axis analogue of what `CircularBlock`/`TorusBlock` do internally, applied
    to WHATEVER code a family emits so every family is read the same way (no family gets a privileged
    read-out). We recover the angle from the CODE itself (the scalar features), NOT from the decoded
    reconstruction: reading it from `decode(...)` would smuggle reconstruction quality back in and
    re-measure FVU through the back door -- the C1 question is whether the *code* carries the angle.

    - circle: project the (train-centred) codes onto their top-2 PCA plane (components fit on TRAIN),
      read `atan2(y1, y0)`. For a `CircularBlock` whose code already IS `[cos, sin]` this is the
      identity up to a harmless 2-D rotation, which the O(2) gauge in the identity metric absorbs.
    - torus: project onto the top-4 PCA subspace (fit on TRAIN), then the unsupervised
      `isa_torus_factor` transform (also fit on TRAIN) splits it into two circle planes -> two angles.

    Returns `(hat_tr, hat_te)`: for a circle each is `(N,)` radians; for a torus each is `(N, 2)`.
    Feed these straight into `circular_corr_up_to_isometry_split` / `toroidal_corr_split` (which
    themselves fit the gauge on TRAIN and score on TEST), so the whole pipeline is leakage-safe.
    """
    Ctr = as_math(codes_tr)
    Cte = as_math(codes_te)
    dim = 2 * int(n_angles)
    if Ctr.shape[1] < dim:
        raise ValueError(f"recover_coordinate_from_codes: need >= {dim} code columns, got {Ctr.shape[1]}")
    mu = Ctr.mean(axis=0)
    Ctr0 = Ctr - mu
    Cte0 = Cte - mu
    _, _, Vt = np.linalg.svd(Ctr0, full_matrices=False)      # PCA basis from TRAIN codes only
    comps = Vt[:dim].T                                        # (width, dim)
    Ytr = Ctr0 @ comps
    Yte = Cte0 @ comps
    if n_angles == 1:
        htr = np.arctan2(Ytr[:, 1], Ytr[:, 0])
        hte = np.arctan2(Yte[:, 1], Yte[:, 0])
        return htr, hte
    transform = _isa_fit(Ytr, int(seed))                     # torus factorization fit on TRAIN
    t1_tr, t2_tr = _isa_apply(transform, Ytr)
    t1_te, t2_te = _isa_apply(transform, Yte)
    return np.stack([t1_tr, t2_tr], axis=1), np.stack([t1_te, t2_te], axis=1)


def identity_frontier(X_tr: np.ndarray, X_te: np.ndarray, truth_tr: np.ndarray,
                      truth_te: np.ndarray, families: list, seeds, kind: str = "circle") -> dict:
    """Rate-distortion-style IDENTITY frontier: identity-up-to-isometry vs code bits, per family.

    For each dictionary family, each grid point, and each of `seeds` (>=5 recommended), fit the
    model on TRAIN, recover the coordinate from its codes (`recover_coordinate_from_codes`, TRAIN-
    only), score IDENTITY on the held-out split (`circular_corr_up_to_isometry_split` for a circle,
    `toroidal_corr_split` for a torus -- NEVER mse/r2), and record the per-sample description length
    `n_bits`. Report, per point, the mean and a CONSERVATIVE mean-minus-2SD identity margin across
    seeds (the deliverable is a frontier, not one point).

    `families`: list of dicts `{"name": str, "points": [...], "make": fn(point, seed) -> model,
      "recover"?: fn(model, X_tr, X_te, seed) -> (hat_tr, hat_te)}`.
      `point` is an opaque per-family grid key (e.g. `(width, k)` for a `TopKSAE`, `n_groups` for a
      block); `make` constructs a fresh, unfitted model for that point and seed. The optional
      `recover` lets a family read out its coordinate its OWN (native) way -- e.g. `CircularBlock`/
      `TorusBlock` emit angles directly via `.angles(...)`, which is their intended decoder and is
      their best shot; when absent the generic `recover_coordinate_from_codes` (code-space PCA, the
      SAE's best shot since it has no native angle) is used. Giving each family its best read-out is
      the fair comparison the frontier is for -- not a privilege, the block IS designed to emit an
      angle and the SAE is not.
    `kind`: "circle" (1 angle) or "torus" (2 angles); picks the identity metric and read-out dim.
    `truth_tr`, `truth_te`: planted ground-truth angle(s) -- `(N,)` for a circle, `(N, 2)` for a torus.

    Returns `{"kind", "seeds", "families": [{"name", "points": [row, ...]}]}` with each row
    `{"point", "bits_mean", "bits_sd", "identity_mean", "identity_sd", "identity_lo" (=mean-2SD),
      "n_seeds", "identity_seeds", "bits_seeds"}`, points sorted by `bits_mean` (ascending) so the
    list reads left-to-right as a frontier.
    """
    X_tr = as_math(X_tr)
    X_te = as_math(X_te)
    seeds = list(seeds)
    n_angles = 1 if kind == "circle" else 2
    truth_tr_m = as_math(truth_tr)
    truth_te_m = as_math(truth_te)
    out_families = []
    for fam in families:
        recover = fam.get("recover")
        rows = []
        for point in fam["points"]:
            ids, bits = [], []
            for sd in seeds:
                model = fam["make"](point, sd)
                model.fit(X_tr)
                if recover is not None:
                    hat_tr, hat_te = recover(model, X_tr, X_te, sd)
                else:
                    codes_tr = model.encode(X_tr)
                    codes_te = model.encode(X_te)
                    hat_tr, hat_te = recover_coordinate_from_codes(codes_tr, codes_te, n_angles, sd)
                if kind == "circle":
                    score = circular_corr_up_to_isometry_split(truth_tr_m, hat_tr,
                                                               truth_te_m, hat_te)
                else:
                    score = toroidal_corr_split(truth_tr_m, hat_tr, truth_te_m, hat_te)
                ids.append(float(score))
                bits.append(float(model.n_bits(X_te)))
            ids_a = np.array(ids, dtype=float)
            bits_a = np.array(bits, dtype=float)
            id_mean = float(ids_a.mean())
            id_sd = float(ids_a.std(ddof=1)) if ids_a.size > 1 else 0.0
            rows.append({
                "point": point,
                "bits_mean": float(bits_a.mean()),
                "bits_sd": float(bits_a.std(ddof=1)) if bits_a.size > 1 else 0.0,
                "identity_mean": id_mean,
                "identity_sd": id_sd,
                "identity_lo": id_mean - 2.0 * id_sd,        # conservative mean-2SD margin
                "n_seeds": int(ids_a.size),
                "identity_seeds": ids.copy(),
                "bits_seeds": bits.copy(),
            })
        rows.sort(key=lambda r: r["bits_mean"])
        out_families.append({"name": fam["name"], "points": rows})
    return {"kind": kind, "seeds": seeds, "families": out_families}


def _family(frontier: dict, name: str) -> dict:
    for fam in frontier["families"]:
        if fam["name"] == name:
            return fam
    raise KeyError(f"family {name!r} not in frontier")


def frontier_dominance(frontier: dict, block_name: str, sae_name: str) -> dict:
    """Does the geometry-matched block Pareto-DOMINATE the SAE on the identity-vs-bits frontier?

    This encodes the honest C1 invariant. The block is summarized at its CHEAPEST point (lowest
    `bits_mean`), scored CONSERVATIVELY by `identity_lo` (= mean-2SD). The SAE is given its BEST
    shot: its most OPTIMISTIC identity (`identity_mean`) over the WHOLE (width, k) x seed grid.
    The block dominates iff NO SAE grid point reaches the block's conservative identity with bits
    no greater than the block's -- i.e. the SAE can only match the geometry-matched code's identity
    by spending STRICTLY MORE description-length bits (it is off to the lower-left of the frontier).

    Returns a summary dict:
      block_bits, block_identity_mean, block_identity_lo,
      sae_best_identity_mean (over the whole grid, with its bits),
      sae_matched_best_mean (best identity_mean among SAE points with bits <= block_bits; None if
        no SAE point is that cheap -- the usual case, the block being far cheaper),
      violating_points (SAE rows that reach identity_mean >= block_identity_lo at bits <= block_bits),
      dominates (bool: violating_points is empty).
    """
    block = min(_family(frontier, block_name)["points"], key=lambda r: r["bits_mean"])
    sae_points = _family(frontier, sae_name)["points"]
    block_bits = block["bits_mean"]
    block_lo = block["identity_lo"]
    best = max(sae_points, key=lambda r: r["identity_mean"])
    matched = [r for r in sae_points if r["bits_mean"] <= block_bits + 1e-9]
    matched_best = max((r["identity_mean"] for r in matched), default=None)
    violating = [r for r in sae_points
                 if r["identity_mean"] >= block_lo - 1e-9 and r["bits_mean"] <= block_bits + 1e-9]
    return {
        "block_bits": block_bits,
        "block_identity_mean": block["identity_mean"],
        "block_identity_lo": block_lo,
        "sae_best_identity_mean": best["identity_mean"],
        "sae_best_identity_bits": best["bits_mean"],
        "sae_matched_best_mean": matched_best,
        "violating_points": violating,
        "dominates": len(violating) == 0,
    }


# --------------------------------------------------------------------------- #
# Unsupervised torus factorization (G0b) — independent-subspace style
# --------------------------------------------------------------------------- #
def _isa_fit(code4d: np.ndarray, seed: int, n_restarts: int = 4, passes: int = 6,
             grid: int = 24) -> dict:
    """Fit a torus factorization of a 4-D code: PCA-whiten, then rotate in SO(4) so that
    each of the two 2-D planes is a constant-radius circle.

    The objective var(r_A^2) + var(r_B^2) is exactly zero on a clean 2-torus (each factor
    has unit radius), so minimizing it recovers the two circle planes. Optimized by Givens
    coordinate descent with several seeded random restarts (independent-subspace / minimal
    total-correlation flavour). Returns the transform to apply to new 4-D codes.
    """
    z = as_math(code4d)
    mu = z.mean(axis=0)
    zc = z - mu
    cov = np.cov(zc, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 1e-9)
    whiten = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
    w = zc @ whiten                                         # (N, 4), ~identity covariance

    def obj(y):
        ra2 = y[:, 0] ** 2 + y[:, 1] ** 2
        rb2 = y[:, 2] ** 2 + y[:, 3] ** 2
        return float(np.var(ra2) + np.var(rb2))

    def givens(i, j, ang):
        G = np.eye(4)
        c, s = np.cos(ang), np.sin(ang)
        G[i, i] = c; G[j, j] = c; G[i, j] = -s; G[j, i] = s
        return G

    rng = rng_for(seed)
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    angles_grid = np.linspace(0, np.pi, grid, endpoint=False)
    best_R, best_J = np.eye(4), np.inf
    for r in range(n_restarts):
        R = np.eye(4) if r == 0 else np.linalg.qr(rng.standard_normal((4, 4)))[0]
        J = obj(w @ R.T)
        for _ in range(passes):
            for (i, j) in pairs:
                best_a, best_local = 0.0, obj(w @ R.T)
                for a in angles_grid:
                    Rc = givens(i, j, a) @ R
                    cand = obj(w @ Rc.T)
                    if cand < best_local:
                        best_local, best_a = cand, a
                if best_a != 0.0:
                    R = givens(i, j, best_a) @ R
            newJ = obj(w @ R.T)
            if newJ >= J - 1e-10:
                J = newJ
                break
            J = newJ
        if J < best_J:
            best_J, best_R = J, R
    return {"mu": mu, "whiten": whiten, "R": best_R}


def _isa_apply(transform: dict, code4d: np.ndarray) -> tuple:
    y = ((as_math(code4d) - transform["mu"]) @ transform["whiten"]) @ transform["R"].T
    t1 = np.arctan2(y[:, 1], y[:, 0])
    t2 = np.arctan2(y[:, 3], y[:, 2])
    return t1, t2


def isa_torus_factor(code4d: np.ndarray, seed: int) -> tuple:
    """Unsupervised torus factorization (G0b): recover two angles (theta1, theta2) from a
    4-D code that embeds a 2-torus under an unknown rotation.

    Independent-subspace style: PCA-whiten then rotate in SO(4) to make each 2-D plane a
    constant-radius circle (see `_isa_fit`). Returns the two angle arrays; they are defined
    up to a per-circle O(2) isometry and a swap of the two factors (compare with
    `metrics.toroidal_corr`). Beats raw PCA when the two factors share a radius, where the
    PCA basis inside the torus subspace is degenerate/arbitrary.
    """
    transform = _isa_fit(as_math(code4d), int(seed))
    return _isa_apply(transform, as_math(code4d))
