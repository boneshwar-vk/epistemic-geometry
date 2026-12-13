"""controls: the baselines, nulls, leakage detectors and lints a GO decision must clear.

Nothing here is reported as a result on its own -- these are the straw men every probe/atlas GO is
measured against (interfaces.md §8). A GO threshold is always "beat the NuisanceBaseline AND a
random-init control by >= 0.15" (wired into ``probes.ProbeResult`` / ``localization_atlas``).

Contents
--------
- ``NuisanceBaseline``      decode the target from nuisance covariates ONLY (position / fractional
                            depth, train-membership / cluster, model self-confidence, length,
                            MSA-depth / N_eff); if a probe barely beats this it is decoding nuisance.
- ``random_init_adapter``   same architecture, reinitialised weights; for ``SyntheticAdapter`` a
                            label-free (signal-destroyed) variant whose activations carry no task.
- ``LeakageProbe``          predicts split membership / cutoff era FROM the target -- a positive
                            read means the target itself leaks the split.
- ``ValidityFilter``        3-leg structural validity gate (typicality + pLDDT/pTM + clash/refold);
                            the ProteinMPNN-refold leg is a stub that raises ``NotImplementedError``.
- ``cluster_bootstrap``     cluster-resampling bootstrap CI (blocks = clusters, not rows).
- ``correct``               Holm or Benjamini-Hochberg multiple-comparison correction.
- ``assert_no_score_as_split_or_covariate`` / ``assert_category_not_model_output`` -- the M-H1
                            global lints: a model score may never be a split / covariate / nuisance,
                            and a category must come from annotation, never a model output.

Pure numpy (+ pandas for meta); no torch. All math float64 via ``as_math``; every stochastic
routine takes a ``seed`` used through ``rng_for``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from epistemic_geometry.metrics import auroc
from epistemic_geometry.probes import CircularProbe, ConfidenceProbe, RidgeProbe
from epistemic_geometry.util import MATH, as_math, rng_for

__all__ = [
    "NuisanceBaseline",
    "random_init_adapter",
    "LeakageProbe",
    "ValidityFilter",
    "cluster_bootstrap",
    "correct",
    "assert_no_score_as_split_or_covariate",
    "assert_category_not_model_output",
    "BootstrapCI",
]

# Field-name tokens that mark a MODEL SCORE (kept consistent with data.splits._MODEL_SCORE_NAMES).
# A model score may never be a split axis, a covariate/nuisance, or a facet/category (M-H1).
_MODEL_SCORE_TOKENS = ("plddt", "ptm", "iptm", "pae", "ipsae", "affinity",
                       "struct_entropy", "entropy")


def _is_model_score_field(name: str) -> bool:
    n = str(name).lower()
    return n.startswith("score__") or n in _MODEL_SCORE_TOKENS


# --------------------------------------------------------------------------- #
# NuisanceBaseline
# --------------------------------------------------------------------------- #
# Numeric meta columns that are legitimate NUISANCE covariates (never the physical truth).
_NUISANCE_NUMERIC = ("token_index", "auth_resi", "position", "length", "chain_length",
                     "n_eff", "neff", "msa_depth", "seq_len", "frac_depth")


class NuisanceBaseline:
    """Decode the target from NUISANCE covariates only -- the floor a real probe must clear.

    The design is built from meta columns that are not the physical truth: residue position and
    fractional position within its chain, chain length, recorded MSA depth / N_eff, the model's own
    self-confidence (``score__*`` columns), and cluster membership (one-hot of ``cluster_id``,
    categories fixed on TRAIN). It then fits the SAME isometry-appropriate read-out a probe uses
    (R^2 for real/monotone, the SPLIT circular/toroidal identity for S^1/T^2), on TRAIN, and scores
    TEST. If a probe over activations only ties this, the activations added nothing beyond nuisance.

    ``exclude`` names meta columns to keep OUT of the design (e.g. a model-score TARGET's own column,
    so the baseline cannot trivially predict the target from itself).
    """

    def __init__(self, isometry: str = "none", alpha: float = 1.0,
                 exclude: tuple = (), use_confidence: bool = True):
        self.isometry = isometry
        self.alpha = float(alpha)
        self.exclude = set(exclude)
        self.use_confidence = bool(use_confidence)
        self._inner = None
        self._num_cols: list[str] = []
        self._score_cols: list[str] = []
        self._clusters: list | None = None

    # -- design construction (schema fixed on TRAIN) -- #
    def _position_and_frac(self, meta):
        pos_col = "token_index" if "token_index" in meta.columns else (
            "auth_resi" if "auth_resi" in meta.columns else None)
        n = len(meta)
        if pos_col is None:
            return None, None, None
        pos = _coerce(meta[pos_col], n)
        # fractional position within chain + chain length
        if "chain_id" in meta.columns:
            frac = np.zeros(n, dtype=MATH)
            length = np.zeros(n, dtype=MATH)
            chains = meta["chain_id"].to_numpy()
            for c in np.unique(chains):
                m = chains == c
                p = pos[m]
                lo, hi = float(np.min(p)), float(np.max(p))
                frac[m] = (p - lo) / (hi - lo) if hi > lo else 0.0
                length[m] = float(m.sum())
        else:
            frac = (pos - pos.min()) / (pos.max() - pos.min()) if pos.max() > pos.min() else np.zeros(n)
            length = np.full(n, float(n), dtype=MATH)
        return pos, frac, length

    def _build_design(self, meta, fit: bool) -> np.ndarray:
        n = len(meta)
        feats: list[np.ndarray] = []
        pos, frac, length = self._position_and_frac(meta)
        if pos is not None:
            feats.append(pos)
            feats.append(frac)
            feats.append(length)
        if fit:
            self._num_cols = [c for c in _NUISANCE_NUMERIC
                              if c in meta.columns and c not in self.exclude
                              and c not in ("token_index", "auth_resi")]
            self._score_cols = ([c for c in meta.columns
                                 if str(c).startswith("score__") and c not in self.exclude]
                                if self.use_confidence else [])
            self._clusters = (sorted(map(str, meta["cluster_id"].dropna().unique()))
                              if "cluster_id" in meta.columns else None)
        for c in self._num_cols:
            feats.append(_coerce(meta[c], n))
        for c in self._score_cols:
            feats.append(_coerce(meta[c], n))
        if self._clusters:
            cvals = meta["cluster_id"].astype(str).to_numpy() if "cluster_id" in meta.columns \
                else np.array([""] * n)
            for cl in self._clusters:
                feats.append((cvals == cl).astype(MATH))
        if not feats:
            raise ValueError("NuisanceBaseline: no nuisance covariates found in meta "
                             "(need position / cluster_id / length / n_eff / a score__ column).")
        return np.column_stack(feats)

    def fit(self, meta_tr, y_tr, seed: int = 0) -> "NuisanceBaseline":
        D = self._build_design(meta_tr, fit=True)
        self._inner = _readout_for(self.isometry, self.alpha)
        self._inner.fit(D, as_math(y_tr), seed=seed)
        return self

    def score(self, meta_te, y_te) -> float:
        D = self._build_design(meta_te, fit=False)
        return float(self._inner.score(D, as_math(y_te)))

    def predict(self, meta):
        return self._inner.predict(self._build_design(meta, fit=False))


def _coerce(series, n) -> np.ndarray:
    import pandas as pd
    return pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=MATH)


def _readout_for(isometry: str, alpha: float):
    if isometry in ("circle", "torus"):
        return CircularProbe(isometry=isometry, alpha=alpha)
    if isometry == "monotone":
        return ConfidenceProbe(alpha=alpha)
    return RidgeProbe(alpha=alpha)


# --------------------------------------------------------------------------- #
# random_init_adapter
# --------------------------------------------------------------------------- #
def random_init_adapter(adapter):
    """Return an adapter of the SAME architecture with reinitialised weights (interfaces.md §8).

    For ``SyntheticAdapter`` this is a label-free / signal-destroyed variant: identical geometry and
    layer count, but the planted truth and score amplitudes are zeroed and the random projection is
    re-seeded, so its activations carry NO decodable task signal -- a probe on them hits chance,
    exactly as it would on a reinitialised (untrained) real model. Real adapters would reinitialise
    their torch weights here (lazily); that path is not exercised in the weight-free core, so any
    non-synthetic adapter raises ``NotImplementedError``.
    """
    # duck-type a SyntheticAdapter without importing torch-free weight dependencies eagerly
    if all(hasattr(adapter, a) for a in ("n_layers", "d_single", "truth_layer", "score_layer",
                                         "truth_amp", "score_amp", "bump_width", "noise", "seed")):
        from epistemic_geometry.models.synthetic import SyntheticAdapter
        return SyntheticAdapter(
            n_layers=adapter.n_layers,
            d_single=adapter.d_single,
            truth_layer=adapter.truth_layer,
            score_layer=adapter.score_layer,
            d_pair=getattr(adapter, "d_pair", None),
            seed=adapter.seed + 977,            # reinitialise the random projection
            noise=adapter.noise,
            truth_amp=0.0,                      # weights carry no planted truth signal...
            score_amp=0.0,                      # ...nor any planted score signal
            bump_width=adapter.bump_width,
            name=getattr(adapter, "name", "synthetic") + "_randinit",
        )
    raise NotImplementedError(
        "random_init_adapter: reinitialising weights is only implemented for the weight-free "
        "SyntheticAdapter. A real adapter must reinitialise its own (torch) weights lazily inside "
        "this hook; that path is intentionally absent from the numpy-only core."
    )


# --------------------------------------------------------------------------- #
# LeakageProbe
# --------------------------------------------------------------------------- #
class LeakageProbe:
    """Predict split membership / cutoff era FROM the target (interfaces.md §8).

    If a probe can predict whether a row is in test (or post-cutoff) from the TARGET value alone,
    the target leaks the split and any held-out claim is compromised. ``fit(y_tr, m_tr, seed)``
    regresses a binary membership ``m`` on polynomial features of ``y`` (ridge); ``score(y_te,
    m_te)`` returns the held-out AUROC. AUROC ~ 0.5 means no leakage; >> 0.5 means the target is
    predictive of the split (it "fires").
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self._mu = self._sd = self._w = self._b = None

    @staticmethod
    def _feats(y: np.ndarray) -> np.ndarray:
        y = as_math(y)
        if y.ndim == 1:
            y = y[:, None]
        return np.concatenate([y, y ** 2], axis=1)

    def fit(self, y_tr: np.ndarray, m_tr: np.ndarray, seed: int = 0) -> "LeakageProbe":
        rng_for(seed)
        F = self._feats(y_tr)
        m = as_math(m_tr).ravel()
        self._mu = F.mean(axis=0)
        sd = F.std(axis=0)
        self._sd = np.where(sd < 1e-9, 1.0, sd)
        Fs = (F - self._mu) / self._sd
        self._b = float(m.mean())
        d = Fs.shape[1]
        self._w = np.linalg.solve(Fs.T @ Fs + self.alpha * np.eye(d), Fs.T @ (m - self._b))
        return self

    def predict(self, y: np.ndarray) -> np.ndarray:
        Fs = (self._feats(y) - self._mu) / self._sd
        return Fs @ self._w + self._b

    def score(self, y_te: np.ndarray, m_te: np.ndarray) -> float:
        """Held-out AUROC of predicting membership from the target (0.5 == no leakage)."""
        return float(auroc(self.predict(y_te), as_math(m_te).ravel().astype(int)))

    def leakage_auroc(self, y: np.ndarray, membership: np.ndarray, seed: int = 0) -> float:
        """Convenience: internal 50/50 split, fit on one half, AUROC on the other."""
        y = as_math(y)
        m = as_math(membership).ravel()
        rng = rng_for(seed)
        idx = rng.permutation(len(m))
        h = len(m) // 2
        tr, te = idx[:h], idx[h:]
        self.fit(y[tr], m[tr], seed=seed)
        return self.score(y[te], m[te])


# --------------------------------------------------------------------------- #
# ValidityFilter (3-leg; refold leg is a stub)
# --------------------------------------------------------------------------- #
class ValidityFilter:
    """Three-leg structural-validity gate for a generated / recovered structure.

    Legs:
      1. ``typicality`` -- is a test embedding typical of the TRAIN distribution? (regularized
         Mahalanobis distance in a train-whitened space; flagged typical below a TRAIN-derived
         cutoff). Catches out-of-distribution points a probe should not be trusted on.
      2. ``confidence_ok`` -- the model's own pLDDT / pTM clear their thresholds.
      3. ``refold_ok`` -- clash check + ProteinMPNN inverse-folding / re-fold consistency. This
         requires ProteinMPNN (+ a folding model) and is a STUB: it raises ``NotImplementedError``.

    ``valid`` combines legs 1 and 2; it will NOT silently skip leg 3 -- call ``refold_ok`` and it
    raises, so a caller cannot mistake a 2-leg pass for the full 3-leg validity gate.
    """

    def __init__(self, plddt_threshold: float = 70.0, ptm_threshold: float = 0.5,
                 typicality_quantile: float = 0.99, ridge: float = 1e-3):
        self.plddt_threshold = float(plddt_threshold)
        self.ptm_threshold = float(ptm_threshold)
        self.typicality_quantile = float(typicality_quantile)
        self.ridge = float(ridge)
        self._mu = self._whiten = None
        self._cutoff = None

    def fit_typicality(self, X_tr: np.ndarray) -> "ValidityFilter":
        X = as_math(X_tr)
        self._mu = X.mean(axis=0)
        Xc = X - self._mu
        cov = np.cov(Xc, rowvar=False)
        cov = np.atleast_2d(cov) + self.ridge * np.eye(X.shape[1])
        evals, evecs = np.linalg.eigh(cov)
        evals = np.maximum(evals, 1e-12)
        self._whiten = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
        d_tr = np.linalg.norm(Xc @ self._whiten, axis=1)
        self._cutoff = float(np.quantile(d_tr, self.typicality_quantile))
        return self

    def typicality(self, X_te: np.ndarray) -> np.ndarray:
        """Boolean mask: test points typical of the train distribution (leg 1). Fit first."""
        if self._whiten is None:
            raise RuntimeError("ValidityFilter.typicality: call fit_typicality(X_tr) first.")
        d = np.linalg.norm((as_math(X_te) - self._mu) @ self._whiten, axis=1)
        return d <= self._cutoff

    def confidence_ok(self, plddt=None, ptm=None) -> np.ndarray:
        """Boolean mask: the model's own confidence clears pLDDT / pTM thresholds (leg 2)."""
        ok = None
        for arr, thr in ((plddt, self.plddt_threshold), (ptm, self.ptm_threshold)):
            if arr is None:
                continue
            a = as_math(arr).ravel() >= thr
            ok = a if ok is None else (ok & a)
        if ok is None:
            raise ValueError("confidence_ok: pass at least one of plddt / ptm.")
        return ok

    def refold_ok(self, *args, **kwargs):
        """Leg 3 (clash + ProteinMPNN refold consistency) -- STUB, raises ``NotImplementedError``."""
        raise NotImplementedError(
            "ValidityFilter.refold_ok: the clash-check + ProteinMPNN inverse-folding / re-fold "
            "consistency leg requires ProteinMPNN and a folding model, which are not installed in "
            "the weight-free core. Implement this leg before claiming full 3-leg structural validity."
        )

    def valid(self, X_te: np.ndarray, plddt=None, ptm=None) -> np.ndarray:
        """Legs 1 & 2 combined. Deliberately does NOT run leg 3 (refold), which raises if invoked."""
        mask = self.typicality(X_te)
        if plddt is not None or ptm is not None:
            mask = mask & self.confidence_ok(plddt=plddt, ptm=ptm)
        return mask


# --------------------------------------------------------------------------- #
# cluster_bootstrap
# --------------------------------------------------------------------------- #
@dataclass
class BootstrapCI:
    estimate: float
    lo: float
    hi: float
    se: float
    B: int

    def __iter__(self):
        return iter((self.lo, self.hi))


def cluster_bootstrap(fn, clusters, seed: int, B: int = 1000, alpha: float = 0.05) -> BootstrapCI:
    """Cluster-resampling bootstrap CI: resample whole CLUSTERS with replacement (not rows).

    ``clusters`` is a length-N array of cluster labels, one per sample. ``fn(idx)`` is a statistic
    that takes an array of sample indices and returns a scalar. Each of ``B`` replicates draws the
    same number of clusters with replacement and calls ``fn`` on the concatenated member indices;
    the CI is the central (1-alpha) percentile interval. Resampling clusters (not rows) keeps
    within-cluster correlation, so the CI is honest when rows in a cluster are not independent.
    Returns a ``BootstrapCI`` (iterates as ``(lo, hi)``).
    """
    clusters = np.asarray(clusters)
    n = len(clusters)
    uniq = np.unique(clusters)
    members = {c: np.nonzero(clusters == c)[0] for c in uniq}
    rng = rng_for(seed)
    estimate = float(fn(np.arange(n)))
    stats = np.empty(int(B), dtype=MATH)
    n_draw = len(uniq)
    for b in range(int(B)):
        drawn = rng.choice(uniq, size=n_draw, replace=True)
        idx = np.concatenate([members[c] for c in drawn])
        stats[b] = fn(idx)
    lo = float(np.quantile(stats, alpha / 2.0))
    hi = float(np.quantile(stats, 1.0 - alpha / 2.0))
    return BootstrapCI(estimate=estimate, lo=lo, hi=hi, se=float(stats.std(ddof=1)), B=int(B))


# --------------------------------------------------------------------------- #
# Multiple-comparison correction
# --------------------------------------------------------------------------- #
def correct(pvals, method: str = "holm") -> np.ndarray:
    """Adjust p-values for multiple comparisons. ``method`` is "holm" or "bh".

    Holm (step-down FWER): sort ascending; multiplier on the i-th smallest (1-based) is
    ``n - i + 1``; enforce monotone non-decreasing by a running max; clip to 1. BH (step-up FDR):
    ``q_(i) = p_(i) * n / i``; enforce monotone non-decreasing from the largest by a running min;
    clip to 1. Returns adjusted q-values in the INPUT order.
    """
    p = as_math(pvals).ravel()
    n = p.size
    if n == 0:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    out = np.empty(n, dtype=MATH)
    m = str(method).lower()
    if m == "holm":
        adj = (n - np.arange(n)) * ps           # (n - i + 1) for 1-based i -> (n - idx) for 0-based
        adj = np.maximum.accumulate(adj)        # step-down monotone non-decreasing
        out[order] = np.minimum(adj, 1.0)
    elif m == "bh":
        ranks = np.arange(1, n + 1)
        q = ps * n / ranks
        q = np.minimum.accumulate(q[::-1])[::-1]  # step-up monotone from the largest
        out[order] = np.minimum(q, 1.0)
    else:
        raise ValueError(f"correct: method must be 'holm' or 'bh', got {method!r}")
    return out


# --------------------------------------------------------------------------- #
# M-H1 lints
# --------------------------------------------------------------------------- #
def _collect(config: dict, keys) -> list:
    vals = []
    for k in keys:
        v = config.get(k)
        if v is None:
            continue
        if isinstance(v, (list, tuple, set)):
            vals.extend(list(v))
        else:
            vals.append(v)
    return vals


def assert_no_score_as_split_or_covariate(config: dict) -> None:
    """M-H1 lint: a model score may never be a split axis, a covariate, or a nuisance (interfaces.md
    §8). Scans split / cluster / time / covariate / nuisance fields of ``config`` and raises
    ``ValueError`` naming the first model-score field it finds. Returns None when clean.
    """
    split_axes = _collect(config, ("split", "split_field", "cluster_field", "cluster_fields",
                                   "date_field", "time_field", "group_field"))
    covariates = _collect(config, ("covariates", "covariate_fields", "nuisance", "nuisances",
                                   "nuisance_fields"))
    for role, name in ([("split axis", x) for x in split_axes]
                       + [("covariate/nuisance", x) for x in covariates]):
        if _is_model_score_field(name):
            raise ValueError(
                f"assert_no_score_as_split_or_covariate: model-score field {name!r} used as a "
                f"{role} -- a model score may never be a split, covariate, or nuisance (M-H1)."
            )


def assert_category_not_model_output(config: dict) -> None:
    """M-H1 lint: a category/facet must come from external annotation, never a model output
    (interfaces.md §8). Scans category / facet / stratum fields and raises ``ValueError`` on a
    model-score (model-output) field. Returns None when clean.
    """
    cats = _collect(config, ("categories", "category_fields", "facets", "facet_fields",
                             "strata", "stratify_by"))
    for name in cats:
        if _is_model_score_field(name):
            raise ValueError(
                f"assert_category_not_model_output: category/facet {name!r} is a model output -- "
                "categories come from annotation, never a model score (M-H1)."
            )
