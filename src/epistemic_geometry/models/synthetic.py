"""models.synthetic — the weight-free adapter that backs all CI.

`SyntheticAdapter` manufactures per-layer single (and optional pair) activations on toy inputs so
that the whole pipeline (cache -> probes -> dictionaries -> truth-vs-confidence -> controls) can be
exercised deterministically on CPU with no weights. It plants, with the same conventions used in
`experiments/phase0_synthetic` and `experiments/mpu0_truth_vs_confidence`:

  * a TRUTH signal — a torus (two circular angles a, b) living in a fixed orthonormal 4-D subspace
    of the d_single activation space — whose linear/circular decodability **peaks at `truth_layer`**;
  * an independent SCORE signal — a scalar latent in a fifth, orthogonal direction — whose
    decodability **peaks at a different `score_layer`**, and which `extract_scores` returns as the
    model's self-reported score `c` (a confidence-like value in [0, 1]).

Because the truth and score directions are orthonormal, the two signals do not interfere, and
per-layer decodability is a strictly increasing function of each signal's per-layer *gain*. The
gain is a Gaussian bump centred on the target layer, so the decodability peak lands exactly on
`truth_layer` / `score_layer` by construction. Determinism: everything is drawn from
`rng_for(seed, inputs)`; two runs on identical inputs are bit-identical.
"""
from __future__ import annotations

import zlib

import numpy as np

from epistemic_geometry.util import MATH, STORE, as_math, rng_for

from .base import ModelAdapter, RunOutput, TokenMap

__all__ = ["SyntheticAdapter"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class SyntheticAdapter(ModelAdapter):
    """Planted-signal adapter. See the module docstring for the geometry.

    Parameters
    ----------
    n_layers : int           number of probe-able layers (two instances may differ — cross-model test)
    d_single : int           residue representation width (>= 5: 4 truth dims + 1 score dim)
    truth_layer : int        layer at which the planted truth (torus) is most decodable
    score_layer : int        layer at which the planted score is most decodable (must differ)
    d_pair : int | None      if set (>= 2), also plant a decodable pair signal of this width
    seed : int               master seed; all randomness derives from it (no global RNG)
    noise : float            isotropic per-layer activation noise std (fp32)
    truth_amp, score_amp : float   peak signal amplitudes
    bump_width : float       Gaussian-bump width (in layers) of the per-layer gain
    score_truth_coupling : float   in [0, 1]; 0 = score independent of truth (default),
                             >0 couples the score latent to truth typicality (mpu0 rho knob)
    name : str               provenance string
    """

    is_activation_probed = True
    forward_protocol = "full_visible"

    def __init__(
        self,
        n_layers: int,
        d_single: int,
        truth_layer: int,
        score_layer: int,
        d_pair: int | None = None,
        seed: int = 0,
        noise: float = 0.4,
        truth_amp: float = 1.5,
        score_amp: float = 1.5,
        bump_width: float = 0.9,
        score_truth_coupling: float = 0.0,
        name: str = "synthetic",
    ) -> None:
        if n_layers < 2:
            raise ValueError("n_layers must be >= 2")
        if d_single < 5:
            raise ValueError("d_single must be >= 5 (4 truth dims + 1 score dim)")
        if not (0 <= truth_layer < n_layers) or not (0 <= score_layer < n_layers):
            raise ValueError("truth_layer and score_layer must be in [0, n_layers)")
        # truth_layer == score_layer is ALLOWED: the truth and score directions are orthonormal,
        # so the two signals do not interfere even when planted to peak at the same layer. This is
        # exactly the EQUAL-DEPTH null the depth-sign calibration needs (delta_ell should be ~0 and
        # NOT significant when truth and the confidence signal commit at the same depth).
        if d_pair is not None and d_pair < 2:
            raise ValueError("d_pair must be None or >= 2")
        if not (0.0 <= score_truth_coupling <= 1.0):
            raise ValueError("score_truth_coupling must be in [0, 1]")

        self.name = name
        self.n_layers = int(n_layers)
        self.d_single = int(d_single)
        self.d_pair = None if d_pair is None else int(d_pair)
        self.truth_layer = int(truth_layer)
        self.score_layer = int(score_layer)
        self.seed = int(seed)
        self.noise = float(noise)
        self.truth_amp = float(truth_amp)
        self.score_amp = float(score_amp)
        self.bump_width = float(bump_width)
        self.score_truth_coupling = float(score_truth_coupling)

        # Fixed, seed-derived geometry: an orthonormal basis whose first 4 columns are the torus
        # (truth) subspace and whose 5th column is the (orthogonal) score direction.
        geo = rng_for(self.seed * 7919 + 1)
        q, _ = np.linalg.qr(geo.standard_normal((self.d_single, 5)))
        self._A_truth = as_math(q[:, :4])  # (d_single, 4): [cos a, sin a, cos b, sin b] directions
        self._v_score = as_math(q[:, 4])  # (d_single,)

        if self.d_pair is not None:
            qp, _ = np.linalg.qr(geo.standard_normal((self.d_pair, 2)))
            self._v_pair = as_math(qp[:, 0])  # (d_pair,) pair-signal direction
        else:
            self._v_pair = None

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _gain(self, layer: int, center: int) -> float:
        """Gaussian bump in layer index, peak 1.0 at `center` (strictly decreasing away from it)."""
        return float(np.exp(-0.5 * ((layer - center) / self.bump_width) ** 2))

    @staticmethod
    def _parse_inputs(inputs) -> tuple[int, list[tuple[str, int]]]:
        """Return (n_tokens, [(chain_id, length), ...]) from a toy input.

        Accepts an int (token count, single chain), a sequence string (single chain), a list of
        sequence strings (one chain each: A, B, C, …), or a dict with 'n_tokens'/'sequence'/
        'sequences'.
        """
        if isinstance(inputs, bool):  # guard: bool is an int subclass
            raise TypeError("inputs must not be a bool")
        if isinstance(inputs, (int, np.integer)):
            n = int(inputs)
            return n, [("A", n)]
        if isinstance(inputs, str):
            return len(inputs), [("A", len(inputs))]
        if isinstance(inputs, (list, tuple)) and all(isinstance(s, str) for s in inputs):
            chains = [(chr(ord("A") + i), len(s)) for i, s in enumerate(inputs)]
            return sum(len(s) for s in inputs), chains
        if isinstance(inputs, dict):
            if "n_tokens" in inputs:
                n = int(inputs["n_tokens"])
                return n, [("A", n)]
            if "sequence" in inputs:
                s = str(inputs["sequence"])
                return len(s), [("A", len(s))]
            if "sequences" in inputs:
                return SyntheticAdapter._parse_inputs(list(inputs["sequences"]))
        raise ValueError(
            "SyntheticAdapter.run expects an int token count, a sequence string, a list of sequence "
            f"strings, or a dict with 'n_tokens'/'sequence'/'sequences'; got {type(inputs).__name__}"
        )

    def _derive_seed(self, inputs, n: int, chains: list[tuple[str, int]]) -> int:
        """A seed that is stable for a given (master seed, input content) — determinism across calls."""
        material = f"{self.seed}|{n}|{chains}".encode()
        crc = zlib.crc32(material) & 0xFFFFFFFF
        return ((self.seed & 0xFFFFFFFF) * 2654435761 + crc) & 0x7FFFFFFFFFFFFFFF

    def _token_map(self, n: int, chains: list[tuple[str, int]]) -> TokenMap:
        chain_id: list[str] = []
        auth_resi: list[int] = []
        for cid, length in chains:
            chain_id.extend([cid] * length)
            auth_resi.extend(range(1, length + 1))
        return TokenMap(
            chain_id=chain_id,
            auth_resi=auth_resi,
            insertion_code=[""] * n,
            is_ligand=[False] * n,
            is_modified=[False] * n,
            token_index=list(range(n)),
        )

    # ------------------------------------------------------------------ #
    # ModelAdapter interface
    # ------------------------------------------------------------------ #
    def run(self, inputs) -> RunOutput:
        n, chains = self._parse_inputs(inputs)
        rng = rng_for(self._derive_seed(inputs, n, chains))

        # planted truth: a torus (two independent angles)
        a = rng.uniform(0.0, 2.0 * np.pi, n)
        b = rng.uniform(0.0, 2.0 * np.pi, n)
        z = np.stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b)], axis=1)  # (n, 4)

        # planted score latent: independent by default; optionally coupled to truth "typicality"
        eps = rng.standard_normal(n)
        if self.score_truth_coupling > 0.0:
            typ = 0.5 * (1.0 + np.cos(a))  # canonical near a=0, atypical near a=pi (mpu0 convention)
            typ = (typ - typ.mean()) / (typ.std() + 1e-9)
            rho = self.score_truth_coupling
            s_latent = rho * typ + np.sqrt(1.0 - rho**2) * eps
        else:
            s_latent = eps
        s_latent = (s_latent - s_latent.mean()) / (s_latent.std() + 1e-9)

        truth_dirs = z @ self._A_truth.T  # (n, d_single), unit-amplitude torus signal
        score_dir = s_latent[:, None] * self._v_score[None, :]  # (n, d_single), rank-1 score signal

        single: dict[int, np.ndarray] = {}
        for l in range(self.n_layers):
            gt = self._gain(l, self.truth_layer) * self.truth_amp
            gs = self._gain(l, self.score_layer) * self.score_amp
            noise = self.noise * rng.standard_normal((n, self.d_single))
            x = gt * truth_dirs + gs * score_dir + noise
            single[l] = x.astype(STORE)  # fp16 storage (fp32 math happens in hook_single)

        # the model's self-reported score c (confidence-like, monotone in the latent, in [0, 1])
        c = _sigmoid(1.2 * s_latent).astype(MATH)

        # optional pair representation
        pair = None
        pair_index = None
        if self.d_pair is not None and n >= 2:
            i_idx = np.arange(n - 1)
            j_idx = i_idx + 1
            pair_index = np.stack([i_idx, j_idx], axis=1)
            q_ij = np.cos(a[i_idx] - a[j_idx])  # a decodable per-pair scalar (relative orientation)
            pair_dir = q_ij[:, None] * self._v_pair[None, :]  # (n_pairs, d_pair)
            pair = {}
            for l in range(self.n_layers):
                gp = self._gain(l, self.truth_layer) * self.truth_amp
                noise = self.noise * rng.standard_normal((n - 1, self.d_pair))
                pair[l] = (gp * pair_dir + noise).astype(STORE)

        tokens = self._token_map(n, chains)
        return RunOutput(
            model=self.name,
            n_tokens=n,
            forward_protocol=self.forward_protocol,
            tokens=tokens,
            single=single,
            pair=pair,
            pair_index=pair_index,
            scores={"synth_score": c},
            truth={"theta": a, "theta1": a, "theta2": b, "score_latent": s_latent.astype(MATH)},
        )

    def extract_scores(self, out: RunOutput) -> dict[str, np.ndarray]:
        return dict(out.scores)

    def token_map(self, out: RunOutput) -> TokenMap:
        if out.tokens is None:
            raise ValueError("RunOutput carries no token map")
        return out.tokens

    def hook_single(self, out: RunOutput, layers: list[int]) -> dict[int, np.ndarray]:
        if out.single is None:
            raise ValueError("RunOutput carries no single activations")
        return self._as_fp32_layers(out.single, list(layers))

    def hook_pair(self, out: RunOutput, layers: list[int]) -> dict[int, np.ndarray] | None:
        if self.d_pair is None or out.pair is None:
            return None
        return self._as_fp32_layers(out.pair, list(layers))
