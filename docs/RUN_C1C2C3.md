# RUN_C1C2C3.md — weights-time runbook for the causal triad

The re-centered thesis (see `../All-atom.../docs/research-plan/plan_1_critique_and_revision.md §3`):
the paper stands on **C1 identity up to isometry → C2 causal wrap-around → C3 trust axis /
confidently-wrong**. The layer-depth law (Δℓ) is a *within-architecture supporting* analysis, not
the headline. This runbook is the ordered, gated procedure to run once real weights land. Shared
setup (freeze split, cache, boundary facts, numerics) is in `RUN.md §1,§3` — not repeated here.

**Prime directive — cheapest-first, de-risk the most-likely death first.** C1 and the
*correlational* half of C3 are probe-only (no steering, no GPU budget). The *causal* halves (C2 and
C3's double dissociation) all hang off the **G2 persistence gate**, which the plan calls the most
likely death — so test G2 *before* spending any steering budget. Every claim has a pre-registered
NO-GO that **converts to a weaker-but-true result**; a clean NO-GO with plumbing green is the honest
minimum-publishable paper.

Freeze every threshold below in the pre-registration BEFORE the first real fit.

### Implementation status — what is wired TODAY vs what you must build (read first)
The re-centering landed in the **primitives and the plan**, not yet in the **drivers**. Before
weights, close the gaps marked ⚠ so the GO/NO-GO logic is tested on synthetic planted signals first.
- **C1 identity** — ✅ wired. `circular_corr_up_to_isometry_split`/`toroidal_corr_split` drive the
  probe engine and the dictionary identity frontier (`identity_frontier`/`frontier_dominance`,
  exercised by `experiments/dict_frontier`). ⚠ `eg-probe-atlas` currently emits only the
  localization heatmap — add the explicit "identity beats null by ≥0.15" GO verdict line to its report.
- **C2 wrap-around** — ⚠ primitives only. `wrap_closure` and `betti` are unit-tested but have **no
  caller**; `eg-wraparound` is an honest GATED stub (needs steering + weights). Build a synthetic
  planted-loop harness that feeds a known closed loop through `wrap_closure` and a known T² through
  `betti` BEFORE weights, so a wiring/topology bug surfaces on CPU, not at GPU time.
- **C3 truth ⟂ confidence** — ⚠ **NOT assembled by any verb.** `principal_angles`/
  `principal_angles_random_null`/`delong_ci` have zero non-test callers; `trust_residual` is called
  only by the pre-re-centering `experiments/mpu0_truth_vs_confidence`, which uses a 0.15 threshold
  (not a significance test) and plain `auroc` (not `delong_ci`). `eg-truthconf` as written runs the
  **demoted Δℓ leg**, not the C3 triad. Two things must be built: (a) a `eg-truthconf` (or new verb)
  that assembles principal-angle-vs-both-nulls + trust-residual + the confidently-wrong ROC on a
  synthetic plant; (b) the **paired/correlated DeLong test** for two ROCs on the same cases — only
  the single-ROC `delong_ci` exists, and comparing two overlapping single-ROC CIs is the wrong,
  underpowered test for the money claim at ~45–55 cases.
- **Δℓ depth law** — ✅ fully wired (`eg-sweep`, ext-smoke), but demoted to within-arch support.

---

## Step 0 — preconditions (no weights)
```bash
eg-smoke && python -m pytest -q          # plumbing gate: must be green on CPU, no weights
```
Then confirm the `# TODO(weights)` boundary facts for each adapter you will use (`RUN.md §3`); none
may gate a result until confirmed. Critical auto-reject check for C1: **the ESM3 structure track is
OFF** (else dihedral decode is trivial).

## Step 1 — freeze split + power + cache  (`RUN.md §1 a–b`)
```bash
eg-freeze-splits --config configs/freeze_splits_dihedrals.yaml   # record content_sha256
eg-cache        --config configs/cache_esm3_dihedrals.yaml       # ESM3 seq-only (+ Boltz-2 if used)
```
**Power gate (freeze time):** the confidently-wrong slice must hold **≥ ~45–55 test cases**
(`cw_slice_counts.test_powered`). Tsuboyama's dense within-domain mutational saturation is the best
source. If underpowered → C3's ROC is Track-B; pre-register that the paper reports the correlational
separation + the limitation, not the DeLong ROC.

The cache binds the frozen split hash; every analysis verb hard-stops unless the cache was built
under that split (M1). Keep the structure track off for the ESM3 truth legs; use exogenous truth
only (φ/ψ from the deposited structure for ESM3-seq-only; Tsuboyama ΔG). For structure models,
restrict structure-derived truths to the **model-is-wrong** slice (predicted ≠ deposited) or relabel
them "decodability," never "physical truth" (review R2).

---

## Step 2 — C1 IDENTITY up to isometry  (probe-only; the foundation)
```bash
eg-probe-atlas --config configs/probe_atlas_dihedrals.yaml   # per-layer identity + localization
eg-dict        --config configs/dict_dihedrals.yaml          # SAE vs curved block on the identity frontier
```
- **Estimand:** held-out `circular_corr_up_to_isometry_split` (φ) / `toroidal_corr_split` (φ,ψ) — the
  coordinate *inside* the block matched to the physical one up to O(2)/product-O(2) gauge. **Report
  identity, never FVU.**
- **Dictionary comparison (M5):** `identity_frontier` across (width,k)×≥5 seeds, mean−2SD; the curved
  block must **Pareto-dominate** the SAE on identity-per-bit (`frontier_dominance`). Honest framing:
  a resourced SAE may nearly match identity but only by spending more bits — claim rate-distortion
  dominance, not "an SAE can't carry an angle."
- **GO gate (G-identity):** identity beats **nuisance AND random-init AND scalar by ≥ 0.15**
  (`ProbeResult.go`), curve not greyed (localized, `peak_prominence` ok). Torus realized topology:
  Betti connectivity (1,2,1) on a basin-structured T².
- **NO-GO →** if no block recovers the coordinate above the margin, the project has no headline;
  stop and report the negative. C1 is the load-bearing claim.

## Step 3 — C3 TRUTH ⟂ CONFIDENCE, correlational half  (probe-only; the money figure)
```bash
eg-truthconf --config configs/truthconf_dihedrals.yaml       # principal angles + trust residual + ROC
```
Needs `U_truth` (Step 2) and `U_conf` (predicts held-out pLDDT / structure-token entropy). Produces:
1. **Principal angle** `U_truth` vs `U_conf`, tested against the random-null **and** the
   two-heads-on-one-latent null (both must be cleared — the second guards against "any two heads look
   orthogonal").
2. **Confidence-matched-pair separation:** on inputs matched for the model's confidence, the truth
   coordinate still separates typical vs atypical physics.
3. **Confidently-wrong ROC (Fig 3, the hook):** the **trust residual** (confidence not explained by
   the truth coordinate) flags confidently-wrong cases with **higher AUROC than the confidence head
   alone** — DeLong CI, cluster bootstrap. This is the slice powered at Step 1.
- The model's OWN score is `self_score_trivial` (localizer only, never a reported number); the
  reported confidence leg is external/borrowed (review R3) — enforced in code.
- **GO:** principal angle clears both nulls; trust-residual AUROC > confidence-head AUROC with the CI
  excluding 0 (DeLong). **NO-GO →** report the separation without the ROC claim (Track-B / underpowered).

This half needs **no steering** — it is publishable on its own if the causal gate (G2) fails.

---

## Step 4 — G2 PERSISTENCE  (the causal gate; test BEFORE any steering budget)
```bash
eg-persistence --config configs/persistence.yaml            # mid-layer edit survival ratio
```
Inject a mid-layer edit along `U_truth`; measure whether it survives to the output (survival ratio
vs a matched-random edit, monotone in edit magnitude α, above the collapse threshold, on
validity-passing structures only).
- **GO (G2):** survival ratio clears its pre-registered threshold (|z|>2, monotone, non-collapsing).
  This **unlocks the entire steering budget** (Steps 5–6).
- **NO-GO → CONVERT, don't kill:** this *is* the publishable commitment/persistence negative. The
  causal claims (C2, C3's double dissociation) are then reported as "structurally impossible under
  commitment," and the paper leans on **C1 + C3-correlational + the negative**. Skip Steps 5–6.

## Step 5 — C2 WRAP-AROUND causal dose-response  (gated on G2)
```bash
eg-wraparound --config configs/wraparound.yaml              # closed-loop steer; metrics.wrap_closure
```
Steer the recovered coordinate through α ∈ [0, 2π]; measure the output dihedral.
- **GO gate (G4):** the output **follows the coordinate and closes at 2π** above the matched-random
  band (`wrap_closure` residual small), on validity-passing structures; a scalar-direction steer and
  a matched-random steer are the baselines (Table 2). **Fig 2** = output dihedral vs steering angle
  tracing the closed loop.
- **NO-GO →** report the **decodable-but-not-cyclically-used** negative; **C1 stands alone** as
  identity + the C3 separation. (If closure is achieved only by off-manifold / collapse-filter-
  failing structures, that is also a NO-GO.)

## Step 6 — C3 causal double dissociation  (gated on G2; completes the hook)
Steer `U_truth` and `U_conf` independently; fill the 2×2 (standardized effect grid, cluster-bootstrap
CIs, interaction test): steering truth moves the physics output but **not** the confidence head;
steering confidence moves the confidence head but **not** the physics output (off-diagonal ≈ 0).
- **GO:** off-diagonal effects ≈ 0 with CIs excluding the on-diagonal magnitude. Combined with Step 3
  this is the full C3 "truth is causally dissociable from deployed confidence" claim.
- **NO-GO →** fall back to the Step-3 correlational separation.

---

## Step 7 — supporting depth law (within-architecture) + assembly
```bash
eg-sweep --config configs/sweep_dihedrals.yaml              # per-model Δℓ + atlas; NOT a cross-arch number
eg-atlas-table --config configs/sweep_dihedrals.yaml        # tidy tables + figures
```
Δℓ is reported **per model** (commitment-onset depth*, both legs from the same stack), with
cross-model read as **sign consistency**, min_clusters=120 power gate, and the equal-depth null as
the type-I control. It supports, it does not carry. If even the within-architecture law is not clean
→ appendix atlas.

**Multiplicity:** Holm on the pre-registered confirmatory family (identity GO, C3 ROC, the Δℓ cells);
BH-FDR q=0.05 on the exploratory atlas. Every reported number is `trained − random-init` and must beat
the leakage probe (`docs/datasets.md` auto-reject traps).

---

## GO/NO-GO decision tree (summary)

```
Step 0 plumbing green ─┬─ no → fix; do not run weights
                       └─ yes
Step 2 C1 identity ≥0.15 ─┬─ no → NO headline; report negative. STOP.
                          └─ yes → C1 ✓ (foundation)
Step 3 C3 correlational ──── GO → trust-residual ROC ✓ (or Track-B separation if underpowered)
Step 4 G2 persistence ─┬─ NO-GO → publish C1 + C3-correlational + the COMMITMENT negative. Done.
                       └─ GO → steering unlocked
Step 5 C2 wrap-around ─┬─ NO-GO → decodable-but-not-cyclically-used; C1 + C3 stand.
                       └─ GO → C2 ✓ (Fig 2 closed loop)
Step 6 C3 double-dissociation ─ GO → full C3 causal hook ✓ (Fig 3)
Step 7 Δℓ depth law (within-arch) → supporting figure; appendix if unclean.
```

Headline paper if C1 ✓ + C3 ✓ (+ C2 ✓): *physical truth is recovered as an identifiable gauge-free
coordinate, the model causally uses it (closes at 2π), and the trust axis read off it flags the
model's confidently-wrong outputs better than its own confidence head.* Every branch above it is a
real, honest paper too.
