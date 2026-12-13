# RUN_C1C2C3.md — weights-time runbook for the causal triad

The re-centered thesis (see `../All-atom.../docs/research-plan/plan_1_critique_and_revision.md §3`):
the paper stands on **C1 identity up to isometry · C2 causal wrap-around · C3 trust axis /
confidently-wrong**. The layer-depth law (Δℓ) is a *within-architecture supporting* analysis, not
the headline. This runbook is the ordered, gated procedure to run once real weights land. Shared
setup (freeze split, cache, boundary facts, numerics) is in `RUN.md §1,§3` — not repeated here.

**Novelty ranking (two-reviewer verdict — LEAD WITH C2).** By defensible novelty the load-bearing
order is **C2 (periodic causal closure) > C1 (gauge-free identity) > C3-correlational**. The
trust-residual-beats-confidence result (C3-correlational) is a *transfer* of a known LLM finding and
is the most scoopable leg; the genuine differentiators are (i) the truth axis is an **exogenous
physical continuous coordinate identifiable up to isometry** (a dihedral / ΔG), not a binary
correctness label or an SAE feature, and (ii) **continuous periodic-closure steering** in a
structure model (no prior art). Frame the paper around the *causal closure*, not the ROC. The
honest call: strong **workshop** paper on the correlational branch alone; **main-conference** only if
C2 closure + the C3 2×2 dissociation land on a real model (i.e. only if G2 persistence survives).

**Prime directive — cheapest-first, de-risk the most-likely death first.** C1 and the
*correlational* half of C3 are probe-only (no steering, no GPU budget). The *causal* halves (C2 and
C3's double dissociation) all hang off the **G2 persistence gate**, which the plan calls the most
likely death — so test G2 *before* spending any steering budget. Every claim has a pre-registered
NO-GO that **converts to a weaker-but-true result**; a clean NO-GO with plumbing green is the honest
minimum-publishable paper.

Freeze every threshold below in the pre-registration BEFORE the first real fit.

### Implementation status — what is wired TODAY vs what is weights-pending (read first)
The weight-free drivers and their adversarial GO/NO-GO self-tests are now BUILT and green; what
remains needs real activations + GPU.
- **C1 identity** — ✅ wired. `circular_corr_up_to_isometry_split`/`toroidal_corr_split` drive the
  probe engine and the dictionary identity frontier (`identity_frontier`/`frontier_dominance`,
  exercised by `experiments/dict_frontier`). ⚠ minor: `eg-probe-atlas` emits the localization heatmap
  but not yet an explicit "identity beats null by ≥0.15" GO verdict line in its report.
- **C2 wrap-around** — ✅ weight-free harness. `experiments/triad_smoke` plants a closing loop and an
  OUT-AND-BACK decoy and proves PATH closure (winding + `betti` on the *actual swept trajectory*)
  catches what the endpoint-only `wrap_closure` is fooled by. `eg-wraparound` remains an honest GATED
  stub for the real steering (needs weights + the `interventions` module); it must use path closure,
  not the endpoint gap.
- **C3 trust axis** — ✅ assembled + hardened. `truthconf.assemble_truth_vs_confidence` (and
  `eg-truthconf`'s C3 branch) run the full leg; `delong_test_paired` is the correct correlated-ROC
  test (covariance cross-term independently Monte-Carlo-verified). The assembler now: gates geometry
  on **held-out out-of-plane confidence predictivity** (point inside its own CI, overfit-robust), not
  a raw angle; **refuses non-exogenous labels** (a confidently-wrong label that is a function of the
  recovered angle is circular); compares the trust residual against a **fairly-oriented, full-range
  confidence baseline** and an **absolute AUROC(r) threshold**, not a slice-crippled baseline; and
  fits `c_hat` on a **K-harmonic** basis so a one-latent-read-nonlinearly confidence cannot masquerade
  as a second axis. `experiments/triad_smoke` asserts GO only for a genuine exogenous second axis and
  NO-GO for two-heads / non-exogenous-label / unrelated-label / well-calibrated.
- **Δℓ depth law** — ✅ fully wired (`eg-sweep`, ext-smoke), but demoted to within-arch support.
- **Weights-pending:** real activations through the adapters; G2 persistence; C2 real steering; the
  C3 2×2 causal dissociation; an exogenous confidently-wrong signal (predicted≠deposited φ/ψ or ΔG
  error) powered to ~45–55 cases; and a STRONG C3 baseline (a trained correctness/linear probe and
  model entropy, not only the confidence head).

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

## Step 3 — C3 TRUST AXIS, correlational half  (probe-only; config declares the C3 fields)
```bash
eg-truthconf --config configs/truthconf_c3.yaml   # C3 branch: set truth_col, confidence_col, atypical_col, layer
```
`truthconf.assemble_truth_vs_confidence` from `U_truth` (Step 2), a confidence scalar `c`
(held-out pLDDT / structure-token entropy), and an **exogenous** confidently-wrong signal. Two legs,
hardened against the two blockers two methods reviews found (estimand mismatch; tilted/circular
baseline):
1. **Geometry — held-out out-of-plane predictivity.** Freeze the truth plane and the confidence
   direction on TRAIN; take the confidence direction's component ORTHOGONAL to the truth plane and
   test on HELD-OUT TEST whether it still predicts confidence (`rho_perp`, bootstrap CI_lo > 0).
   Held-out + partial so a direction overfit to sampling noise cannot pass, and the point lies inside
   its own CI. Raw orthogonality is **not** evidence (random high-d subspaces are near-orthogonal);
   principal angles are descriptive only.
2. **Money — confidently-wrong ROC (the hook, but see the novelty note: lead with C2).** Three guards:
   (a) **EXOGENEITY** — the confidently-wrong label MUST be exogenous (predicted≠deposited φ/ψ, or
   held-out ΔG error), never a function of the recovered angle; the assembler refuses a label it can
   reconstruct from `θ̂` (else the trust residual, which lives in the truth basis, predicts it
   tautologically). (b) **FAIR BASELINE** — compare the trust residual against the *fairly-oriented,
   full-range* confidence (not the slice-crippled raw `c`, which can score below chance inside its own
   quantile), by the **paired correlated-ROC DeLong test** (`delong_test_paired`), cluster bootstrap.
   (c) **ABSOLUTE THRESHOLD** — require AUROC(r)'s DeLong CI lower bound above a pre-registered bar,
   so the claim is "good", not merely "better than a baseline". Also benchmark against a STRONG
   baseline: a trained correctness/linear probe and model entropy, not only the confidence head.
- The model's OWN score is `self_score_trivial` (localizer only, never reported); the confidence leg
  is external/borrowed (review R3) — enforced in code.
- **Gate:** `go_geometry AND go_money` (intersection-union: the two legs need no multiplicity
  correction between them). The money gate is a single CI-exclusion at the real (two-sided) α — pin
  `hi_conf_quantile`/`atypical_quantile` in the pre-registration. **NO-GO →** report the
  confidence-matched separation without the ROC claim (Track-B / underpowered).

This half needs **no steering** — publishable on its own if the causal gate (G2) fails, but it is the
most scoopable leg; the paper leads with C2.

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
- **GO gate (G4):** the output **follows the coordinate and traces a closed loop**. Test **PATH
  closure, not the endpoint gap** — the endpoint-only `wrap_closure` is fooled by an out-and-back
  (0→far→0) that is not a cycle. Require winding number ≈ 1 and a ring topology (`betti` on the
  *actual swept trajectory*, not a separately planted circle), above a matched-random band, on
  validity-passing structures; a scalar-direction steer and a matched-random steer are the baselines
  (Table 2). **Fig 2** = output dihedral vs steering angle tracing the closed loop. This is the
  load-bearing novelty — give it the main figure.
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

**Multiplicity:** enumerate the FULL confirmatory family and Holm it — C1 identity GO, the C3 money
ROC, the C3 geometry leg, C2 closure, and the Δℓ cells. The C3 geometry leg is a bootstrap CI, not a
p-value, so either convert it to a p-value or pre-register explicit α-spending for it; C3-internal
(geometry AND money) is an intersection-union test and needs no correction *between its two legs*.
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

Main-conference paper if **C2 ✓** (+ C1 ✓ + C3 ✓): *a protein foundation model stores physical truth
as an identifiable gauge-free coordinate (C1), **causally uses it** — steering it traces a closed loop
that returns at 2π (C2, the lead result and main figure) — and the trust axis read off it flags the
model's confidently-wrong outputs better than its own confidence, by the correct correlated-ROC test,
with an exogenous label and the two-heads-on-one-latent null ruling out "two views of one latent"
(C3).* Without C2 (if G2 persistence dies) the C3-correlational-only branch is a **strong workshop**
paper, not main-conference — it is a domain transfer of a known LLM result. Every branch is a real,
honest paper; only the top one clears the top venues.
