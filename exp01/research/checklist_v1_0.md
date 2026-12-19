# EXP-01 Pre-execution Checklist v1.0

> **Document status:** DRAFT_TO_LOCK
> **Experiment:** EXP-01 (Q-CAUSE program)
> **Config path:** `exp01/config/exp01_locked.yaml`
> **Config SHA-256:** `d6a0cf7df18d73ccaa7da9916710cdeb98a161dcb0934ad70edae070198cc7a7`
> **Checklist SHA-256:** `__OPEN_UNTIL_LOCK__`
> **Freeze date:** `__OPEN_UNTIL_LOCK__`
> **Multiple testing:** Bonferroni-adjusted percentile bootstrap, one-sided
>   at per-comparison level `1 - 0.01/3 = 0.996667`

---

## Header

```yaml
header:
  experiment_id: "EXP-01"
  version: "1.0-checklist-final-format"
  status: "DRAFT_TO_LOCK"
  config_path: "exp01/config/exp01_locked.yaml"
  config_sha256: "d6a0cf7df18d73ccaa7da9916710cdeb98a161dcb0934ad70edae070198cc7a7"
  checklist_sha256: "__OPEN_UNTIL_LOCK__"
  freeze_date: "__OPEN_UNTIL_LOCK__"
  multiple_testing: "bonferroni_percentile_one_sided_99.6667"
  signed_by:
    pi: "__OPEN_UNTIL_LOCK__"
    implementer: "__OPEN_UNTIL_LOCK__"
    reviewer: "__OPEN_UNTIL_LOCK__"
  gate_status_at_authoring:
    A: "PENDING"
    B: "PENDING"
    C: "PENDING"
    D: "PENDING"
    E: "PENDING"
```

Rule: Any __OPEN_*__ value means the checklist is not runnable.
run_03_*.py and run_04_*.py must refuse to start if any required
header field is open.

---

percentile_handling

```yaml
percentile_handling:
  method: "percentile_one_sided_lower"
  ci_level_per_comparison: 0.996667          # 1 - 0.01/3
  bootstrap_resamples: 5000
  tail_quantile_lower: 0.003333
  tail_quantile_upper: 0.996667
  tail_replicates_expected: "~16-17 of 5000"

  fwer_claim:
    type: "Bonferroni-adjusted percentile-bootstrap decision rule"
    is_formal_fwer_proof: false
    explanation: |
      Bonferroni FWER control requires marginally valid CIs at level 1-alpha/3.
      Percentile bootstrap at 0.333% tail does NOT, by itself, guarantee
      nominal coverage. It is used here as a pre-registered operational
      decision rule under a specific protocol. It is NOT claimed as a formal
      FWER proof.
    consequence: "Results reported with this caveat; no 'FWER < 0.01' claim"

  documented_caveats:
    - "Tail at 0.333% holds ~16-17 bootstrap replicates; operational but not coverage-proof"
    - "Near-symmetry of DeltaR2 bootstrap distributions is an EMPIRICAL CHECK, not assumed"
    - "Skewed distributions may produce CIs whose nominal coverage under- or over-covers"
    - "Pre-registered because it avoids post-hoc p-value derivation; not because it is a theorem"

  empirical_symmetry_check:
    required: true
    where: "summary_{arm}_N{N}.json"
    metrics:
      - "skewness(DeltaR2_b) per comparison"
      - "kurtosis(DeltaR2_b) per comparison"
      - "BC_lower vs percentile_lower gap (diagnostic, exploratory_only=true)"
      - "BCa_lower vs percentile_lower gap (diagnostic, exploratory_only=true)"
    interpretation_rule: |
      If |skew| > 0.5 OR |percentile_lower - BC_lower| > 0.05*|percentile_lower|,
      flag "distributional_caution" in summary. Flag does not alter classification;
      it informs interpretation.

  decision_rules:
    positive: "L_m := Q_{0.003333}(DeltaR2_b_m) > 0 for all m in {random_phi, zz_raw, symmetry_structure}, AND R2_phi (on 8 Delta, excl. 1.0) >= 0.50"
    strong_negative_and: "U_m := Q_{0.996667}(DeltaR2_b_m) < 0 for all m in the three comparisons"
    strong_negative_abs: "Q_{0.996667}(R2_phi_b) < 0.25 (independent; report SST alongside)"

  edge_cases:
    - condition: "bootstrap distribution empty or quantile fails (NaN)"
      action: "comparison marked ci_uncomputable"
      effect: "Positive impossible; Strong negative AND impossible -> Inconclusive"
    - condition: "replicates in tail < 10"
      action: "flag 'tail_underpowered_warning'"
      effect: "classification proceeds; warning logged"

  prohibited_alternatives:
    - "No BC, no BCa in the decision path"
    - "No bootstrap-fraction p-values"
    - "No symmetric percentile intervals (violates one-sided requirement)"
    - "No post-hoc switch to BC/BCa/p-value if percentile results are unfavorable"

  exploratory_sensitivity:
    label: "exploratory_only_not_decisional"
    methods: ["BC", "BCa_with_delta_jackknife"]
    reported_in: "summary_{arm}_N{N}.json -> exploratory_sensitivity block"
    use: "documentation only; NEVER part of success criterion"
```

---

C09_decision_logic

```yaml
C09_decision_logic:
  definitions:
    L_m: "Q_{0.003333}(DeltaR2_b_m)"
    U_m: "Q_{0.996667}(DeltaR2_b_m)"
    M_family: "{random_phi, zz_raw, symmetry_structure}"

  positive:
    condition: "forall m in M_family: L_m > 0  AND  R2_phi_primary >= 0.50"
    r2_primary_computed_on: "8 Delta values excluding Delta=1.0"

  strong_negative:
    condition_a_and: "forall m in M_family: U_m < 0"
    condition_b_abs: "Q_{0.996667}(R2_phi_b) < 0.25  [independent; report SST]"
    rule: "condition_a OR condition_b -> Strong negative"
    note: "Both conditions may fire; either suffices"

  inconclusive:
    condition: "Not Positive, and no Strong negative condition fires"

  invalid:
    condition: "gate_report invalid, or config_sha256 mismatch, or LOO folds missing, or heldout {2.25, 2.5} injected into loo_predictions"

  ci_uncomputable_effect:
    positive: "impossible if any comparison ci_uncomputable"
    strong_negative_and: "impossible if any comparison ci_uncomputable"
    strong_negative_abs: "still evaluable independently if R2_phi quantile computable"
    default: "Inconclusive"

  no_bc_bca_in_path: true
  no_pvalue_derivation: true
```

---

bootstrap_data_contract

```yaml
bootstrap_data_contract:
  producer: "exp01/src/run_03_train_phi_and_lp.py"
  producer_responsibility: |
    For each bootstrap replicate b in {1..5000} and each Delta, 03 MUST:
      (a) resample snapshots within Delta using bootstrap_idx[b],
      (b) RETRAIN the linear probe on resampled data (its nested CV weights),
      (c) produce predictions y_b for the held-out Delta_k,
      (d) save the resulting Delta-level aggregate M_AF2(Delta_k)^(b) per model per arm.
  consumer: "exp01/src/run_04_analyze_results.py"
  consumer_responsibility: "Reads saved bootstrap predictions; aggregates; computes quantiles; classifies."
  must_not_in_04:
    - "Call .fit() on any model"
    - "Call np.random.choice or any sampler"
    - "Re-derive bootstrap predictions from point predictions"
  file_format: "loo_predictions_{arm}_N{N}.csv with columns: arm, N, delta, model, bootstrap_iteration, bootstrap_seed, maf2_pred, maf2_ref_selected, n_training_samples, model_fit_attempted (CSV; parquet unavailable on Termux/Android)"
  verify_in: "Gate C items C02, C03, C09, C13, C14"
```

---

Gate A — Config & Data Integrity (8 items)

```yaml
gate_A_config_and_data:
  - { id: A1, check: "config_sha256 matches exp01/config/exp01_locked.yaml; checklist LOCKED", pass_if: "exact match + no __OPEN_*__", blocking: true }
  - { id: A2, check: "gate_report.json exists; overall_status in {PASS, PASS_WITH_N20_EXCLUDED}", pass_if: "status allowed", blocking: true }
  - { id: A3, check: "admitted_sizes populated, non-empty subset of {12, 16, 20}", pass_if: "len >= 1", blocking: true }
  - { id: A4, check: "N=20 exclusion documented in gate_report.violations if absent", pass_if: "violation references N=20", blocking: true }
  - { id: A5, check: "primary_analysis_resamples == 5000 and gate_resamples == 5000", pass_if: "exact match", blocking: true }
  - { id: A6, check: "No --bootstrap-resamples CLI override allowed", pass_if: "exit != 0 if attempted", blocking: true }
  - { id: A7, check: "critical_point_handling == 'diagnostic_only'", pass_if: "exact match", blocking: true }
  - { id: A8, check: "baselines_spec populated (zz_raw, symmetry_structure, random_phi) with required subkeys", pass_if: "all keys present", blocking: true }
```

---

Gate B — Training Invariants (14 items)

```yaml
gate_B_training:
  - { id: B01, check: "Encoder (phi) reads snapshots only; no maf2_ref_selected / maf2_shot_est", pass_if: "assertion passes both arms", blocking: true }
  - { id: B02, check: "LP input is phi(s) only; rejects delta/group_param/y_Delta", pass_if: "raises on violation", blocking: true }
  - { id: B03, check: "Weak labels sourced from ED/DMRG reference (maf2_ref_selected)", pass_if: "exact match within tol", blocking: true }
  - { id: B04, check: "Delta weights equal in training loss (average of per-Delta MSEs)", pass_if: "mathematical identity", blocking: true }
  - { id: B05, check: "Outer LOO (9 folds) and inner CV (3 folds) grouped by Delta", pass_if: "no overlap", blocking: true }
  - { id: B06, check: "Hyperparameters selected strictly inside training folds", pass_if: "no held-out leakage", blocking: true }
  - { id: B07, check: "Random-phi matches Encoder only with shared preprocessing", pass_if: "exact (param_count, preproc_id)", blocking: true }
  - { id: B08, check: "ZZ raw uses N-1 nearest-neighbor correlations per snapshot", pass_if: "shape (M, N-1)", blocking: true }
  - { id: B09, check: "Bootstrap predictions produced in 03 with indices, seeds, iteration; B=5000", pass_if: "schema + count exact", blocking: true }
  - { id: B10, check: "Held-out extrapolation baselines refit on full 9-value grid", pass_if: "confirmed in manifest", blocking: true }
  - { id: B11, check: "Symmetry-structure baseline operates at Delta-level (Ridge on 8 Delta)", pass_if: "exact shape & target", blocking: true }
  - { id: B12, check: "Delta=1.0 excluded from primary R2 (computed on 8 Delta)", pass_if: "assertion passes", blocking: true }
  - { id: B13, check: "Symmetry-structure feature tensor shape is (n_Delta, 5), not (n_shots, 5); row-wise diversity", pass_if: "shape & diversity assertions pass", blocking: true }
  - { id: B14, check: "Extrapolation JSON records refit_grid == [0.0..2.0] & refit_confirmed == true per fittable baseline", pass_if: "assertion passes", blocking: true }
```

---

Gate C — Analysis Invariants (15 items)

```yaml
gate_C_analysis:
  - { id: C01, check: "04 reads bootstrap config from YAML only; rejects --bootstrap-resamples CLI", pass_if: "exit != 0 on attempted override", blocking: true }
  - { id: C02, check: "04 has zero .fit() and zero np.random.choice calls in primary analysis path", pass_if: "AST / runtime trace clean", blocking: true }
  - { id: C03, check: "Paired resampling: identical bootstrap_idx across models per replicate", pass_if: "exact match", blocking: true }
  - { id: C04, check: "B == 5000 for primary analysis", pass_if: "iteration count == 5000; reject 4999", blocking: true }
  - { id: C05, check: "Primary R2 computed on 8 Delta values (excluding Delta=1.0)", pass_if: "assertion passes", blocking: true }
  - { id: C06, check: "SST, MAE, RMSE, maf2_ref_range, maf2_ref_std reported in summary (non-null)", pass_if: "all non-null", blocking: true }
  - { id: C07, check: "snapshot_level_diagnostics.diagnostic_only == true", pass_if: "exact match", blocking: true }
  - { id: C08, check: "Comparison family == {random_phi, zz_raw, symmetry_structure} (size 3)", pass_if: "exact match", blocking: true }
  - { id: C09, check: "Percentile one-sided 99.6667% CI per comparison via quantile(0.003333) and quantile(0.996667); no BC, no BCa, no p-value in decision path; empirical_symmetry_check present; ci_uncomputable handled", pass_if: "test_percentile_ci_bonferroni_no_bc_bca passes", blocking: true }
  - { id: C10, check: "Strong negative = AND over 3 comparisons (U_m < 0 each) OR independent Q_{0.996667}(R2_phi) < 0.25", pass_if: "all 4 synthetic cases pass", blocking: true }
  - { id: C11, check: "Per-N classifications + overall verdict in exp01_final_verdict.json", pass_if: "schema + logic pass", blocking: true }
  - { id: C12, check: "No duplicate Random-phi condition outside the Bonferroni family", pass_if: "assertion passes", blocking: true }
  - { id: C13, check: "bootstrap_idx mismatch raises (value mismatch OR length mismatch)", pass_if: "raises ValueError in both cases", blocking: true }
  - { id: C14, check: "Unique (arm, N, delta, model, bootstrap_iteration) tuple with no NaNs and no missing columns", pass_if: "all keys present, unique", blocking: true }
  - { id: C15, check: "Overall verdict handles 3/2/1/0 admitted sizes (2-of-3, both, insufficient, invalid)", pass_if: "all 4 configurations produce expected outcomes", blocking: true }
```

---

Gate D — Unit Tests (5 items)

```yaml
gate_D_unit_tests:
  - { id: D01, check: "pytest coverage >= 90% on src/run_03 and src/run_04", pass_if: "coverage >= 90%", blocking: true }
  - { id: D02, check: "Determinism: logical equality of schema, row order, sorted keys, values, seeds, bootstrap_idx (int, no tolerance)", pass_if: "logical match (byte-identity NOT required)", blocking: true }
  - { id: D03, check: "Negative test: injected maf2_ref into phi input rejected by 03", pass_if: "exit != 0 with descriptive error", blocking: true }
  - { id: D04, check: "Paired bootstrap consistency on synthetic predictions", pass_if: "assertion passes", blocking: true }
  - { id: D05, check: "Both 03 and 04 refuse to run when gate_report.overall_status == INVALID", pass_if: "exit != 0; no output files written", blocking: true }
```

---

Gate E — Integration Tests (6 items)

```yaml
gate_E_integration_tests:
  - { id: E01, check: "End-to-end synthetic run (9 Delta, 200 shots, N=12)", pass_if: "summary JSON complete with all required fields", blocking: true }
  - { id: E02, check: "Known-null (SST >= SST_min): outcome in {Strong negative, Inconclusive}, != Positive; both outcomes valid", pass_if: "classification != Positive", blocking: true }
  - { id: E03, check: "Known-signal (phi = M_AF2 + noise): outcome == Positive", pass_if: "exact match", blocking: true }
  - { id: E04, check: "Known-strong-negative (phi = noise, baselines = signal): outcome == Strong negative via AND", pass_if: "exact match", blocking: true }
  - { id: E05, check: "Corrupted / INVALID gate_report -> 04 refuses to run", pass_if: "exit != 0; no summary written", blocking: true }
  - { id: E06, check: "Missing or INVALID gate_report -> 03 refuses to run; no phi_weights written", pass_if: "exit != 0; no weights", blocking: true }
```

---

Final Gate — Go / No-Go

```yaml
final_gate:
  description: "Only after ALL gates above are PASS (recorded in run_log.json) can the first real run begin."
  conditions:
    - "Gate A: all 8 items PASS"
    - "Gate B: all 14 items PASS"
    - "Gate C: all 15 items PASS"
    - "Gate D: all 5 items PASS"
    - "Gate E: all 6 items PASS"
    - "All header fields filled (config_sha256 already filled; checklist_sha256, freeze_date, signed_by pending)"
    - "run_log.json contains a PASS entry for every item above"
  sign_off_required:
    pi: "__signature__"
    implementer: "__signature__"
    reviewer: "__signature__"
    date: "__date_of_final_sign_off__"
  prohibition:
    - "No gate may be marked PASS without an executed test that produced evidence in run_log.json"
    - "No 'provisional PASS' or 'PASS after review' shortcuts"
    - "Any FAIL blocks progression; re-run after fix"
```

---

Document control

· Created: 2026-12-18
· Based on: design conversation frozen decisions
· Config SHA-256: d6a0cf7df18d73ccaa7da9916710cdeb98a161dcb0934ad70edae070198cc7a7
· Next update required when: config changes, gate results recorded, or signatures added.

