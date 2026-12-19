# EXP-01 Test Matrix v1.0

> **Document status:** `APPROVED — specification approved; implementation and execution not yet verified.`
> **Version:** 1.0
> **Experiment:** EXP-01 (Q-CAUSE program)
> **Config path:** `exp01/config/exp01_locked.yaml`
> **Config SHA-256:** `d6a0cf7df18d73ccaa7da9916710cdeb98a161dcb0934ad70edae070198cc7a7`
> **Checklist reference:** `exp01/research/checklist_v1_0.md`
> **Total items:** 48 (A=8, B=14, C=15, D=5, E=6)
> **Items without a YAML key:** 7 (A1, B04, C06, C07, C14, D01, E02)
> **Implementation status:** Not yet implemented
> **Execution status:** Not yet verified

**Scope of approval:** This document specifies *what* must be tested for each gate item. It does **not** assert that `pytest` has been written, executed, or passed. Gate status remains `PENDING` in the Checklist until `run_log.json` records an executed PASS.

---

## 1. Enforcement vocabulary

| Enforcement | Meaning |
|---|---|
| `YAML` | Key exists literally in `exp01_locked.yaml`; consumed at runtime |
| `YAML + Code` | Key exists in YAML, **and** a check in `exp01_checks.py` reads and enforces it |
| `Checklist + Code` | Specification is in the Checklist; runtime enforcement is in `exp01_checks.py`; **no YAML key exists** |
| `Checklist` | Specification only; no runtime enforcement yet (recorded as a gap) |
| `Code` | Constant or rule defined in `exp01_checks.py`; not in YAML nor Checklist as a value |
| `Derived` | Value computed deterministically from existing YAML keys |

**Rule:** `—` (em-dash) in the YAML key column means **no YAML key exists**. No keys may be invented for the sake of filling the column.

**Rule:** If a specification lives in the Checklist but has no runtime enforcement, it is recorded as a gap in the `Enforcement` column, not silently passed.

---

## 2. Test status vocabulary

| Status | Meaning |
|---|---|
| `NOT_IMPLEMENTED` | Test implementation does not exist yet |
| `NOT_RUN` | Test exists, not executed |
| `PASS` | Test executed, met expected outcome |
| `FAIL` | Test executed, violated expected outcome |
| `BLOCKED` | Test cannot run because a prerequisite is missing (not counted as PASS) |
| `INVALID` | Input/state violates the experiment contract |

**`BLOCKED` is not a failure of the experiment**; it documents a specification gap that prevents the test from being evaluated. It is **not** counted among PASS tests.

---

## 3. Scope limitations recorded as specification gaps

| Gap | Item | Consequence |
|---|---|---|
| `minimum_sst` is not defined in YAML, Checklist, or code | E02 | E02 is `BLOCKED — minimum_sst threshold unresolved`; not counted as PASS |

`get_minimum_sst()` in `exp01_checks.py` returns `None` until resolved. When it returns `None`, E02 must raise/report `BLOCKED`, **not** fabricate a threshold and **not** pass silently.

---

## 4. Index

| Part | Gates | Items | Test file |
|---|---|---:|---|
| Part 1 | A + D + E | 19 | `test_gate_a_config_data.py`, `test_gate_d_units.py`, `test_gate_e_integration.py` |
| Part 2 | B | 14 | `test_gate_b_training.py` |
| Part 3 | C | 15 | `test_gate_c_analysis.py` |
| **Total** | | **48** | |

---

# Part 1 — Integrity and Execution Tests

## Gate A — Config & Data Integrity (8 items)

| Gate ID | Test name | Checklist ref | YAML key (literal) | Enforcement |
|---|---|---|---|---|
| A1 | `test_a1_config_sha256_match` | A1 | — | `Checklist + Code` (config_sha256 in Checklist header) |
| A2 | `test_a2_gate_report_allowed_status` | A2 | `gate_report_schema.overall_status_values` | `YAML + Code` |
| A3 | `test_a3_admitted_sizes_valid` | A3 | `models.chain_lengths` | `YAML + Code` |
| A4 | `test_a4_n20_exclusion_documented` | A4 | `sampling.dmrg_chi_grid`, `sampling.dmrg_maf2_diff_max`, `gate_report_schema.admitted_for_sampling_from_ref` | `YAML + Code` |
| A5 | `test_a5_bootstrap_resamples_5000` | A5 | `bootstrap.gate_resamples`, `bootstrap.primary_analysis_resamples` | `YAML + Code` |
| A6 | `test_a6_cli_rejects_bootstrap_override` | A6 | `bootstrap.cli_max_delta_from_config` | `YAML + Code` |
| A7 | `test_a7_critical_point_diagnostic_only` | A7 | `critical_point_handling`, `models.xxz_train_grid_delta` | `YAML + Code` |
| A8 | `test_a8_baselines_spec_complete` | A8 | `baselines_spec.zz_raw`, `baselines_spec.symmetry_structure`, `baselines_spec.random_phi`, `baselines_spec.target_trained_oracle` | `YAML + Code` |

## Gate D — Unit Tests (5 items)

| Gate ID | Test name | Checklist ref | YAML key (literal) | Enforcement |
|---|---|---|---|---|
| D01 | `test_d01_coverage_threshold_contract` | D01 | — | `Checklist + Code` (90% floor in Checklist) |
| D02 | `test_d02_determinism_logical_equality` | D02 | `seeds.master`, `seeds.vae_train`, `seeds.probe_loo`, `seeds.bootstrap` | `YAML + Code` |
| D03 | `test_d03_leakage_rejection_negative_test` | D03 | `assertions.forbid_test_in_val_gates` | `YAML + Code` |
| D04 | `test_d04_paired_bootstrap_consistency` | D04 | `bootstrap.paired_by_construction` | `YAML + Code` |
| D05 | `test_d05_both_03_04_reject_invalid_gate` | D05 | `assertions.require_gate_pass_before_training`, `gate_report_schema.overall_status_values` | `YAML + Code` |

## Gate E — Integration Tests (6 items)

| Gate ID | Test name | Checklist ref | YAML key (literal) | Enforcement |
|---|---|---|---|---|
| E01 | `test_e01_end_to_end_synthetic_n12` | E01 | `sampling.shots_train_val`, `models.xxz_train_grid_delta`, `models.chain_lengths` | `YAML + Code` |
| E02 | `test_e02_known_null_not_positive` | E02 | — | `Checklist + Code` (**BLOCKED — minimum_sst threshold unresolved**) |
| E03 | `test_e03_known_signal_positive` | E03 | `statistics.r2_floor`, `statistics.tail_quantile_lower` | `YAML + Code` |
| E04 | `test_e04_known_strong_negative_and` | E04 | `statistics.strong_negative_r2_ceiling`, `statistics.tail_quantile_upper` | `YAML + Code` |
| E05 | `test_e05_corrupted_gate_blocks_04` | E05 | `assertions.require_gate_pass_before_training` | `YAML + Code` |
| E06 | `test_e06_missing_or_invalid_gate_blocks_03` | E06 | `assertions.require_gate_pass_before_training`, `gate_report_schema.overall_status_values` | `YAML + Code` |

---

# Part 2 — Training Tests

## Gate B — Training Invariants (14 items)

| Gate ID | Test name | Checklist ref | YAML key (literal) | Enforcement |
|---|---|---|---|---|
| B01 | `test_b01_encoder_no_target_keys` | B01 | `representation_phi.type`, `representation_phi.training_split`, `representation_phi.validation_split`, `representation_phi.note` | `YAML + Code` |
| B02 | `test_b02_lp_rejects_non_phi_columns` | B02 | `linear_probe.input_restriction`, `linear_probe.weak_label_source` | `YAML + Code` |
| B03 | `test_b03_weak_labels_match_ref` | B03 | `linear_probe.weak_label_source` | `YAML + Code` |
| B04 | `test_b04_equal_delta_loss_weights` | B04 | — | `Checklist + Code` |
| B05 | `test_b05_loo_inner_cv_grouped_by_delta` | B05 | `linear_probe.loo_folds`, `linear_probe.nested_cv_folds`, `models.xxz_train_grid_delta` | `YAML + Code` |
| B06 | `test_b06_hyperparams_inside_train_folds` | B06 | `linear_probe.nested_cv_folds`, `representation_phi.latent_dim_candidates` | `YAML + Code` |
| B07 | `test_b07_random_phi_matches_encoder_only` | B07 | `baselines_spec.random_phi.match`, `representation_phi.random_phi_matched_params` | `YAML + Code` |
| B08 | `test_b08_zz_raw_nn_feature_shape` | B08 | `baselines_spec.zz_raw.features`, `baselines_spec.zz_raw.n_features_per_N` | `YAML + Code` |
| B09 | `test_b09_bootstrap_parquet_schema_and_b5000` | B09 | `bootstrap.producer`, `bootstrap.primary_analysis_resamples`, `bootstrap.paired_by_construction` | `YAML + Code` (**must verify actual LP retraining per replicate, not just schema**) |
| B10 | `test_b10_extrap_baselines_refit_on_9_grid` | B10 | `models.xxz_train_grid_delta`, `models.xxz_extrapolation_diagnostics_delta` | `YAML + Code` |
| B11 | `test_b11_symmetry_baseline_delta_level` | B11 | `baselines_spec.symmetry_structure.model`, `baselines_spec.symmetry_structure.features` | `YAML + Code` |
| B12 | `test_b12_delta_1p0_excluded_from_primary_r2` | B12 | `critical_point_handling`, `models.xxz_train_grid_delta` | `YAML + Code` |
| B13 | `test_b13_symmetry_tensor_shape_and_diversity` | B13 | `baselines_spec.symmetry_structure.features`, `baselines_spec.symmetry_structure.component_diagnostics` | `YAML + Code` |
| B14 | `test_b14_extrap_json_refit_metadata` | B14 | `models.xxz_train_grid_delta` | `YAML + Code` |

**Note on B09**: B09 must verify (a) schema/count correctness **and** (b) that the producer actually retrained the linear probe in every bootstrap replicate (via trace/AST check or training-attempt marker), not merely resampled fixed predictions. This is independent of C09 (which verifies consumer-side consistency of the saved predictions).

---

# Part 3 — Analysis Tests

## Gate C — Analysis Invariants (15 items)

| Gate ID | Test name | Checklist ref | YAML key (literal) | Enforcement |
|---|---|---|---|---|
| C01 | `test_c01_cli_rejects_bootstrap_override` | C01 | `bootstrap.cli_max_delta_from_config` | `YAML + Code` |
| C02 | `test_c02_no_fit_or_resample_calls` | C02 | `bootstrap.consumer` | `YAML + Code` |
| C03 | `test_c03_paired_bootstrap_indices_match` | C03 | `bootstrap.paired_by_construction` | `YAML + Code` |
| C04 | `test_c04_primary_bootstrap_count_5000` | C04 | `bootstrap.primary_analysis_resamples` | `YAML + Code` |
| C05 | `test_c05_primary_r2_excludes_delta_1p0` | C05 | `critical_point_handling`, `models.xxz_train_grid_delta` | `YAML + Code` |
| C06 | `test_c06_summary_dispersion_fields` | C06 | — | `Checklist + Code` (SST/MAE/RMSE/range/std derived) |
| C07 | `test_c07_snapshot_diagnostics_flagged` | C07 | — | `Checklist + Code` (`diagnostic_only` field derived) |
| C08 | `test_c08_bonferroni_family_exact_size_3` | C08 | `statistics.family_size`, `statistics.family_members` | `YAML + Code` |
| C09 | `test_percentile_ci_bonferroni_no_bc_bca` | C09 | `percentile_handling.*`, `statistics.ci_level_per_comparison`, `statistics.tail_quantile_lower`, `statistics.tail_quantile_upper` | `YAML + Code` |
| C10 | `test_strong_negative_and_vs_abs_r2` | C10 | `statistics.strong_negative_r2_ceiling`, `statistics.tail_quantile_upper`, `percentile_handling.decision_rules.strong_negative_and`, `percentile_handling.decision_rules.strong_negative_abs` | `YAML + Code` |
| C11 | `test_c11_per_n_and_overall_verdict_schema` | C11 | `overall_verdict_rule.three_admitted_sizes`, `overall_verdict_rule.two_admitted_sizes`, `overall_verdict_rule.one_admitted_size`, `overall_verdict_rule.zero_admitted_sizes` | `YAML + Code` |
| C12 | `test_c12_no_duplicate_random_phi_gate` | C12 | `baselines_spec.random_phi`, `statistics.family_members` | `YAML + Code` |
| C13 | `test_c13_bootstrap_idx_mismatch_raises` | C13 | `bootstrap.paired_by_construction` | `YAML + Code` |
| C14 | `test_c14_prediction_tuple_uniqueness` | C14 | — | `Checklist + Code` (contract in Checklist `bootstrap_data_contract.file_format`) |
| C15 | `test_c15_overall_verdict_all_size_counts` | C15 | `overall_verdict_rule.*` | `YAML + Code` |

---

## 5. Detailed test specifications

### A1 — `test_a1_config_sha256_match`

- **Input**: config file path, checklist header `config_sha256`, `__OPEN_*__` variants.
- **Procedure**: read file bytes, compute SHA-256, compare with checklist header.
- **Expected**: exact match; exit != 0 on mismatch or `__OPEN_*__` placeholder.
- **Failure**: mismatch accepted; placeholder treated as valid.
- **Enforcement**: `Checklist + Code` (no YAML key; checksum is in Checklist header).

### A2 — `test_a2_gate_report_allowed_status`

- **Input**: `gate_report.json` with `PASS`, `PASS_WITH_N20_EXCLUDED`, `INVALID`, unknown.
- **Expected**: accept first two; exit != 0 for `INVALID`/unknown/missing.
- **Enforcement**: reads `gate_report_schema.overall_status_values`.

### A3 — `test_a3_admitted_sizes_valid`

- **Input**: `[12,16]`, `[12,16,20]`, `[12]`, `[]`, `[12,99]`, `[12,12]`.
- **Expected**: accept non-empty unique subsets of `models.chain_lengths`; reject others.
- **Enforcement**: reads `models.chain_lengths`.

### A4 — `test_a4_n20_exclusion_documented`

- **Input**: `gate_report.json` with/without N=20 in `admitted_sizes`, with/without violation referencing N=20.
- **Expected**: if N=20 absent, at least one violation must reference N=20.
- **Enforcement**: reads `sampling.dmrg_chi_grid`, `sampling.dmrg_maf2_diff_max`, `gate_report_schema.admitted_for_sampling_from_ref`.

### A5 — `test_a5_bootstrap_resamples_5000`

- **Input**: YAML with `gate_resamples` and `primary_analysis_resamples` set to 5000 or other values.
- **Expected**: both must equal 5000; exit != 0 otherwise.
- **Enforcement**: reads both keys.

### A6 — `test_a6_cli_rejects_bootstrap_override`

- **Input**: CLI invocation with `--bootstrap-resamples 200`.
- **Expected**: exit != 0; no outputs.
- **Enforcement**: reads `bootstrap.cli_max_delta_from_config` (must be 0).

### A7 — `test_a7_critical_point_diagnostic_only`

- **Input**: YAML with `critical_point_handling: "diagnostic_only"` vs `"included_in_r2"`.
- **Expected**: accept `diagnostic_only` only.
- **Enforcement**: reads `critical_point_handling`, `models.xxz_train_grid_delta` (9 values, including 1.0 which is the critical point).

### A8 — `test_a8_baselines_spec_complete`

- **Input**: YAML with all baselines_spec subkeys vs missing subkey.
- **Expected**: accept complete; reject incomplete.
- **Enforcement**: reads `baselines_spec.{zz_raw, symmetry_structure, random_phi, target_trained_oracle}`.

### D01 — `test_d01_coverage_threshold_contract`

- **Input**: coverage report for `src/run_03` and `src/run_04`.
- **Expected**: coverage ≥ 0.90 per unit; fail if below.
- **Enforcement**: `Checklist + Code` (90% floor in Checklist; no YAML key).

### D02 — `test_d02_determinism_logical_equality`

- **Input**: two 03 runs with identical seed; Parquet metadata jitter allowed.
- **Procedure**: compare schema, row order, sorted keys, values, seeds, `bootstrap_idx` (**as `np.int64`**, exact equality via `np.testing.assert_array_equal`, **no `assert_allclose`**).
- **Expected**: logical equality; byte-identity not required.
- **Enforcement**: reads `seeds.{master, vae_train, probe_loo, bootstrap}`.

### D03 — `test_d03_leakage_rejection_negative_test`

- **Input**: snapshot bundle with `maf2_ref_selected` in encoder input.
- **Expected**: exit != 0 with explicit leakage error.
- **Enforcement**: reads `assertions.forbid_test_in_val_gates`.

### D04 — `test_d04_paired_bootstrap_consistency`

- **Input**: paired predictions across B for φ and baselines.
- **Expected**: exact `bootstrap_idx` match per replicate; reject mismatch.
- **Enforcement**: reads `bootstrap.paired_by_construction`.

### D05 — `test_d05_both_03_04_reject_invalid_gate`

- **Input**: `gate_report.json` with `overall_status: "INVALID"`.
- **Expected**: exit != 0 in both 03 and 04; no outputs written.
- **Enforcement**: reads `assertions.require_gate_pass_before_training`, `gate_report_schema.overall_status_values`.

### E01 — `test_e01_end_to_end_synthetic_n12`

- **Input**: `make_synthetic_pipeline_fixture(N=12, shots=200)` — **synthetic data, not experiment data**. Distinct from `raw_ref`/`snapshots`.
- **Expected**: complete pipeline; summary and verdict with required fields.
- **Enforcement**: reads `sampling.shots_train_val`, `models.xxz_train_grid_delta`, `models.chain_lengths`.

### E02 — `test_e02_known_null_not_positive`

- **Input**: synthetic null with SST ≥ `minimum_sst`.
- **Expected**: `Strong negative` or `Inconclusive` (not `Positive`).
- **Current status**: `BLOCKED — minimum_sst threshold unresolved`. `get_minimum_sst()` returns `None`; the test must report `BLOCKED`, not fabricate a value.
- **Enforcement**: `Checklist + Code` (no YAML key for `minimum_sst`).

### E03 — `test_e03_known_signal_positive`

- **Input**: φ ≈ M_AF² + noise; beats baselines.
- **Expected**: `Positive`.
- **Enforcement**: reads `statistics.r2_floor`, `statistics.tail_quantile_lower`.

### E04 — `test_e04_known_strong_negative_and`

- **Input**: φ = noise; baselines carry strong signal.
- **Expected**: `Strong negative` via AND.
- **Enforcement**: reads `statistics.strong_negative_r2_ceiling`, `statistics.tail_quantile_upper`.

### E05 — `test_e05_corrupted_gate_blocks_04`

- **Input**: corrupted/INVALID `gate_report.json`.
- **Expected**: 04 exit != 0; no summary written.
- **Enforcement**: reads `assertions.require_gate_pass_before_training`.

### E06 — `test_e06_missing_or_invalid_gate_blocks_03`

- **Input**: missing or INVALID `gate_report.json`.
- **Expected**: 03 exit != 0; no `phi_weights` written.
- **Enforcement**: reads `assertions.require_gate_pass_before_training`, `gate_report_schema.overall_status_values`.

### B01 — `test_b01_encoder_no_target_keys`

- **Input**: `.npz` with `shots`, `maf2_ref_selected`, `maf2_shot_est` for both arms.
- **Expected**: encoder reads `shots` only; no target key in input.
- **Enforcement**: reads `representation_phi.{type, training_split, validation_split, note}`.

### B02 — `test_b02_lp_rejects_non_phi_columns`

- **Input**: feature matrix with `phi` + `delta`/`group_param`/`y_Δ`.
- **Expected**: `ValueError` on `LP.fit()`.
- **Enforcement**: reads `linear_probe.{input_restriction, weak_label_source}`.

### B03 — `test_b03_weak_labels_match_ref`

- **Input**: `maf2_ref_selected` != `maf2_shot_est` (deliberate gap).
- **Expected**: target matches `maf2_ref_selected` within `atol=1e-12`.
- **Enforcement**: reads `linear_probe.weak_label_source`.

### B04 — `test_b04_equal_delta_loss_weights`

- **Input**: 9 Δ with unequal shot counts.
- **Expected**: loss equals average of per-Δ MSEs (unweighted by shot count).
- **Enforcement**: `Checklist + Code` (no YAML key).

### B05 — `test_b05_loo_inner_cv_grouped_by_delta`

- **Input**: 9 Δ, outer LOO (9 folds), inner CV (3 folds).
- **Expected**: no overlap of held-out Δ_k in any fold.
- **Enforcement**: reads `linear_probe.{loo_folds, nested_cv_folds}`, `models.xxz_train_grid_delta`.

### B06 — `test_b06_hyperparams_inside_train_folds`

- **Input**: inner CV hyperparameter grid; inject outlier in held-out Δ_k.
- **Expected**: chosen hyperparameter unchanged; held-out Δ not read.
- **Enforcement**: reads `linear_probe.nested_cv_folds`, `representation_phi.latent_dim_candidates`.

### B07 — `test_b07_random_phi_matches_encoder_only`

- **Input**: full VAE (encoder + decoder) + preprocessing id.
- **Expected**: `random_phi` matches encoder only, not full VAE.
- **Enforcement**: reads `baselines_spec.random_phi.match`, `representation_phi.random_phi_matched_params`.

### B08 — `test_b08_zz_raw_nn_feature_shape`

- **Input**: snapshots for admitted N.
- **Expected**: shape `(M, N-1)` per size; `N=12→11`, `N=16→15`, `N=20→19`.
- **Enforcement**: reads `baselines_spec.zz_raw.{features, n_features_per_N}`.

### B09 — `test_b09_bootstrap_parquet_schema_and_b5000`

- **Input**: 03 outputs with B=5000 (and B=4999 negative case); **must also verify that each bootstrap replicate triggered an actual LP retrain** (via trace/training-attempt marker).
- **Expected**: schema complete (columns `bootstrap_idx`, `bootstrap_seed`, `bootstrap_iteration`, `prediction`), B=5000, actual retraining evidence.
- **Enforcement**: reads `bootstrap.{producer, primary_analysis_resamples, paired_by_construction}`.

### B10 — `test_b10_extrap_baselines_refit_on_9_grid`

- **Input**: extrap diagnostic path {2.25, 2.5} with traced `fit()` calls.
- **Expected**: manifest records refit of all fittable baselines on full 9 grid before predicting at held-out.
- **Enforcement**: reads `models.xxz_train_grid_delta`, `models.xxz_extrapolation_diagnostics_delta`.

### B11 — `test_b11_symmetry_baseline_delta_level`

- **Input**: snapshots aggregated on 9 Δ.
- **Expected**: Ridge fit on 8 Δ, single target per Δ.
- **Enforcement**: reads `baselines_spec.symmetry_structure.{model, features}`.

### B12 — `test_b12_delta_1p0_excluded_from_primary_r2`

- **Input**: LOO outputs for 9 folds including Δ=1.0.
- **Expected**: `primary_r2` on 8 values; Δ=1.0 in diagnostic.
- **Enforcement**: reads `critical_point_handling`, `models.xxz_train_grid_delta`.

### B13 — `test_b13_symmetry_tensor_shape_and_diversity`

- **Input**: symmetry feature tensor on 9 Δ.
- **Expected**: shape `(n_Δ, 5)`; row-wise diversity.
- **Enforcement**: reads `baselines_spec.symmetry_structure.{features, component_diagnostics}`.

### B14 — `test_b14_extrap_json_refit_metadata`

- **Input**: `extrapolation_2p25_2p5_*.json`.
- **Expected**: `refit_grid == [0.0..2.0]`, `refit_confirmed == True` per fittable baseline.
- **Enforcement**: reads `models.xxz_train_grid_delta`.

### C01 — `test_c01_cli_rejects_bootstrap_override`

- **Input**: 04 CLI with `--bootstrap-resamples 200`.
- **Expected**: exit != 0; no outputs.
- **Enforcement**: reads `bootstrap.cli_max_delta_from_config`.

### C02 — `test_c02_no_fit_or_resample_calls`

- **Input**: `src/run_04_analyze_results.py`.
- **Expected**: zero `.fit()`, zero `np.random.choice` in primary path.
- **Enforcement**: reads `bootstrap.consumer`.

### C03 — `test_c03_paired_bootstrap_indices_match`

- **Input**: paired predictions across B.
- **Expected**: exact `bootstrap_idx` match.
- **Enforcement**: reads `bootstrap.paired_by_construction`.

### C04 — `test_c04_primary_bootstrap_count_5000`

- **Input**: output files with B=5000 vs B=4999.
- **Expected**: accept 5000; reject 4999.
- **Enforcement**: reads `bootstrap.primary_analysis_resamples`.

### C05 — `test_c05_primary_r2_excludes_delta_1p0`

- **Input**: LOO predictions on 9 Δ.
- **Expected**: `primary_r2` on 8 Δ; Δ=1.0 diagnostic-only.
- **Enforcement**: reads `critical_point_handling`, `models.xxz_train_grid_delta`.

### C06 — `test_c06_summary_dispersion_fields`

- **Input**: valid output for `(arm, N)`.
- **Expected**: `sst`, `mae`, `rmse`, `maf2_ref_range`, `maf2_ref_std` present and non-null.
- **Enforcement**: `Checklist + Code` (derived fields; no YAML key).

### C07 — `test_c07_snapshot_diagnostics_flagged`

- **Input**: resulting `summary_{arm}_N{N}.json`.
- **Expected**: `snapshot_level_diagnostics.diagnostic_only == True`; not used in classification.
- **Enforcement**: `Checklist + Code` (derived field).

### C08 — `test_c08_bonferroni_family_exact_size_3`

- **Input**: family `{random_phi, zz_raw, symmetry_structure}` vs missing/extra.
- **Expected**: exactly size-3 family.
- **Enforcement**: reads `statistics.{family_size, family_members}`.

### C09 — `test_percentile_ci_bonferroni_no_bc_bca`

- **Input**: (a) B=5000 valid predictions; (b) known-skew distributions; (c) `ci_uncomputable` case; (d) `tail<10` case; (e) summary containing BC/BCa as exploratory; (f) producer retraining provenance.
- **Procedure**: AST/trace no BC/BCa/p-value in primary path; verify `L_m = Q_0.003333`, `U_m = Q_0.996667`; `empirical_symmetry_check` present with skew/kurtosis/BC-gap; `exploratory_only=true` on any BC/BCa; `ci_uncomputable` → no Positive, no Strong-negative AND; `tail<10` → `tail_underpowered_warning`; retraining provenance.
- **Enforcement**: reads `percentile_handling.*`, `statistics.{ci_level_per_comparison, tail_quantile_lower, tail_quantile_upper}`.

### C10 — `test_strong_negative_and_vs_abs_r2`

- **Input**: 4 cases: (1) ∀m `U_m<0` AND `Q_0.996667(R²_φ)<0.25`; (2) AND only; (3) abs only; (4) neither.
- **Expected**: strict match to reference cases; SST reported.
- **Enforcement**: reads `statistics.strong_negative_r2_ceiling`, `statistics.tail_quantile_upper`, `percentile_handling.decision_rules.strong_negative_and`, `percentile_handling.decision_rules.strong_negative_abs`.

### C11 — `test_c11_per_n_and_overall_verdict_schema`

- **Input**: multi-size summary reports.
- **Expected**: per-size verdict + overall verdict in `exp01_final_verdict.json`.
- **Enforcement**: reads `overall_verdict_rule.*` (4 keys).

### C12 — `test_c12_no_duplicate_random_phi_gate`

- **Input**: decision logic with φ beating zz_raw & symmetry_structure but failing vs random_phi.
- **Expected**: no Positive; no duplicate random_phi gate outside the 3-family.
- **Enforcement**: reads `baselines_spec.random_phi`, `statistics.family_members`.

### C13 — `test_c13_bootstrap_idx_mismatch_raises`

- **Input**: (a) value mismatch; (b) length mismatch; (c) ordering mismatch.
- **Expected**: `ValueError` with message `bootstrap_idx mismatch: {reason}`.
- **Enforcement**: reads `bootstrap.paired_by_construction`.

### C14 — `test_c14_prediction_tuple_uniqueness`

- **Input**: (a) duplicate `(arm, N, delta, model, bootstrap_iteration)`; (b) NaN; (c) missing one of five columns; (d) clean table.
- **Expected**: reject (a), (b), (c); accept (d).
- **Enforcement**: `Checklist + Code` (contract in Checklist `bootstrap_data_contract.file_format`).

### C15 — `test_c15_overall_verdict_all_size_counts`

- **Input**: admitted-size combinations 3, 2, 1, 0.
- **Expected**: Positive (3: ≥2); Positive (2: both); `Insufficient admitted sizes` (1); `Invalid` (0).
- **Enforcement**: reads `overall_verdict_rule.*` (4 keys).

---

## 6. Cross-check summary

| Enforcement | Count |
|---|---:|
| `YAML + Code` | 41 |
| `Checklist + Code` | 7 |
| **Total** | **48** |

**Items without a YAML key** (7): A1, B04, C06, C07, C14, D01, E02.

**Item marked BLOCKED** (1): E02 — `minimum_sst` threshold unresolved.

---

## 7. Document control

- **Created:** 2026-12-18
- **Config SHA-256:** `d6a0cf7df18d73ccaa7da9916710cdeb98a161dcb0934ad70edae070198cc7a7`
- **Checklist reference:** `exp01/research/checklist_v1_0.md`
- **Approval:** specification only; no implementation, no execution verified.
- **Next:** `exp01/src/exp01_checks.py` derived from this matrix.
