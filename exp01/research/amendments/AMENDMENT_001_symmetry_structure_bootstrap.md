# Protocol Amendment 001 — symmetry_structure NOT_APPLICABLE for bootstrap

**Date:** 2026-12-18
**Status:** Adopted before running run_04
**Amends:** C09, C10 in Test Matrix v1.0, and analysis_helpers / run_04

## Reason

`symmetry_structure` features are computed at the Δ-level (5 features per
Δ, from the mean of snapshots at that Δ). Bootstrap resampling of
snapshots **within** a Δ does not change these features. Therefore:

- The bootstrap distribution of ΔR²_symmetry_structure is degenerate
  (all replicates equal the point estimate).
- Reporting L_m = U_m = ΔR²_point would be an artificial CI with zero
  width, which does not reflect statistical uncertainty.
- Treating this as "evidence" for Positive or Strong Negative is invalid.

## Change

`symmetry_structure` is marked `bootstrap_status: NOT_APPLICABLE` in
`training_manifest`. Classification logic (C09, C10) excludes it from:

- Positive (requires L_m > 0 for all APPLICABLE comparisons).
- Strong Negative AND (requires U_m < 0 for all APPLICABLE comparisons).

It remains in:
- CSV output (point + per-iteration, identical value).
- `summary_{arm}_N{N}.json` (as diagnostic).
- `exp01_final_verdict.json` (as reported metric).

`symmetry_structure`'s ΔR²_point is reported alongside for scientific
comparison, but does NOT enter the classification rules.

## Non-change

- `phi`, `random_phi`, `zz_raw` remain APPLICABLE.
- R²_φ ≥ 0.50 floor for Positive — unchanged.
- `Q_0.996667(R²_φ) < 0.25` for Strong Negative ABS — unchanged.

## Original C09/C10 (preserved)

C09 (v1.0):
  Positive requires R²_φ ≥ 0.50 AND L_m > 0 for all three comparisons
  {random_phi, zz_raw, symmetry_structure}.

C10 (v1.0):
  Strong Negative AND requires U_m < 0 for all three comparisons.
  Strong Negative ABS requires Q_0.996667(R²_φ) < 0.25.

## Amended C09/C10 (this amendment)

C09 (v1.1):
  Positive requires R²_φ ≥ 0.50 AND L_m > 0 for all APPLICABLE
  comparisons (currently {random_phi, zz_raw}).

C10 (v1.1):
  Strong Negative AND requires U_m < 0 for all APPLICABLE comparisons
  {random_phi, zz_raw}.
  Strong Negative ABS unchanged.

## Statistical caveat documented

With B=5000 and Q_0.996667 tail, ~17 bootstrap observations lie in the
upper tail. This is adequate for the decision rule but is NOT a guarantee
of precise CI coverage. Results are reported with this caveat.

Bootstrap resamples snapshots within Δ. It measures measurement
uncertainty conditional on the predefined parameter grid, not
generalization uncertainty across Δ space. This distinction is preserved
in the summary.

