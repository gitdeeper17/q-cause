# EXP-02 — RUN-04 Report: Ridge MSE Grid and τ Point Estimates

**Version:** 1.0
**Date:** 2026-12-19
**Status:** COMPLETE
**Execution timestamp (UTC):** 2026-12-19T12:03:45.679445+00:00
**Predecessors:** RUN-01, RUN-02, RUN-03
**Successor:** RUN-05

## Scope

Ridge probe fitting, held-out MSE grid evaluation, and τ point-estimate
generation across the three locked experimental conditions.

**No VAE retraining.**
**No bootstrap computation.**

## Inputs

| Artefact | Path | Count |
|---|---|---:|
| Extracted φ representations | `exp02/artifacts/phi/` | 64 |
| Locked configuration | `exp02/config/exp02_locked.yaml` | 1 |
| Split specification | `exp02/research/splits_table_v0.4.md` | 1 |

## Outputs

| Artefact | Path | Count |
|---|---|---:|
| MSE grid | `exp02/artifacts/tau/mse_grid.json` | 80 values |
| Alpha selections | `exp02/artifacts/tau/alpha_selection.json` | 12 |
| Ridge probes | `exp02/artifacts/tau/` | 12 |
| τ point estimates | `exp02/artifacts/tau/tau_point.json` | 3 conditions |
| Manifest | `exp02/artifacts/tau/run_04_manifest.json` | 1 |

## Coverage

| Condition | Evaluation configurations | MSE values |
|---|---:|---:|
| S_to_S | 1 | 16 |
| S_to_T | 2 | 32 |
| T_to_T | 2 | 32 |
| **Total** | **5** | **80** |

Each evaluation configuration contains 16 MSE cells across the four
measurement bases.

## Verification

| Check | Result |
|---|---:|
| Conditions | 3 |
| Alpha selections | 12 |
| Ridge probes | 12 |
| MSE values | 80 |
| Held-out configurations | 5 |
| `test_run_04.py` | 20/20 (recorded in project README) |
| Full EXP-02 test suite | 219 passed |

## Estimand Correction

The condition-specific test estimands are:

- `S_to_S`: `tau_test_S_to_S`
- `S_to_T`: `tau_test_S_to_T`
- `T_to_T`: `tau_test_T_to_T`

The corrected `tau_point.json` was regenerated from the saved MSE grid
and existing alpha selections. The numerical MSE inputs and point-estimate
values were preserved; the condition-specific estimand keys were corrected.

RUN-05 bootstrap distributions were not regenerated. RUN-06 consumes the
corrected condition-specific point-estimate keys.

## Artifact Integrity

The RUN-04 manifest records SHA-256 hashes for:

- `mse_grid.json`
- `alpha_selection.json`
- `tau_point.json`

All three artifacts were verified against the manifest: **3/3 OK**.

The MSE-grid and alpha-selection hashes remain unchanged. The τ point-estimate
hash reflects the corrected JSON artifact.

## Locked Decisions Honoured

- No VAE retraining.
- No Ridge/MSE experiment rerun for the estimand-key correction.
- Existing MSE grid and alpha selections preserved.
- Existing bootstrap distributions preserved.
- Condition-specific test estimands used by RUN-06.

## Downstream Integration

RUN-04 outputs feed RUN-05 bootstrap confidence intervals and
Bonferroni correction. The corrected condition-specific point
estimates are consumed by RUN-06.

Both downstream stages are complete.
