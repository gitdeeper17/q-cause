# EXP-02 — RUN-05 Report: Bootstrap CIs + Bonferroni

**Version:** 1.0
**Date:** 2026-12-19
**Status:** COMPLETE
**Predecessors:** RUN-01, RUN-02, RUN-03, RUN-04
**Successor:** RUN-06

## Scope
Bootstrap confidence intervals (B = 5000) and Bonferroni correction for
τ point estimates from RUN-04. Conditional measurement-sampling CIs.
**No VAE retraining, no Ridge retraining.**

## Inputs
| Artefact | Path | Count |
|---|---|---|
| Stored φ | `exp02/artifacts/phi/` | 64 |
| RUN-04 α selection | `exp02/artifacts/tau/alpha_selection.json` | 12 |
| RUN-04 point estimates | `exp02/artifacts/tau/tau_point.json` | 60 |

## Outputs
| Artefact | Path | Count |
|---|---|---|
| Summary | `exp02/artifacts/tau/bootstrap/summary.json` | 60 entries |
| Distributions | `exp02/artifacts/tau/bootstrap/distributions/*.npy` | 60 (shape (5000,)) |
| Probes | `exp02/artifacts/tau/bootstrap/probes/*.npz` | 12 |
| Manifest | `exp02/artifacts/tau/bootstrap/run_05_manifest.json` | 1 |

## Methodology

### Bootstrap design
- **Resampling unit**: (config, test_basis) — snapshots within each.
- **B = 5000** (from `bootstrap.B` in `exp02_locked.yaml`).
- **Seed**: deterministic per (config_id, test_basis), SHA-256 derived:
```

seed = sha256("4005:{cid}:{b_te}")[:8] + BASIS_SEED_OFFSET[b_te]

```
- **Identity extract_phi**: bootstrap on stored φ (no VAE forward).
- **Ridge probes**: retrained from RUN-04 α, then frozen.

### Index pairing
- `idx_ZZ` (from `seed(cid, Z)`) shared between `ZZ` and `bZ` cells.
- `idx_Zb` (from `seed(cid, b)`) shared between `Zb` and `bb` cells.
- `τ_train` uses **paired** indices (same snapshots, different probes).
- `τ_test` and `τ_aligned` use **independent** indices (different snapshots).

### Estimands
| Estimand | Formula | Indices |
|---|---|---|
| τ_test | MSE(Z,Z) − MSE(Z,b) | idx_ZZ / idx_Zb |
| τ_train | MSE(Z,Z) − MSE(b,Z) | idx_ZZ / idx_ZZ (paired) |
| τ_aligned | MSE(Z,Z) − MSE(b,b) | idx_ZZ / idx_Zb |
| τ_interaction | MSE(Z,Z) − MSE(b,Z) − MSE(Z,b) + MSE(b,b) | combined |

### CI
- `percentile_ci(dist, alpha=0.05)` → unadjusted CI.
- `apply_bonferroni_ci(dist, alpha=0.05, family_size=3)` → adjusted CI (alpha_adj = 0.016667).
- `classify_tau(ci)` and `classify_tau(ci_bonf)` per entry.

## Verification
| Check | Result |
|---|---|
| Probes | 12 |
| Distributions | 60 (5 heldout × 3 b × 4 estimands) |
| `.npy` shapes | {(5000,)} |
| Summary entries | 60 |
| Missing entries | 0 |
| Extra entries | 0 |
| B | 5000 |
| seed_master | 4005 |
| pytest test_run_05 | **17 passed** (excluding end_to_end) |
| pytest exp02 full | **202 passed** |

## Runtime
- 60 distributions × B=5000 ≈ **4m44s** (Termux, CPU).
- `bootstrap_tau_pair` vectorized (inline predict + inline MSE): ~3.7s per dist.

## Locked Decisions Honoured
- No VAE retraining ✅
- No Ridge retraining ✅
- Shared indices across training bases ✅
- Conditional measurement-sampling CIs ✅
- Bonferroni = 3 per config ✅
- 60 distributions exactly ✅

## Artifacts Integrity
- Checksums: `exp02/research/checksums_run_05.sha256` (76 lines, 76/76 OK).
- Manifest SHA-256 recorded.

## Scientific Preview
See `exp02/artifacts/tau/bootstrap/summary.json` for all 60 entries.
Per-entry fields: `point`, `ci_low`, `ci_high`, `ci_low_bonf`, `ci_high_bonf`,
`classification`, `classification_bonf`.

## Next
**RUN-06**: H3 source-training-regime contrast (Δ_source = τ_S2T − τ_T2T),
Bonferroni = 3, final tables.
