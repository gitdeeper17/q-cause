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
| τ_interaction | MSE(b,Z) + MSE(Z,b) − MSE(Z,Z) − MSE(b,b) | combined |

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

---

## Audit Record — RUN-05 Partial Validity

**Date:** 2026-12-20
**Scope:** RUN-05 bootstrap distributions for `tau_train` and `tau_interaction`.
**Evidence:** code review of `exp02/src/run_05_bootstrap.py` + numerical
comparison of RUN-04 point estimates against RUN-05 distribution means.

### Error description

The bootstrap distributions for `tau_train` were constructed with an
incorrect MSE component: the `MSE(b, Z)` term was drawn from `phi_ZZ`
instead of `phi_all[cid][b]["Z"]`.

```python
# Incorrect
phi_int = phi_ZZ

# Required representation for the defined estimand
phi_int = phi_all[cid][b]["Z"]
```

Because tau_interaction is constructed element-wise from tau_train
distributions, the error propagates to tau_interaction bootstrap
distributions.

No evidence of impact on RUN-01 through RUN-04 or RUN-06 was
identified in this audit. The identified implementation error is
confined to the RUN-05 bootstrap construction of tau_train and
tau_interaction.

Validity matrix

Output Status Note
tau_test distributions VALID MSE(Z, b) uses phi_{b_te} — correct
tau_test CIs (unadjusted) VALID —
tau_test CIs (Bonferroni) VALID —
tau_aligned distributions VALID MSE(b, b) — correct
tau_aligned CIs (unadjusted) VALID —
tau_aligned CIs (Bonferroni) VALID —
tau_train distributions INVALID Wrong MSE(b, Z) source
tau_train classifications INVALID Derived from invalid distributions
tau_interaction distributions INVALID Derived from invalid tau_train
tau_interaction classifications INVALID Derived from invalid distributions

Numerical verification

RUN-04 point estimates were compared against RUN-05 distribution means
for the unaffected estimands:

Estimand Max absolute difference
tau_test small, consistent with resampling
tau_aligned small, consistent with resampling

The convergence appeared consistently across all three conditions, all
five held-out configurations, and all three measurement bases
(X, Y, rot). This provides numerical support — independent of code
inspection — that the tau_test and tau_aligned paths are correct.

What remains valid from EXP-02

· RUN-04 MSE grid: valid; the identified RUN-05 bootstrap error
  does not alter these stored evaluation results.
· RUN-04 alpha selections: valid.
· RUN-04 tau_test point estimates: valid.
· RUN-04 tau_aligned point estimates: valid.
· RUN-04 tau_train point estimates: valid as RUN-04 point
  estimates only; no valid RUN-05 bootstrap uncertainty intervals are
  available for these estimands.
· RUN-04 tau_interaction point estimates: valid as RUN-04 point
  estimates only; no valid RUN-05 bootstrap uncertainty intervals are
  available for these estimands.
· RUN-05 tau_test bootstrap CIs: valid within the frozen protocol.
· RUN-05 tau_aligned bootstrap CIs: valid within the frozen
  protocol.
· RUN-06 H3 primary results: valid according to their own audit;
  RUN-06 does not consume tau_train or tau_interaction bootstrap
  distributions.

Note on historical naming: tau_train_S_to_T is a historical name
in the implementation. It does not mean the estimand applies only to
the S_to_T condition — the value is computed per condition from that
condition's own MSE grid.

What is excluded from scientific inference

· tau_train bootstrap CIs — must not be used.
· tau_train bootstrap classifications — must not be used.
· tau_interaction bootstrap CIs — must not be used.
· tau_interaction bootstrap classifications — must not be used.

What is NOT required

· No VAE retraining.
· No φ re-extraction.
· No RUN-04 re-execution.
· No RUN-05 re-execution at this stage.
· No modification of the frozen protocol (exp02_locked.yaml, SHA-256
  112fe0ca...).
· No modification of tau_point.json or mse_grid.json.
· No modification of published v0.2.1 artifacts.

Decision

RUN-05: PARTIAL VALIDITY due to an estimand implementation error.

The error is confined to tau_train and tau_interaction bootstrap
distributions. tau_test and tau_aligned bootstrap distributions
are retained as valid for scientific inference within the frozen
protocol scope.

The RUN-04 point estimates of tau_train and tau_interaction remain
valid as point estimates only. No valid RUN-05 bootstrap uncertainty
intervals are available for these estimands.

This audit record is preserved as part of the EXP-02 documentation.
No retrospective modification of published v0.2.1 artifacts is
performed. The record documents the finding as-is.
