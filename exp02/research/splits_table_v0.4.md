# EXP-02 — Parameter-Level Splits

**Version:** 0.4
**Date:** 2026-12-19
**Status:** FROZEN

## Changes from v0.3

1. **XXZ HOLD resolved**
   `raw_ref/` verified: no `zz_nn=+1`, no `maf2_ref=0`.
   Actual values: Δ=0 → maf2_ref=0.1667, zz_nn_ref=−0.4147.
   All 16 configurations match.

2. **Bootstrap → Option B (shared test datasets)**
   Snapshots generated per (config, test_basis), reused across
   training_basis cells. Bootstrap at (config, test_basis) level.

3. **VAE LOO deferred**
   Not part of EXP-02.

4. **Data contract verified**
   `snapshots_reader.py` confirms phi_s_only, maf2 exclusion,
   weak labels separate, splits 4 values, eval_reserved no overlap.

## Design (final)

### Grid
- TFIM: 5 configs (h ∈ {0.5, 0.9, 1.0, 1.1, 1.5})
- XXZ: 11 configs (Δ ∈ {0.0, 0.25, ..., 2.5})
- N = 12
- Bases: Z, X, Y, rot (θ=45°)

### Splits per condition
- S→S: vae_train 3, development 1, held-out 1
- S→T: VAE train TFIM 3, dev TFIM 1, target eval XXZ 2
- T→T: vae_train 7, development 2, held-out 2

### Ridge development pool
`ridge_development_pool = vae_train ∪ development`

### VAE hyperparameters (fixed from EXP-01)
- 2-layer MLP (64, 32), d=8, Adam, lr=1e-3, 50 epochs, batch=128

### Bootstrap
- Snapshots per (config, test_basis): 2000
- Shared across training_basis cells
- Bootstrap at (config, test_basis) level

### Primary estimand
τ_test(S→T, b; m) = MSE_m(Z, Z) − MSE_m(Z, b)
- Bonferroni = 3 within each held-out configuration
- Conditional measurement-sampling CIs

### H3
Primary: S→T vs T→T (source-training-regime contrast).
Exploratory: S→S comparisons.

## Status
**Frozen. Ready for implementation.**

---

## τ_interaction — sign convention (clarification)

τ_interaction is defined as:

  τ_int = MSE_train + MSE_test - MSE_ref - MSE_aligned

where:
  MSE_ref     = MSE(Z, Z)
  MSE_train   = MSE(b, Z)
  MSE_test    = MSE(Z, b)
  MSE_aligned = MSE(b, b)

Sign convention:
  τ_int > 0  →  aligned is better than the additive expectation
                (positive interaction; aligned helps more than expected)
  τ_int < 0  →  aligned is worse than the additive expectation
                (negative interaction; aligned hurts more than expected)
  τ_int = 0  →  no interaction (aligned equals additive expectation)

**Note:** This convention is consistent with τ_test, τ_train, τ_aligned
(all positive when the intervention is better than the reference).
