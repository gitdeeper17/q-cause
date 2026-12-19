# EXP-02 — Parameter-Level Splits

**Version:** 0.2
**Date:** 2026-12-19
**Status:** Revised

## Changes from v0.1

1. **R² per configuration → MSE per configuration**
   R² is undefined for a single target per configuration (SS_tot = 0).
   Replaced by MSE.

2. **development_pool → ridge_development_pool**
   Defined as union: `ridge_development_pool = vae_train ∪ development`.

3. **H3 → interaction contrast**
   Δ_env(b; c₁, c₀) = τ_test(c₁, b) − τ_test(c₀, b)

4. **Bootstrap → independent within-cell**
   Paired snapshot indices are not justified: measurements in different
   bases have different distributions.

## Design

[Grid, conditions, splits as in v0.1]

## Primary estimand

For each configuration m and each cell (b_tr, b_te):

  MSE_m(b_tr, b_te) = (1/S) Σ_i (y_m − ŷ_{m,i})²

  τ_test(S→T, b; m) = MSE_m(Z, Z) − MSE_m(Z, b)

Bonferroni = 3 within each held-out configuration.

## H3

Δ_env(b; c₁, c₀) = τ_test(c₁, b) − τ_test(c₀, b)

## Bootstrap

Independent within-cell bootstrap.
B = 5000. Conditional on configuration.
CIs quantify measurement-sampling uncertainty.
