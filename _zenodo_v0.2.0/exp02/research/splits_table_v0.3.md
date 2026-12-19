# EXP-02 — Parameter-Level Splits

**Version:** 0.3
**Date:** 2026-12-19
**Status:** Revised

## Changes from v0.2

1. **H3: "source-training-regime contrast"**
   S→T and T→T differ in source family, training set size, and
   parameter-space coverage. "Clean source-environment effect" is
   not accurate.

2. **Bootstrap → independent within-cell**
   Acknowledges that different cells may share data.

3. **VAE LOO added as sensitivity check**
   Not a validation result.

4. **XXZ HOLD introduced**
   Reported values `zz_nn=+1` and `maf2_ref=0` at Δ=0 require
   verification.

## Design

[Grid, conditions, splits as in v0.1]

## Primary estimand

  MSE_m(b_tr, b_te) = (1/S) Σ_i (y_m − ŷ_{m,i})²

  τ_test(S→T, b; m) = MSE_m(Z, Z) − MSE_m(Z, b)

## H3 — Source-training-regime contrast

Primary H3: S→T vs T→T

  Δ_source(b; m) = τ_test(S→T, b; m) − τ_test(T→T, b; m)

What it does NOT isolate:
- Source-family identity (TFIM vs XXZ)
- Training-set size
- Parameter-space coverage

## XXZ HOLD

Reported in Δ=0: zz_nn=+1, maf2_ref=0.
Requires verification before data generation.
