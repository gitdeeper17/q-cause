# EXP-02 — Parameter-Level Splits

**Version:** 0.1
**Date:** 2026-12-19
**Status:** Initial design

## Question

Does a measurement-basis intervention affect representation-transfer
performance in quantum many-body systems?

## Design

Pilot study. 16-configuration grid.

### Grid

- TFIM: 5 configs (h ∈ {0.5, 0.9, 1.0, 1.1, 1.5})
- XXZ: 11 configs (Δ ∈ {0.0, 0.25, ..., 2.5})
- N = 12
- Measurement bases: Z, X, Y, rot (θ = 45°)

### Conditions

- S→S: TFIM → TFIM (within-source)
- S→T: TFIM → XXZ (cross-environment transfer)
- T→T: XXZ → XXZ (within-target)

### Splits per condition

#### S→S
- vae_train: 0.5, 0.9, 1.1 (3)
- development: 1.0 (1)
- held-out: 1.5 (1)

#### S→T
- VAE train: TFIM 0.5, 0.9, 1.1 (3)
- VAE development: TFIM 1.0 (1)
- Target eval: XXZ 2.25, 2.5 (2)

#### T→T
- vae_train: 0.0, 0.25, 0.5, 0.75, 1.25, 1.5, 1.75 (7)
- development: 1.0, 2.0 (2)
- held-out: 2.25, 2.5 (2)

### Ridge development pool

`development_pool = vae_train ∪ development`

### VAE hyperparameters (fixed from EXP-01)

- Architecture: 2-layer MLP (64, 32)
- Latent dimension: d = 8
- Optimizer: Adam, lr = 1e-3
- Epochs: 50
- Batch size: 128

### Bootstrap

- B = 5000
- Paired bootstrap with same indices across cells
- Bootstrap CIs conditional on configuration

### Primary estimand

τ_test(S→T, b; m) = R²_m(Z, Z) − R²_m(Z, b)

for b ∈ {X, Y, rot}, m ∈ held-out (2.25, 2.5).

Bonferroni = 3 within each held-out configuration.

### H3

Simple comparison of Δ_env across conditions.

## Status

Initial design. Corrections will follow.
