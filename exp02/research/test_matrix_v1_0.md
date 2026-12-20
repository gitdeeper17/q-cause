# EXP-02 — Test Matrix v1.0

**Version:** 1.0
**Date:** 2026-12-19
**Status:** Draft

## Gates

### Gate A — Config & Data Integrity

**Files:** `exp02_checks.py`, `test_exp02_checks.py`

- [ ] `exp02_locked.yaml` exists and parses
- [ ] SHA-256 matches recorded value
- [ ] Grid (TFIM 5, XXZ 11, N=12, bases 4) is valid
- [ ] Splits (S→S, S→T, T→T) are consistent
- [ ] No configuration appears in more than one split per condition
- [ ] `eval_reserved` (if used) has no overlap with train/val

### Gate B — Training Invariants

**Files:** `bases.py`, `vae_model.py`, `mse_probe.py`, `tau_estimator.py`, `bootstrap.py`

- [ ] Snapshots for each (config, basis) generated correctly
- [ ] VAE training uses only `vae_train` configs
- [ ] No leakage from target to train
- [ ] MSE per configuration computed correctly
- [ ] τ = MSE(ref) − MSE(intervention)
- [ ] Bootstrap Option B: shared indices across training_basis cells

### Gate C — Analysis Invariants

**Files:** `analysis_helpers.py`, `run_04_analyze_bootstrap.py`, `run_05_analyze_h3.py`

- [ ] τ reported per held-out configuration
- [ ] Bonferroni = 3 within each configuration
- [ ] CIs are conditional measurement-sampling CIs
- [ ] H3 = source-training-regime contrast
- [ ] Exploratory analyses labeled clearly

### Gate D — Unit Tests

**Files:** `test_*.py`

- [ ] `rotation.py` — convention verified (7 tests)
- [ ] `mse_probe.py` — MSE per config (test)
- [ ] `tau_estimator.py` — τ computation (test)
- [ ] `bootstrap.py` — Option B pairing (test)
- [ ] `analysis_helpers.py` — helpers (test)

### Gate E — Integration Tests (v1.1)

**Files:** `test_run_01.py`, etc.

- [x] `run_01_generate_all_bases.py` — 64 snapshots
- [x] `run_02_train_vaes.py` — 8 VAEs
- [x] `run_03_extract_phi.py` — 64 φ files + manifest (NEW)
- [x] `run_04_ridge_mse.py` — MSE grid + τ point estimates (80 MSE, 12 α, 12 probes; 20 tests)
- [x] `run_05_bootstrap.py` — Bootstrap CIs + Bonferroni
- [x] `run_06_h3.py` — H3 primary (exploratory deferred)

> **v1.1 note:** 6-stage pipeline. Old RUN-03/04/05 shifted to 04/05/06.
> See `runs_log.md` for mapping.

## Total tests

**Expected:** ~120 tests across Gates A–E (was ~100 in v1.0; +~20 from φ-extraction layer).

## Status

Draft — pending implementation.
