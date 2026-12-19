# EXP-02 — Pre-Execution Checklist v1.0

**Version:** 1.0
**Date:** 2026-12-19
**Status:** Draft

## Revision Note — v1.1 (2026-12-19)

The original v1.0 numbered 5 stages (RUN-01..RUN-05). The actual implementation uses
6 stages (RUN-01..RUN-06), inserting φ extraction as RUN-03 (after VAE training,
before Ridge). No design parameter changed. See `runs_log.md` for the full mapping.

### Code — v1.1
- [x] `run_01_generate_all_bases.py`
- [x] `run_02_train_vaes.py`
- [x] `run_03_extract_phi.py`          ← NEW (was not in v1.0)
- [ ] `run_04_ridge_mse.py`            ← was `run_03_evaluate_i4.py`
- [x] `run_05_bootstrap.py`            ← was `run_04_analyze_bootstrap.py`
- [x] `run_06_h3.py`                   ← was `run_05_analyze_h3.py`

### Tests — v1.1
- [x] `test_run_01.py`
- [x] `test_run_02.py`
- [x] `test_run_03.py`
- [ ] `test_run_04.py`
- [x] `test_run_05.py`
- [x] `test_run_06.py`

---

## 1. Configuration

- [ ] `exp02/config/exp02_locked.yaml` created and locked
- [ ] `exp02_locked.yaml` SHA-256 recorded
- [ ] `splits_table_v0.4.md` frozen
- [ ] `splits_changelog.md` complete

## 2. Grid

- [ ] TFIM: 5 configs — {0.5, 0.9, 1.0, 1.1, 1.5}
- [ ] XXZ: 11 configs — {0.0, 0.25, ..., 2.5}
- [ ] N = 12
- [ ] Bases: Z, X, Y, rot (θ = 45°)

## 3. Splits

- [ ] S→S: vae_train 3, development 1, held-out 1
- [ ] S→T: VAE train TFIM 3, dev TFIM 1, target eval XXZ 2
- [ ] T→T: vae_train 7, development 2, held-out 2
- [ ] Ridge development pool = union

## 4. Rotation

- [ ] Convention: O(θ) = cos(θ)Z + sin(θ)X, U(θ) = exp(−iθY/2)
- [ ] `rotation.py` implemented
- [ ] `test_rotation.py` passed
- [ ] Convention verified numerically

## 5. Data

- [ ] `raw_ref/` copied from EXP-01 (16 files verified)
- [ ] `exp01/data/raw_ref/` inspected — XXZ HOLD resolved
- [ ] `exp02/data/snapshots/` will be generated

## 6. Code

- [ ] `exp02_checks.py` — Gate A
- [ ] `bases.py` — basis-specific snapshots
- [ ] `vae_model.py` — VAE
- [ ] `mse_probe.py` — Ridge MSE
- [ ] `tau_estimator.py` — τ
- [ ] `bootstrap.py` — Option B
- [ ] `analysis_helpers.py` — helpers
- [ ] `run_01_generate_all_bases.py`
- [ ] `run_02_train_vaes.py`
- [ ] `run_03_evaluate_i4.py`
- [ ] `run_04_analyze_bootstrap.py`
- [ ] `run_05_analyze_h3.py`

## 7. Tests

- [ ] `test_rotation.py`
- [ ] `test_exp02_checks.py`
- [ ] `test_bases.py`
- [ ] `test_vae_model.py`
- [ ] `test_mse_probe.py`
- [ ] `test_tau_estimator.py`
- [ ] `test_bootstrap.py`
- [ ] `test_analysis_helpers.py`
- [ ] `test_run_01.py`

## 8. Pre-lock checks

- [ ] `EXP01-MF-001` documented (CHANGELOG.md)
- [ ] XXZ HOLD resolved
- [ ] Data contract verified
- [ ] All tests pass
- [ ] `exp02_locked.yaml` SHA-256 recorded

## 9. Lock

- [ ] `exp02_locked.yaml` frozen
- [ ] `checklist_v1_0.md` signed
- [ ] Ready for data generation

## Status

Draft — pending completion of all items.
