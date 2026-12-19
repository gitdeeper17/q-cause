# EXP-01 Execution Summary

**Date:** 2026-12-18
**Status:** ✅ COMPLETE — Strong Negative Result (both arms)

## Result

- **47 / 48 items PASS** (E02 BLOCKED — documented gap)
- **198 tests PASS**, **1 skipped**, **0 failed**

## By Gate

| Gate | Items | Status |
|---|---:|---|
| A — Config & Data Integrity | 8/8 | PASS |
| B — Training Invariants | 14/14 | PASS |
| C — Analysis Invariants | 15/15 | PASS |
| D — Unit Tests | 5/5 | PASS |
| E — Integration Tests | 5/6 | PASS (E02 BLOCKED) |

## Blocked Item

- **E02** — Known-null test (**BLOCKED** — `minimum_sst` unresolved, documented gap).

## Code Delivered

**Modules** (`exp01/src/`): 9 files.
**Tests** (`exp01/tests/`): 11 files, 198 passing.

## Documents

- `PROJECT.md` — full charter + Execution Status.
- `exp01/research/checklist_v1_0.md` — Pre-execution Checklist.
- `exp01/research/test_matrix_v1_0.md` — Test Matrix (48 items).
- `run_log.json` — execution log.
- `EXECUTION_SUMMARY.md` — this file.
- `paper/` — Research paper (Q-CAUSE / EXP-01).

## Scientific Result

**Classification:** Strong negative (both arms).

### Detailed classification

| Metric | primary_raw | sign_invariant |
|---|---|---|
| Positive | false | false |
| Strong Negative ABS | true | true |
| Strong Negative AND | true | false |

### R² summary

| Model | primary_raw | sign_invariant |
|---|---|---|
| φ | -0.203 | -0.005 |
| random_φ | -0.154 | -0.031 |
| symmetry_structure | +0.041 | +0.220 |
| zz_raw | +0.099 | +0.099 |

**Interpretation:** VAE on TFIM does not transfer to XXZ at N=12. `zz_raw` and `symmetry_structure` outperform φ. Strong negative result.

**Gates:** A (PASS), B (PASS), C (PASS), D (PASS), E (PASS 5/6, E02 BLOCKED).

---

## EXP-02 — Execution Summary (in progress)

**Date:** 2026-12-19
**Status:** 3 / 6 stages complete

| Stage | Unit | Output | pytest | Status |
|---|---|---|---|---|
| RUN-01 | `run_01_generate_all_bases.py` | 64 snapshots + manifest | — | DONE |
| RUN-02 | `run_02_train_vaes.py` | 8 VAEs + manifest | — | DONE |
| RUN-03 | `run_03_extract_phi.py` | 64 φ + manifest | **13/13** | DONE |
| RUN-04 | `run_04_ridge_mse.py` | MSE grid + τ | — | PENDING |
| RUN-05 | `run_05_bootstrap.py` | CIs + Bonferroni | — | PENDING |
| RUN-06 | `run_06_h3.py` | H3 + tables | — | PENDING |

**Total exp02 tests:** 166 passed (48.18s).

**Frozen protocol:** `exp02/config/exp02_locked.yaml` (SHA-256 `112fe0ca...`, unchanged).

**Artifacts verified:**
- 64 φ NPZ — 67/67 SHA-256 OK
- `phi_manifest.json` `n_entries = 64`
- Splits honoured: held-out extraction allowed, forbidden from `vae_train`
- Coverage: 64/64 (missing=0, extra=0)

**Reports:**
- `exp02/research/run_01_report.md`
- `exp02/research/run_02_report.md`
- `exp02/research/run_03_report.md`
- `exp02/research/runs_log.md`
- `exp02/research/checksums_run_03.sha256`
- `exp02/research/run_03_metadata.json`

**Numbering:** 5-stage → 6-stage (RUN-03 inserted as φ extraction).
See `exp02/research/splits_changelog.md` v0.4.1.
