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
