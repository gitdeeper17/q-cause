# EXP-03 — Runs Log

**Status:** RUN-01 + RUN-02 + RUN-03 COMPLETE — protocol locked.
**Last update:** 2026-12-20

| Stage | Date | Unit | Responsibility | Output | pytest | Status | Report |
|---|---|---|---|---|---|---|---|
| Inventory | 2026-12-20 | (analysis) | Artifact inventory | `inventory_report.md` | — | DONE | `inventory_report.md` |
| Protocol lock | 2026-12-20 | (analysis) | Locked protocol | `config/exp03_locked.yaml` | — | DONE | — |
| Checklist | 2026-12-20 | (analysis) | Pre-execution checklist | `research/checklist_v1_0.md` | — | DONE | — |
| Test matrix | 2026-12-20 | (analysis) | Test matrix | `research/test_matrix_v1_0.md` | — | DONE | — |
| **RUN-01** | **2026-12-20** | `run_01_characterize.py` | A1, A2 (characterize φ) | 256 distributions + 256 PR values | **28/28** | **DONE** | `run_01_report.md` |
| **RUN-02** | **2026-12-20** | `run_02_compare_bases.py` | B1, B2 (recompute + cross-validate) | 256 B1 + 256 B2 + manifest | **39/39** | **DONE** | `run_02_report.md` |
| **RUN-03** | **2026-12-20** | `run_03_pr_mse.py` | C1 (PR vs MSE) | 80 pairs + manifest + CSV | **18/18** | **DONE** | `run_03_report.md` |

**Stage type note:** `Inventory`, `Protocol lock`, `Checklist`, `Test matrix` are not RUNs (no experiment execution). `RUN-01` is the first analysis RUN.

---

## RUN-01 — Summary

| Element | Value |
|---|---|
| Experiment | EXP-03 |
| Protocol | `config/exp03_locked.yaml` (SHA-256 `b6194b45...`) |
| Analyses | A1 (distribution), A2 (effective dimension) |
| Not included | C1 (PR vs MSE — deferred) |
| Configs | 16 (5 TFIM + 11 XXZ) |
| Matrices | 256 (16 × 4 b_tr × 4 b_te) |
| Outputs | `distributions.json`, `effective_dim.json`, `run_01_manifest.json` |
| PR range | [1.0009, 4.9086] |
| NaN / Inf | 0 / 0 |
| pytest | 28/28 passed |

---

## Pending (next)

| Action | Status |
|---|---|
| `RUN-04` | PENDING (no committed scope) |

---

## Notes

- `exp03_locked.yaml`: LOCKED. Protocol locked: true.
- No EXP-01/EXP-02 modification.
- No v0.3.0 release commitment.
