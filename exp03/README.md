# EXP-03 — Physical Structure and Measurement Dependence of Frozen Quantum Latent Representations

**Status:** CLOSED (2026-12-20) — v1.0, protocol locked
**Released as:** v0.3.0 (PyPI: `q-cause==0.3.0`)
**Locked protocol:** `config/exp03_locked.yaml` (SHA-256 `b6194b45...e159`)
**Runs log:** `research/runs_log.md`

---

## Pipeline

| RUN | Unit | Output | pytest | Status |
|---|---|---|---|---|
| RUN-01 | `src/run_01_characterize.py` | 256 distributions + 256 PR values | 28/28 | DONE |
| RUN-02 | `src/run_02_compare_bases.py` | 256 B1 + 256 B2 + manifest | 39/39 | DONE |
| RUN-03 | `src/run_03_pr_mse.py` | 80 pairs + manifest + CSV | 57/57 | DONE |

**Total tests:** 57/57.

---

## Locked analyses (5/5 executed)

| ID | Description |
|---|---|
| A1 | Distribution of φ across `b_te` |
| A2 | Effective dimension (PR) across `b_te` |
| B1 | Distribution across `b_te` (recomputation) |
| B2 | Effective dimension across `b_te` (recomputation) |
| C1 | PR vs MSE co-variation |

---

## Status

| Component | Status |
|---|---|
| Locked protocol | v1.0 |
| Source modules | 3 |
| Tests | 57/57 passed |
| Artifacts | 9 files |
| Runs | 3 |
| Release | v0.3.0 (PyPI) |

---

**Version:** 1.0 (closed; released as v0.3.0)
**Author:** Samir Baladi
