# EXP-03 — Physical Structure and Measurement Dependence of Frozen Quantum Latent Representations

**Status:** CLOSED (2026-12-20) — v1.0, protocol locked
**Released as:** v0.3.0 (PyPI: `q-cause==0.3.0`)
**Date opened:** 2026-12-19
**Date closed:** 2026-12-20
**Prerequisites:** EXP-01 (complete), EXP-02 (complete)
**Locked protocol:** `config/exp03_locked.yaml` (SHA-256 `b6194b45...e159`)
**Runs log:** `research/runs_log.md`

---

## Purpose

This directory is the complete record of EXP-03: an analysis of the physical
structure and measurement dependence of frozen quantum latent representations.

**Short description:** Effective Dimension & MSE Co-variation.

The locked protocol (`config/exp03_locked.yaml`, v1.0) defines five locked
analyses — A1, A2, B1, B2, C1 — executed through three RUNs.

---

## Scope clarification

The earlier planning label "zero-shot transfer" for EXP-03 does not describe
the executed scope. The final locked protocol (v1.0) defines EXP-03 as an
analysis of physical structure and measurement dependence in frozen latent
representations, covering A1, A2, B1, B2, and C1. This is a scope
clarification, not a claim that a separate zero-shot transfer study was
completed or formally cancelled.

---

## Pipeline

| RUN | Unit | Output | pytest | Status |
|---|---|---|---|---|
| RUN-01 | `src/run_01_characterize.py` | 256 distributions + 256 PR values | 28/28 | DONE |
| RUN-02 | `src/run_02_compare_bases.py` | 256 B1 + 256 B2 + manifest | 39/39 | DONE |
| RUN-03 | `src/run_03_pr_mse.py` | 80 pairs + manifest + CSV | 57/57 | DONE |

**Total tests:** 57/57 (28 RUN-01 + 11 RUN-02 + 18 RUN-03).

---

## Locked analyses (5/5 executed)

| ID | Description | Output |
|---|---|---|
| A1 | Distribution of φ across `b_te` | 256 distributions (mean + covariance + n) |
| A2 | Effective dimension (PR) across `b_te` | 256 PR values + eigenvalues |
| B1 | Distribution across `b_te` (recomputation) | 256 B1 + cross-validation (0 mismatches) |
| B2 | Effective dimension across `b_te` (recomputation) | 256 B2 + cross-validation (0 mismatches) |
| C1 | PR vs MSE co-variation | 80 pairs (5 condition/config × 16 b_tr/b_te) |

---

## Coverage

- **Configs:** 16 (5 TFIM + 11 XXZ)
- **b_tr:** 4 (Z, X, Y, rot)
- **b_te:** 4 (Z, X, Y, rot)
- **Matrices:** 256 (16 × 4 × 4)
- **C1 held-out:** 3 unique configs (`tfim_1.50`, `xxz_2.25`, `xxz_2.50`),
  5 condition/config pairs, 80 pairs total

---

## Structure

```

exp03/
├── README.md                    # this file
├── conftest.py                  # pytest configuration
├── config/
│   └── exp03_locked.yaml        # locked protocol v1.0
├── data/                        # (empty — reserved)
├── artifacts/
│   ├── distributions.json       # 256 entries (RUN-01)
│   ├── effective_dim.json       # 256 entries (RUN-01)
│   ├── b1_comparison.json       # 256 entries (RUN-02)
│   ├── b2_pr_comparison.json    # 256 entries (RUN-02)
│   ├── c1_pr_mse_pairs.json     # 80 entries (RUN-03)
│   ├── c1_pr_mse_pairs.csv      # 80 entries (RUN-03, LF)
│   ├── run_01_manifest.json
│   ├── run_02_manifest.json
│   └── run_03_manifest.json
├── src/
│   ├── run_01_characterize.py
│   ├── run_02_compare_bases.py
│   └── run_03_pr_mse.py
├── tests/
│   ├── test_run_01.py           # 28 tests
│   ├── test_run_02.py           # 11 tests
│   └── test_run_03.py           # 18 tests
└── research/
├── run_01_report.md
├── run_02_report.md
├── run_03_report.md
├── run_03_scope.md
├── runs_log.md
├── checklist_v1_0.md
├── test_matrix_v1_0.md
├── exploration.md
├── inventory_report.md
└── inventory_raw.txt

```

---

## Status

| Component | Status |
|---|---|
| Research question | **CLOSED** (2026-12-20) |
| Locked protocol | **v1.0** (`config/exp03_locked.yaml`) |
| Source modules | **3** (`src/run_01..run_03`) |
| Tests | **57/57** passed |
| Data | reserved (no new data generated) |
| Artifacts | **9** files (JSON, CSV, manifests) |
| Runs | **3** (RUN-01, RUN-02, RUN-03) |
| Release | **v0.3.0** (PyPI: `q-cause==0.3.0`) |

---

## Non-commitments

- No new VAE training
- No snapshot generation
- No modification to EXP-01/EXP-02 frozen artifacts
- No statistical hypothesis tests, no p-values, no significance claims
- No causal or predictive claims
- No thresholds
- Exploratory analyses (A3, C2, C3) deferred
- Excluded analyses (N1–N9) not executed

---

## Next steps

EXP-03 is **CLOSED**. No successor RUN is committed by EXP-03.

Options:
- **RUN-04** — would require a lock amendment (`exp03_locked.yaml` → v1.1 or v2.0)
- **Release** — v0.3.0 released on PyPI (2026-12-21)
- **Audit** — independent verification of EXP-03 outputs

---

**Version:** 1.0 (closed; released as v0.3.0)
**Author:** Samir Baladi
