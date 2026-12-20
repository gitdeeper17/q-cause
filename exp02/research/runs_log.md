# EXP-02 — RUNS LOG

**Last update:** 2026-12-20
**Numbering:** 6-stage pipeline (revision of checklist_v1_0 → v1.1).

| RUN | Date | Unit | Responsibility | Output | pytest | Status | Report |
|---|---|---|---|---|---|---|---|
| RUN-01 | 2026-12-19 | `run_01_generate_all_bases.py` | Raw snapshots | 64 snapshots + `generation_manifest.json` | — | DONE | `run_01_report.md` |
| RUN-02 | 2026-12-19 | `run_02_train_vaes.py` | VAE training | 8 VAEs + `training_manifest.json` | — | DONE | `run_02_report.md` |
| **RUN-03** | 2026-12-19 | `run_03_extract_phi.py` | φ extraction | 64 φ NPZ + `phi_manifest.json` | **13/13** | **DONE** | `run_03_report.md` |
| **RUN-04** | **2026-12-19** | `run_04_ridge_mse.py` | Ridge + MSE + τ point estimates | 80 MSE + 12 α + 12 probes + τ point estimates | **20/20** | **DONE** | `run_04_report.md` |
| **RUN-05** | 2026-12-19 | `run_05_bootstrap.py` | Bootstrap CIs + Bonferroni | 60 dists + summary + 12 probes | **17/17** | **DONE** | `run_05_report.md` |
| **RUN-06** | 2026-12-19 | `run_06_h3.py` | H3 primary (exploratory deferred) | 6 Δ distributions + primary JSON | **15/15** | **DONE** | `run_06_report.md` |

## Numbering Revision Note
Original `checklist_v1_0.md` proposed 5 stages. The actual pipeline uses 6 stages:

| Old numbering | New numbering | Unit |
|---|---|---|
| — | **03** | `run_03_extract_phi.py` (NEW — φ extraction) |
| 03 | **04** | `run_04_ridge_mse.py` (was `run_03_evaluate_i4.py`) |
| 04 | **05** | `run_05_bootstrap.py` (was `run_04_analyze_bootstrap.py`) |
| 05 | **06** | `run_06_h3.py` (was `run_05_analyze_h3.py`) |

Rationale: φ extraction is a distinct, reusable artefact. Its separate stage avoids
coupling VAE inference with Ridge fitting.

## Locked Design Note
`exp02/config/exp02_locked.yaml` is **unchanged** (SHA-256 recorded in `splits_changelog.md`).
Execution status is tracked here, not in the locked config.
