# EXP-02 — Measurement-Basis Interventions (COMPLETE)

**Status:** RUN-01..RUN-06 DONE. 216 tests passing (3 deselected end_to_end).
**Protocol:** 6-stage pipeline. See `research/runs_log.md`.
**Design:** `config/exp02_locked.yaml` (frozen, SHA-256 `112fe0ca...`).

## Pipeline

| RUN | Unit | Output | pytest | Status |
|---|---|---|---|---|
| RUN-01 | `src/run_01_generate_all_bases.py` | 64 snapshots | — | DONE |
| RUN-02 | `src/run_02_train_vaes.py` | 8 VAEs | — | DONE |
| RUN-03 | `src/run_03_extract_phi.py` | 64 φ | 13/13 | DONE |
| RUN-04 | `src/run_04_ridge_mse.py` | 80 MSE + 12 α + 12 probes | 20/20 | DONE |
| RUN-05 | `src/run_05_bootstrap.py` | 60 dists + summary | 17/17 | DONE |
| RUN-06 | `src/run_06_h3.py` | 6 H3 Δ dists + primary JSON | 15/15 | DONE |

## Scientific Results (locked reading)

### H3 primary: Δ_source = τ_S2T − τ_T2T — 6/6 Positive

| Configuration | Basis | Δ_source | Bonferroni |
|---|---|---|---|
| xxz_2.25 | X | +0.027397 | **Positive** |
| xxz_2.25 | Y | +0.028161 | **Positive** |
| xxz_2.25 | rot | +0.015391 | **Positive** |
| xxz_2.50 | X | +0.037408 | **Positive** |
| xxz_2.50 | Y | +0.037325 | **Positive** |
| xxz_2.50 | rot | +0.020046 | **Positive** |

All Bonferroni-adjusted CIs lie strictly above zero.

### H1-B primary (S→T alone) — Inconclusive after Bonferroni

- `xxz_2.25 / X`: unadjusted CI negative, Bonferroni-adjusted → Inconclusive
- Other 5 cells: Inconclusive before and after Bonferroni
- No stable negative-sign verdict across measurement bases

### Exploratory H3 — DEFERRED

| Contrast | S_heldout | T_heldout | shared |
|---|---|---|---|
| S_to_S vs S_to_T | tfim_1.50 | xxz_2.25, xxz_2.50 | ∅ |
| S_to_S vs T_to_T | tfim_1.50 | xxz_2.25, xxz_2.50 | ∅ |

Pairing impossible without violating the frozen protocol.

## Quick Start

```bash
# Run all tests
pytest exp02/tests/ -q -k "not end_to_end"

# Verify checksums
sha256sum -c exp02/research/checksums_run_03.sha256
sha256sum -c exp02/research/checksums_run_05.sha256
sha256sum -c exp02/research/checksums_run_06.sha256

# Verify locked config unchanged
sha256sum exp02/config/exp02_locked.yaml
# → 112fe0caae8bbf5068e522e2c7de501a8d4e76e704e2d7ba9bb546c4f79714d0
```

Grid

· TFIM: 5 configs — h ∈ {0.5, 0.9, 1.0, 1.1, 1.5}
· XXZ: 11 configs — Δ ∈ {0.0, 0.25, ..., 2.5}
· N = 12
· Bases: Z, X, Y, rot (θ=π/4)

Structure

```
exp02/
├── README.md                    ← this file
├── config/exp02_locked.yaml     ← frozen protocol
├── data/snapshots/              ← 64 raw (RUN-01)
├── artifacts/
│   ├── vae_phi/                 ← 8 VAEs (RUN-02)
│   ├── phi/                     ← 64 φ (RUN-03)
│   └── tau/
│       ├── mse_grid.json        ← 80 MSE (RUN-04)
│       ├── alpha_selection.json
│       ├── tau_point.json
│       ├── bootstrap/           ← 60 dists (RUN-05)
│       │   ├── summary.json
│       │   ├── distributions/
│       │   └── probes/
│       └── h3/                  ← 6 H3 Δ dists (RUN-06)
│           ├── h3_primary.json
│           ├── exploratory_deferred.json
│           ├── distributions/
│           └── run_06_manifest.json
├── research/
│   ├── runs_log.md              ← central tracker
│   ├── run_01..06_report.md
│   ├── run_03/05/06_metadata.json
│   ├── checksums_run_03/05/06.sha256
│   ├── checklist_v1_0.md        ← v1.1
│   ├── test_matrix_v1_0.md      ← v1.1
│   └── splits_table_v0.4.md     ← frozen
├── src/                         ← 12 modules
└── tests/                       ← 11 test files (216 passed)
```

Locked Decisions

· No condition in φ path (reusable across conditions)
· Held-out configs allowed for extraction, forbidden from vae_train
· No VAE retraining after RUN-02
· No Ridge retraining after RUN-04 (bootstrap uses frozen probes)
· No bootstrap re-computation in RUN-06 (element-wise combine only)
· Frozen protocol exp02_locked.yaml unchanged: SHA-256 112fe0ca...

---

© 2026 Samir Baladi · Q-CAUSE EXP-02 v0.2.0
