# EXP-02 — Splits Design Changelog

**Correction is the essence of scientific research.**

## Version history

| Version | Date | Key change | Status |
|---------|------|------------|--------|
| v0.1 | 2026-12-19 | Initial design | Superseded |
| v0.2 | 2026-12-19 | MSE/MAE, ridge_development_pool, H3 interaction | Superseded |
| v0.3 | 2026-12-19 | H3 source-training-regime, Bootstrap independent, VAE LOO, XXZ HOLD | Superseded |
| v0.4 | 2026-12-19 | H3 final, Bootstrap Option B, VAE LOO deferred, XXZ HOLD resolved | **FROZEN** |

## Corrections

### v0.1 → v0.2

1. **R² per configuration → MSE per configuration**
   R² = 1 − SS_res/SS_tot. For single target per config, SS_tot = 0.
   R² is undefined. Replaced by MSE.

2. **development_pool → ridge_development_pool**
   Defined as union: vae_train ∪ development.

3. **H3 → interaction contrast**

4. **Bootstrap → independent within-cell**

### v0.2 → v0.3

5. **H3 interpretation corrected**
   "Source-training-regime contrast" (was "clean source-environment effect").

6. **VAE LOO added as sensitivity check**

7. **XXZ HOLD introduced**
   Reported zz_nn=+1, maf2_ref=0 at Δ=0.

### v0.3 → v0.4

8. **Bootstrap → Option B (shared test datasets)**

9. **VAE LOO deferred**

10. **XXZ HOLD resolved**
    Verified: no zz_nn=+1, no maf2_ref=0.
    Actual: Δ=0 → maf2_ref=0.1667, zz_nn_ref=−0.4147.

11. **Data contract verified**

## v0.4.1 — 2026-12-19 — Execution numbering (no design change)

- Numbering: 5-stage → 6-stage pipeline.
- Inserted `RUN-03 = extract_phi` between VAE training and Ridge.
- Old RUN-03/04/05 (evaluate_i4 / bootstrap / h3) shifted to RUN-04/05/06.
- `exp02_locked.yaml`: **unchanged** (design parameters and splits frozen).
- Execution status tracked in `runs_log.md`, not in locked config.
- No design parameter changed.

### Locked File Fingerprint
- `exp02/config/exp02_locked.yaml`:
  `sha256 = 112fe0caae8bbf5068e522e2c7de501a8d4e76e704e2d7ba9bb546c4f79714d0`
  (frozen — not modified by RUN-01..RUN-03)

---

## v0.4.3 — 2026-12-19 — RUN-05 execution status (no design change)

- RUN-05 (bootstrap CIs) complete: 60 distributions, B=5000.
- `exp02_locked.yaml` unchanged (SHA-256 `112fe0ca...`).
- No design parameter changed.
- Execution status tracked in `runs_log.md`.

---

## v0.4.4 — 2026-12-19 — RUN-06 execution status (no design change)

- RUN-06 (H3 primary) complete: 6 Δ distributions, B=5000.
- Exploratory contrasts deferred (disjoint held-out).
- `exp02_locked.yaml` unchanged (SHA-256 `112fe0ca...`).
- No design parameter changed.
- Execution status tracked in `runs_log.md`.

---

## Files

| File | Version | Status |
|------|---------|--------|
| splits_table_v0.1.md | v0.1 | Superseded |
| splits_table_v0.2.md | v0.2 | Superseded |
| splits_table_v0.3.md | v0.3 | Superseded |
| splits_table_v0.4.md | v0.4 | **FROZEN** |
| splits_changelog.md | — | This file |
