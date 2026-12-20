# EXP-03 — Pre-Execution Checklist (v1.0)

**Status:** LOCKED
**Date:** 2026-12-20
**Protocol:** `config/exp03_locked.yaml` (LOCKED)
**Reference:** `research/inventory_report.md` (COMPLETE)

---

## 0. Protocol Lock

- [x] `config/exp03_locked.yaml` exists
- [x] `status: LOCKED`
- [x] `protocol_locked: true`
- [x] `analyses_executed: false`
- [x] YAML parses without error (`yaml.safe_load` OK)
- [x] `exp03_locked.yaml` SHA-256: `b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159`


---

## 1. Artifacts (read-only inputs, verified)

- [x] φ NPZ — 64 files at `exp02/artifacts/phi/{b_tr}/{family}/{cid}.npz`
- [x] φ matrices — 256 total (64 × 4), shape `(2000, 8) float32`
- [x] Snapshot NPZ — 64 files at `exp02/data/snapshots/{b_te}/{cid}.npz`
- [x] Snapshot shape — `(2000, 12) int8`, 0 errors
- [x] raw_ref — 16 configs, 5 observables (config-level scalars)
- [x] MSE grid — 80 values
- [x] τ point estimates — 60 values
- [x] H3 primary — 6/6 Positive, VALID
- [x] VAEs — 8 files

---

## 2. Inherited Constraints (verified)

- [x] EXP-01 locked protocol unchanged
- [x] EXP-02 locked protocol unchanged (SHA-256 `112fe0ca...`)
- [x] RUN-05 audit record documented
- [x] `tau_train` bootstrap CIs excluded
- [x] `tau_interaction` bootstrap CIs excluded
- [x] Unit of analysis = configuration (not snapshot)
- [x] Identifiability: no cross-encoder coordinate comparison
- [x] Snapshot pairing: none across bases (distinct RNG seeds)

---

## 3. Documentation Caveats (recorded)

- [x] φ = encoder μ (not z); logvar not stored
- [x] Operational basis: X → −X, Y → −Y, rot → (Z−X)/√2
- [x] Pseudo-replication: config-level observables
- [x] H3: operational claim only, not mechanism

---

## 4. Analysis Scope (LOCKED)

### Primary descriptive (LOCKED)

- [x] A1 — Distribution of φ per (config, b_tr, b_te)
- [x] A2 — Effective dimension per (config, b_tr, b_te)
- [x] B1 — Distribution of φ across b_te
- [x] B2 — Effective dimension across b_te

### Secondary diagnostic (LOCKED, coverage-limited)

- [x] C1 — Effective dimension vs MSE

### Exploratory / deferred (NOT LOCKED)

- [ ] A3 — MI with observables
- [ ] C2 — MI with ŷ
- [ ] C3 — Distribution of φ vs MSE

### Excluded

- [x] N1–N9 (per inventory_report.md §12.2)

---

## 5. Definitions (LOCKED)

- [x] Distribution of φ = mean (8,) + covariance (8,8) + n=2000
- [x] Effective dimension = Participation Ratio (PR = (Σλ)²/Σλ²)
- [x] MI = NOT part of EXP-03 v1.0 (deferred)

---

## 6. Hypotheses (descriptive, not statistical)

- [x] H1 — Measurement dependence (descriptive)
- [x] H2 — Transfer association (descriptive)
- [x] No p-values, no thresholds, no causal claims

---

## 7. Pre-Execution Gates

| Gate | Status | Note |
|---|---|---|
| Protocol locked | ✅ | `protocol_locked: true` |
| Artifacts verified | ✅ | inventory complete |
| Definitions locked | ✅ | mean + cov + PR |
| Scope locked | ✅ | A1, A2, B1, B2, C1 |
| Exclusions documented | ✅ | N1–N9 |
| Unit of analysis | ✅ | configuration |
| No new training | ✅ | per inherited constraints |
| No artifact modification | ✅ | read-only |

---

## 8. Ready for Execution?

**Pending:**

- [ ] `checklist_v1_0.md` (this file) — finalized
- [ ] `test_matrix_v1_0.md` — drafted
- [ ] `src/run_01_*.py` — implemented
- [ ] `tests/test_run_01.py` — implemented
- [ ] Execution

**Status:** `protocol_locked: true`, `analyses_executed: false`.

**Next:** Draft `test_matrix_v1_0.md`, then implement `src/` and `tests/`.

---

**Author:** Samir Baladi
**Date:** 2026-12-20
