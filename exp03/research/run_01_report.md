# EXP-03 — RUN-01 Report: Characterize φ (A1 + A2)

**Version:** 1.0
**Date:** 2026-12-20
**Status:** COMPLETE
**Predecessors:** Protocol lock, checklist, test matrix
**Successor:** RUN-02 (B1, B2) — pending

---

## Scope

RUN-01 executes **two locked analyses**:

- **A1** — distribution of φ per (config, b_tr, b_te):
  mean (8,), covariance (8, 8), n=2000.
- **A2** — effective dimension (PR + eigenvalues).

**Not included in RUN-01:**

- **B1** (distribution across b_te) — deferred to RUN-02
- **B2** (PR across b_te) — deferred to RUN-02
- **C1** (PR vs MSE) — deferred to RUN-03

No MSE analysis. No cross-b_te comparison. No statistical inference.

---

## Inputs

| Artefact | Path | Count |
|---|---|---:|
| φ NPZ | `exp02/artifacts/phi/{b_tr}/{family}/{cid}.npz` | 64 |
| φ matrices | (64 × 4 b_te) | 256 |
| Locked protocol | `exp03/config/exp03_locked.yaml` | 1 |

**Protocol SHA-256:**
`b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159`

---

## Outputs

| Artefact | Path | Size | Count |
|---|---|---:|---:|
| distributions.json | `exp03/artifacts/distributions.json` | 696 KB | 256 entries |
| effective_dim.json | `exp03/artifacts/effective_dim.json` | 88 KB | 256 entries |
| run_01_manifest.json | `exp03/artifacts/run_01_manifest.json` | 1.1 KB | 1 |

---

## Methodology

### A1 — Distribution

For each (config, b_tr, b_te), compute from the 2000 encoder outputs μ:

- `mean` (8,) — per-dimension mean across snapshots
- `covariance` (8, 8) — sample covariance across snapshots
- `n = 2000`

These are descriptive statistics of encoder outputs — **not** posterior
covariance estimates (logvar not stored).

### A2 — Effective dimension

```

PR = (Σ λ_i)² / Σ λ_i², i = 1..8

```

where λ_i are eigenvalues of the covariance matrix.

**Range:** [1, 8].
**Interpretation:** variance structure measure — not "the number of
independent physical dimensions".

**Edge case:** if all eigenvalues are zero (zero covariance), PR is
defined as 0.0 (no NaN/Inf). No zero-covariance matrices occur in
RUN-01.

---

## Verification

| Check | Result |
|---|---|
| Configs | 16 (5 TFIM + 11 XXZ) |
| b_tr | 4 (Z, X, Y, rot) |
| b_te | 4 (Z, X, Y, rot) |
| Matrices | 256 |
| Distributions | 256 |
| Effective dims | 256 |
| PR range | `[1.0009, 4.9086]` |
| NaN | 0 |
| Inf | 0 |
| PR = 0 | 0 |
| Covariance symmetric | ✅ |
| Keys match (dist vs ed) | ✅ |
| pytest | 28/28 |

---

## Manifest

| Field | Value |
|---|---|
| run | RUN-01 |
| experiment | EXP-03 |
| protocol_version | 1.0 |
| protocol_sha256 | `b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159` |
| date_utc | 2026-12-20T15:04:28.607841+00:00 |
| n_configs | 16 |
| n_matrices | 256 |
| distributions.json SHA-256 | `7e7fdd7078230e682d36b777869e5fdaa62555cce4d6baeaafbcee3423804ee0` |
| effective_dim.json SHA-256 | `73e37652b0851fef025faac6866e45f82af1d705ab6df151ec2d216e9769e089` |

---

## Artifacts Integrity

| Artefact | SHA-256 |
|---|---|
| `exp03_locked.yaml` | `b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159` |
| `distributions.json` | `7e7fdd7078230e682d36b777869e5fdaa62555cce4d6baeaafbcee3423804ee0` |
| `effective_dim.json` | `73e37652b0851fef025faac6866e45f82af1d705ab6df151ec2d216e9769e089` |

All three verified against the manifest.

---

## Locked Decisions Honoured

- ✅ No VAE retraining
- ✅ No snapshot generation
- ✅ No EXP-01/EXP-02 artifact modification
- ✅ Protocol SHA-256 verified before execution
- ✅ Coverage verified (16 × 4 × 4 = 256)
- ✅ No output written before verification passed
- ✅ C1 (PR vs MSE) deferred to RUN-03

---

## Notes

- φ = encoder μ (not z); logvar not stored.
- Operational basis: X → −X, Y → −Y, rot → (Z−X)/√2.
- Unit of analysis: configuration (not snapshot).
- PR is not "the number of independent physical dimensions" — it is a
  variance structure measure.

---

## Next

- **RUN-02:** B1 (distribution across b_te) + B2 (PR across b_te) —
  within-encoder comparison.
- **RUN-03:** C1 (PR vs MSE) — coverage-limited diagnostic.

---

**Author:** Samir Baladi
**Date:** 2026-12-20
