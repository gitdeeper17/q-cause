# EXP-03 — RUN-02 Report: B1 + B2 Cross-b_te Comparison

**Version:** 1.0
**Date:** 2026-12-20
**Status:** COMPLETE
**Predecessors:** RUN-01 (A1 + A2 characterization)
**Successor:** RUN-03 (C1 — PR vs MSE) — pending

---

## Scope

RUN-02 executes **two locked analyses** from the analysis scope:

- **B1** — distribution of φ across `b_te` (within same encoder, same config)
- **B2** — effective dimension (PR) across `b_te` (within same encoder, same config)

**Method:** recomputation from φ + cross-validation against RUN-01 artifacts.

**Not included in RUN-02:**
- **C1** (PR vs MSE) — deferred to RUN-03

No statistical inference. No causal claims. No new training. No
snapshot generation.

---

## Method

**Recomputation:**
- B1 uses `compare_distributions_across_b_te(cid, b_tr)` — recomputes
  distribution (mean + covariance + n) from φ for each `b_te ∈ {Z, X, Y, rot}`.
- B2 uses `compare_PR_across_b_te(cid, b_tr)` — recomputes PR from φ
  for each `b_te ∈ {Z, X, Y, rot}`.

**Cross-validation:**
- B1 results compared to RUN-01 `distributions.json` (mean, covariance, n)
- B2 results compared to RUN-01 `effective_dim.json` (PR)
- Tolerance: `np.allclose(..., atol=1e-6)`

**This is NOT a replication.** RUN-02 uses the same frozen φ, same
algorithms, same configuration coverage. It is a recomputation +
cross-validation check.

---

## Inputs

| Artefact | Path | Count |
|---|---|---:|
| φ NPZ | `exp02/artifacts/phi/{b_tr}/{family}/{cid}.npz` | 64 |
| φ matrices | (64 × 4 b_te) | 256 |
| RUN-01 distributions | `exp03/artifacts/distributions.json` | 256 entries |
| RUN-01 effective_dim | `exp03/artifacts/effective_dim.json` | 256 entries |
| Locked protocol | `exp03/config/exp03_locked.yaml` | 1 |

**Protocol SHA-256:**
`b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159`

---

## Outputs

| Artefact | Path | Size | Count |
|---|---|---:|---:|
| b1_comparison.json | `exp03/artifacts/b1_comparison.json` | 696 KB | 256 entries |
| b2_pr_comparison.json | `exp03/artifacts/b2_pr_comparison.json` | 9.2 KB | 256 entries |
| run_02_manifest.json | `exp03/artifacts/run_02_manifest.json` | 1.1 KB | 1 |

---

## Coverage

| Element | Count |
|---|---:|
| Configurations | 16 (5 TFIM + 11 XXZ) |
| b_tr (training basis) | 4 (Z, X, Y, rot) |
| b_te (test basis) | 4 (Z, X, Y, rot) |
| Groups (config × b_tr) | 64 |
| B1 results (groups × b_te) | 256 |
| B2 results (groups × b_te) | 256 |

---

## Cross-Validation

| Check | Result |
|---|---|
| `b1_comparison.json` ↔ `distributions.json` (mean) | 0 mismatches |
| `b1_comparison.json` ↔ `distributions.json` (covariance) | 0 mismatches |
| `b1_comparison.json` ↔ `distributions.json` (n) | 0 mismatches |
| `b2_pr_comparison.json` ↔ `effective_dim.json` (PR) | 0 mismatches |
| Tolerance | `atol = 1e-6` |

**Cross-validation PASSED — 0 mismatches.**

---

## Deterministic Equivalence

**`b1_comparison.json` SHA-256:**
`7e7fdd7078230e682d36b777869e5fdaa62555cce4d6baeaafbcee3423804ee0`

**`distributions.json` SHA-256 (RUN-01):**
`7e7fdd7078230e682d36b777869e5fdaa62555cce4d6baeaafbcee3423804ee0`

**Byte-identical.** The two files have the same content — same mean,
same covariance, same n, same JSON structure. This is the expected
outcome of recomputing the same function on the same input with the
same ordering.

**Note:** `b1_comparison.json` and `distributions.json` are separate
files representing different stages (RUN-02 output vs RUN-01 output).
They are both preserved for stage separation and audit integrity. Git's
content-addressable storage may store them in a single blob — this does
not duplicate 700 KB in the repository.

**This is NOT a replication.** Both stages use the same frozen φ, same
algorithms, same ordering. The byte-identity confirms the recomputation
is deterministic and correct.

---

## Verification

| Check | Result |
|---|---|
| Configs | 16 (5 TFIM + 11 XXZ) |
| b_tr | 4 (Z, X, Y, rot) |
| b_te | 4 (Z, X, Y, rot) |
| Groups | 64 |
| B1 results | 256 |
| B2 results | 256 |
| Cross-validation mismatches | 0 |
| pytest (combined) | 39/39 |
| pytest (RUN-01) | 28/28 |
| pytest (RUN-02) | 11/11 |

---

## Manifest

| Field | Value |
|---|---|
| run | RUN-02 |
| experiment | EXP-03 |
| protocol_version | 1.0 |
| protocol_sha256 | `b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159` |
| date_utc | 2026-12-20T15:20:31.083204+00:00 |
| method | recomputed from φ + cross-validated against RUN-01 artifacts |
| n_configs | 16 |
| n_groups | 64 |
| n_b1 | 256 |
| n_b2 | 256 |
| cross_validation.b1_vs_distributions_json | atol=1e-06, mismatches=0 |
| cross_validation.b2_vs_effective_dim_json | atol=1e-06, mismatches=0 |
| files.b1_comparison.json SHA-256 | `7e7fdd7078230e682d36b777869e5fdaa62555cce4d6baeaafbcee3423804ee0` |
| files.b2_pr_comparison.json SHA-256 | `b76f00a0ad9a8413c6d5ab162504049cc1531ee29f80e15e65b7652f2b42635c` |

---

## Artifacts Integrity

| Artefact | SHA-256 |
|---|---|
| `exp03_locked.yaml` | `b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159` |
| `b1_comparison.json` | `7e7fdd7078230e682d36b777869e5fdaa62555cce4d6baeaafbcee3423804ee0` |
| `b2_pr_comparison.json` | `b76f00a0ad9a8413c6d5ab162504049cc1531ee29f80e15e65b7652f2b42635c` |
| `run_02_manifest.json` | `1bf6e6d5f8e6335130659267cb0433e9ef425897d9b6825e1fa820d3e4beb840` |

All four hashes verified against the manifest.

---

## Locked Decisions Honoured

- ✅ No VAE retraining
- ✅ No snapshot generation
- ✅ No EXP-01/EXP-02 artifact modification
- ✅ Protocol SHA-256 verified before execution
- ✅ Coverage verified (16 × 4 × 4 = 256)
- ✅ No output written before cross-validation passed
- ✅ C1 (PR vs MSE) deferred to RUN-03
- ✅ No statistical inference
- ✅ No causal claims

---

## Limitations

- **Not a replication.** Both RUN-01 and RUN-02 use the same frozen φ,
  same algorithms, same data. Byte-identity of `b1_comparison.json` and
  `distributions.json` is expected — not independent confirmation.
- **No new evidence.** RUN-02 does not introduce new experimental data.
  It is a recomputation + cross-validation check.
- **No causal claim.** Cross-validation is an internal consistency
  check, not a causal analysis.
- **No MSE association.** C1 (PR vs MSE) is deferred to RUN-03.

---

## Next

**RUN-03:** C1 (PR vs MSE) — coverage-limited diagnostic association.
Held-out configs only:
- S_to_S: 1 config (`tfim_1.50`)
- S_to_T: 2 configs (`xxz_2.25`, `xxz_2.50`)
- T_to_T: 2 configs (`xxz_2.25`, `xxz_2.50`)

No p-values, no significance claims — diagnostic only.

---

**Author:** Samir Baladi
**Date:** 2026-12-20
