# EXP-03 — Test Matrix (v1.0)

**Status:** DRAFT
**Date:** 2026-12-20
**Protocol:** `config/exp03_locked.yaml` (LOCKED)
**Reference:** `research/checklist_v1_0.md`

---

## Scope

Acceptance tests for EXP-03 implementation. Tests verify:

1. Artifact loading (read-only).
2. Computation correctness (mean, covariance, PR).
3. Output structure.
4. No modification of frozen artifacts.

---

## Gates

### A — Config and Data

| # | Test | Expected | Status |
|---|---|---|---|
| A1 | `exp03_locked.yaml` loads | `status: LOCKED`, `protocol_locked: true` | TBD |
| A2 | `exp03_locked.yaml` SHA-256 matches recorded | `b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159` | TBD |
| A3 | φ NPZ files exist | 64 | TBD |
| A4 | Snapshot NPZ files exist | 64 | TBD |
| A5 | raw_ref NPZ files exist | 16 | TBD |
| A6 | MSE grid loads | 80 values | TBD |
| A7 | τ point loads | 60 values | TBD |
| A8 | H3 primary loads | 6 contrasts | TBD |

### B — Computation (A1, A2)

| # | Test | Expected | Status |
|---|---|---|---|
| B1 | `load_phi(config, b_tr, b_te)` returns `(2000, 8)` | Shape correct | TBD |
| B2 | `distribution(φ)` returns mean `(8,)` + cov `(8, 8)` | Shape correct | TBD |
| B3 | `distribution(φ)` covariance symmetric | `cov == cov.T` | TBD |
| B4 | `effective_dimension(φ)` returns scalar in [1, 8] | `1 ≤ PR ≤ 8` | TBD |
| B5 | `effective_dimension` on rank-1 matrix returns 1 | `PR ≈ 1` | TBD |
| B6 | `effective_dimension` on isotropic matrix returns d | `PR ≈ 8` | TBD |
| B7 | `effective_dimension` invariant to rotation | `PR(R φ) == PR(φ)` | TBD |
| B8 | `effective_dimension` invariant to scaling | `PR(c φ) == PR(φ)` | TBD |
| B9 | `effective_dimension` zero covariance | `PR == 0.0`, no NaN/Inf | TBD |

### C — Computation (B1, B2)

| # | Test | Expected | Status |
|---|---|---|---|
| C1 | `compare_distributions_across_b_te(config, b_tr)` | 4 distributions | TBD |
| C2 | `compare_PR_across_b_te(config, b_tr)` | 4 PR values | TBD |
| C3 | Across b_te comparison uses same encoder | `b_tr` constant | TBD |

### D — Computation (C1)

| # | Test | Expected | Status |
|---|---|---|---|
| D1 | `pair_PR_with_MSE(config, b_tr, b_te)` | `(PR, MSE)` pair when MSE available | TBD |
| D2 | Coverage caveat respected | S_to_S: 1, S_to_T: 2, T_to_T: 2 | TBD |
| D3 | No statistical test claimed | No p-value returned | TBD |

### E — Integration

| # | Test | Expected | Status |
|---|---|---|---|
| E1 | Full pipeline A1 + A2 | 256 distributions, 256 PR values | TBD |
| E2 | Full pipeline B1 + B2 | 64 groups, 64 × 4 PR values | TBD |
| E3 | Full pipeline C1 | PR paired with MSE where available | TBD |
| E4 | No frozen artifact modified | SHA-256 unchanged after run | TBD |
| E5 | Output JSON valid | `json.load` OK | TBD |

---

## Total

| Gate | Items |
|---|---:|
| A | 8 |
| B | 9 |
| C | 3 |
| D | 3 |
| E | 5 |
| **Total** | **28** |

---

## Acceptance criteria

- **All tests PASS** → EXP-03 implementation valid.
- **Any test FAIL** → fix before proceeding.

---

## Non-tests

The following are **NOT** tested (out of scope):

- Statistical significance (no p-values).
- Causal claims (diagnostic only).
- Cross-encoder coordinate comparison (identifiability).
- Snapshot-level inference (pseudo-replication).
- MI computation (not locked).

---

**Author:** Samir Baladi
**Date:** 2026-12-20
