# EXP-02 — RUN-06 Report: H3 Source-Training-Regime Contrast

**Version:** 1.0
**Date:** 2026-12-19
**Status:** COMPLETE
**Predecessors:** RUN-01..RUN-05
**Successor:** Final report + Zenodo v0.2.0

## Scope
Primary H3 contrast: `Δ_source = τ_test(S_to_T) − τ_test(T_to_T)`.
Exploratory contrasts deferred (disjoint held-out configurations).

## Inputs
| Artefact | Path | Count |
|---|---|---|
| RUN-05 distributions | `exp02/artifacts/tau/bootstrap/distributions/` | 60 |
| RUN-04 τ point estimates | `exp02/artifacts/tau/tau_point.json` | 60 |

## Outputs
| Artefact | Path | Count |
|---|---|---|
| Primary H3 | `exp02/artifacts/tau/h3/h3_primary.json` | 6 entries |
| Exploratory deferred | `exp02/artifacts/tau/h3/exploratory_deferred.json` | 2 deferred |
| Δ distributions | `exp02/artifacts/tau/h3/distributions/*.npy` | 6 (shape (5000,)) |
| Manifest | `exp02/artifacts/tau/h3/run_06_manifest.json` | 1 |

## Methodology
- **Configurations**: `xxz_2.25`, `xxz_2.50` (shared held-out across S_to_T and T_to_T).
- **Bases**: `X`, `Y`, `rot`.
- **Distribution**: `Δ_dist[b] = dist_S_to_T[b] − dist_T_to_T[b]` (element-wise).
- **Point estimate**: `τ_point[S_to_T] − τ_point[T_to_T]` from RUN-04
  (NOT `mean(Δ_dist)`).
- **CI**: `percentile_ci(Δ_dist, 0.05)` + `apply_bonferroni_ci(Δ_dist, 0.05, 3)`.
- **Classification**: `classify_tau(ci)` and `classify_tau(ci_bonf)`.

### Pairing invariant
Both S_to_T and T_to_T distributions for the same `(cid, b)` were generated
in RUN-05 using the **same seed** (`derive_bootstrap_seed(cid, b)` does not
depend on condition). Element-wise subtraction is therefore valid.

### Exploratory contrasts — DEFERRED
| Contrast | S_heldout | T_heldout | shared |
|---|---|---|---|
| S_to_S vs S_to_T | tfim_1.50 | xxz_2.25, xxz_2.50 | ∅ |
| S_to_S vs T_to_T | tfim_1.50 | xxz_2.25, xxz_2.50 | ∅ |

Pairing impossible without violating the frozen protocol.

## Verification
| Check | Result |
|---|---|
| Primary entries | 6 (2 configs × 3 bases) |
| Δ distributions | 6, each shape (5000,) |
| B | 5000 |
| n_contrasts_computed | 1 |
| n_contrasts_deferred | 2 |
| pytest test_run_06 | 15 passed |
| pytest exp02 full | 216 passed (215 + 1 fix) |

## Preliminary Scientific Reading
Sample (`xxz_2.25`, `X`):
- `point = +0.0274`, `CI = [+0.0231, +0.0319]`, `classification = Positive`
- `delta_dist_mean = +0.0274` (matches point — consistent)
- `delta_dist_std = +0.0023`

**Interpretation**: Δ_source > 0 — S_to_T performs better than T_to_T
for the same held-out config. Positive source-training-regime interaction.

## Locked Decisions Honoured
- No VAE retraining ✅
- No Ridge retraining ✅
- No bootstrap re-computation ✅
- Element-wise pairing (shared seed) ✅
- Point from RUN-04 (not mean of Δ_dist) ✅
- Exploratory deferred (disjoint held-out) ✅

## Artifacts Integrity
- Checksums: `exp02/research/checksums_run_06.sha256` (11 lines, 11/11 OK).
- Manifest SHA-256 recorded.

## Next
- Full EXP-02 documentation → Zenodo v0.2.0.

---

## Locked Scientific Reading (final)

**This section records the frozen interpretation of RUN-06.**

### H3 primary — supported in all 6 cells

| Configuration | Basis | Δ_source | Bonferroni |
|---|---|---|---|
| xxz_2.25 | X | +0.027397 | **Positive** |
| xxz_2.25 | Y | +0.028161 | **Positive** |
| xxz_2.25 | rot | +0.015391 | **Positive** |
| xxz_2.50 | X | +0.037408 | **Positive** |
| xxz_2.50 | Y | +0.037325 | **Positive** |
| xxz_2.50 | rot | +0.020046 | **Positive** |

All Bonferroni-adjusted CIs lie strictly above zero.

### H1-B (primary S→T alone) — no stable evidence after Bonferroni

- `xxz_2.25 / X`: unadjusted CI negative, Bonferroni-adjusted → Inconclusive.
- The other 5 cells: Inconclusive before and after Bonferroni.
- No stable negative-sign verdict across measurement bases.

### Reading (locked)

The data support the following statement, and no stronger one:

> On the shared held-out configurations `xxz_2.25, xxz_2.50`,
> across measurement bases `X, Y, rot`, the estimand `τ_test` is
> **strictly higher in `S_to_T` than in `T_to_T`** — with a positive
> difference that survives Bonferroni correction (6/6 Positive).

### Caveats (locked)

- This is a comparison of two **training regimes** on the **same**
  held-out configurations; it is not an absolute claim that TFIM
  source dominates XXZ source, nor that either is "better" outside
  the design scope.
- The sign of `Δ_source` means only `τ_S2T > τ_T2T` under the frozen
  estimand and estimator. It does not identify the mechanism.
- Exploratory H3 contrasts (`S_to_S vs S_to_T`, `S_to_S vs T_to_T`)
  remain **deferred** because `S_to_S`'s held-out (`tfim_1.50`) is
  disjoint from `S_to_T`/`T_to_T` held-out (`xxz_2.25, xxz_2.50`).
- The frozen protocol (`exp02_locked.yaml`, SHA-256 `112fe0ca...`) is
  unchanged.

### Contract verified

- `point` in `h3_primary.json` = `tau_point[S_to_T] − tau_point[T_to_T]`
  (from RUN-04 `tau_point.json`) — **not** `np.mean(delta_dist)`.
- `ci_low, ci_high, ci_low_bonf, ci_high_bonf` computed from
  `delta_dist = dist_S_to_T − dist_T_to_T` (paired bootstrap, shared
  seed across conditions).
- Verified by `test_h3_primary_point_from_tau_point` and
  `test_h3_primary_ci_from_delta_dist` (both PASSED).
