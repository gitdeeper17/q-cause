# Q-CAUSE — Project Charter

> **Status:** LOCKED (execution complete for EXP-01)
> **DOI:** [10.6084/m9.figshare.35401129](https://doi.org/10.6084/m9.figshare.35401129) (Figshare, published)
> **DOI (alternative):** [10.5281/zenodo.25371981](https://doi.org/10.5281/zenodo.25371981) (Zenodo, reserved)
> **Pre-registration (OSF):** [10.17605/OSF.IO/4M35K](https://doi.org/10.17605/OSF.IO/4M35K)
> **Pre-registration (AsPredicted):** [#332,897](https://aspredicted.org/aq8vq2.pdf)
> **Last updated:** 2026-12-18
> **Author(s):** Samir Baladi
> **Umbrella program:** Q-CAUSE (Quantum Causal Attribution Under Shifting Environments)
> **Current experiment:** EXP-01 (COMPLETE — Strong negative result)

---

## 0. Document map

| Document | Location | Status |
|---|---|---|
| Project Charter (this file) | `PROJECT.md` | LOCKED |
| README | `README.md` | LOCKED |
| Citation metadata | `CITATION.cff` | LOCKED |
| Locked configuration | `exp01/config/exp01_locked.yaml` | LOCKED |
| Pre-execution Checklist v1.0 | `exp01/research/checklist_v1_0.md` | LOCKED |
| Test Matrix v1.0 (3 parts) | `exp01/research/test_matrix_v1_0.md` | APPROVED |
| Execution log | `run_log.json` | COMPLETE |
| Research paper | `paper/` | DRAFT (Q-CAUSE / EXP-01) |

---

## 1. Program scope (Q-CAUSE)

Q-CAUSE studies whether AI systems can discover physically meaningful
structures from quantum measurement data and transfer them across distinct
Hamiltonian families, under explicitly controlled symmetry conditions.

The program is organized into experiments:

- **EXP-01** (COMPLETE): bounded internal-extrapolation test on 1D XXZ using
  a frozen representation learned unsupervised from 1D TFIM snapshots.
- **EXP-02** (complete, 2026-12-19): measurement-basis interventions across TFIM/XXZ. 64 snapshots, 8 VAEs, 64 φ, 80 MSE, 60 bootstrap dists, 6 H3 dists. 216 tests passing. H3 primary: 6/6 Positive after Bonferroni.
  transition with a held-out Gapless point.
- **EXP-03** (planned): zero-shot observable transfer, once a Hamiltonian
  pair with matched target observables is defined.

**What Q-CAUSE does NOT claim (at program level, yet):**

- Detection of a "genuine" quantum noise-mechanism shift.
- Discovery of a new order parameter.
- General transferability across the XXZ parameter space.
- Zero-shot transfer of a discovered order parameter.

These claims are explicitly deferred (see EXP-02, EXP-03).

---

## 2. EXP-01 — scope and non-claims

**Title:** Unsupervised Latent Structure of TFIM Snapshots and Target-Side
Probing on 1D XXZ (Bounded Internal Extrapolation).

**What EXP-01 tests:**

Whether a VAE representation `φ` learned unsupervised from 1D TFIM Pauli-Z
snapshots carries linearly extractable information that predicts
`M_AF²` at held-out XXZ anisotropy values within the Néel regime
(`Δ ∈ {2.25, 2.5}`), beyond pre-registered baselines.

**What EXP-01 does NOT test:**

- General transferability across the XXZ parameter space.
- Phase discrimination between Néel and Gapless regimes.
- Zero-shot transfer of an order parameter.
- Discovery of a new physical order parameter.

**Primary evaluation:** LOO over the 9-point XXZ training grid
(`Δ ∈ {0.0, 0.25, ..., 2.0}`), with `R²` computed on 8 values
(`Δ = 1.0` excluded as diagnostic).

**Held-out extrapolation diagnostics:** `Δ ∈ {2.25, 2.5}`, reported
individually, not part of the primary decision.

---

## 3. Frozen contracts (summary)

The following decisions are **locked**:

### 3.1 Hamiltonians and grids

- 1D TFIM (PBC): `H = -J Σ Z_i Z_{i+1} - h Σ X_i`, `h ∈ {0.5, 0.9, 1.0, 1.1}` (train/val), `h = 1.5` (held-out).
- 1D XXZ (PBC): `H = J Σ (X_i X_{i+1} + Y_i Y_{i+1} + Δ Z_i Z_{i+1})`,
  `Δ ∈ {0.0, 0.25, ..., 2.0}` (train/val, 9 values),
  `Δ ∈ {2.25, 2.5}` (held-out extrapolation).
- Chain sizes: `N ∈ {12, 16, 20}`. `N = 20` admitted only if DMRG convergence
  gate passes.

### 3.2 Data protocol

- Shots per `(model, N, param, split)`: 2000 (train/val) or 1000 (eval_reserved).
- Arms: `primary_raw` (raw Pauli-Z snapshots) and `sign_invariant_ablation`
  (gauge-fixed, with `gauge_rules` in YAML).
- `M_AF² = ⟨(Σ_i (-1)^i Z_i(s))²⟩ / N²`, computed independently from shots;
  must match reference ED/DMRG within bootstrap error before training.
- Weak label: `y_Δ = M_AF²_ref(Δ)` from ED/DMRG reference (not from shots).

### 3.3 Representation φ

- Type: unsupervised VAE trained on TFIM train snapshots only.
- Latent dimension `d ∈ {2, 4, 8}`, selected on TFIM validation reconstruction only.
- `φ(s)` is the encoder output; no access to `maf2_ref_selected` or
  `maf2_shot_est`.

### 3.4 Linear probe (LP)

- Input restriction: `φ(s)` only. No `delta`, no `group_param`, no `y_Δ`.
- Weak-label training on snapshots with equal per-Δ weight in the loss.
- Outer LOO (9 folds) and inner CV (3 folds), both grouped by Δ.
- `max_trainable_params ≤ 256` (safety ceiling; not binding for our baselines).

### 3.5 Baselines (fixed family of size 3, Bonferroni-corrected)

1. `random_phi` — matched encoder, frozen random weights.
2. `zz_raw` — `N-1` nearest-neighbor ZZ correlations per snapshot.
3. `symmetry_structure` — Ridge on 5 features at Δ-level (not snapshot-level):
   `uniform_z2`, `staggered_z2`, `S(0)`, `S(π)`, `translation_breaking`.

Plus `target_trained_oracle` (upper reference only, excluded from family).

### 3.6 Statistics and decision rules

- **Multiple testing:** Bonferroni-adjusted **percentile bootstrap** one-sided
  CIs at per-comparison level `1 - 0.01/3 = 0.996667`.
  - **Prohibited:** BC, BCa, bootstrap-fraction p-values, symmetric percentile intervals.
  - **Reported as exploratory_only:** BC and BCa (with Δ-jackknife) for documentation.
- **Positive:**
  - `Q_0.003333(ΔR²_b_m) > 0` for all three comparisons, AND
  - `R²_φ ≥ 0.50` on 8 Δ (excluding 1.0).
- **Strong negative:**
  - AND over three comparisons: `Q_0.996667(ΔR²_b_m) < 0` for all three, OR
  - Independent absolute condition: `Q_0.996667(R²_φ_b) < 0.25`.
- **Inconclusive:** neither Positive nor Strong negative.
- **Invalid:** gate report invalid, config_sha256 mismatch, LOO folds missing,
  or held-out values injected into primary LOO predictions.

### 3.7 Bootstrap

- `pipeline_test_resamples: 200` (engineering only, no inference).
- `gate_resamples: 5000`, `primary_analysis_resamples: 5000`.
- CLI overrides of bootstrap resamples **forbidden**.
- Producer: `03_train_phi_and_lp.py` (retrains LP per replicate; saves
  `bootstrap_idx`, `bootstrap_seed`, `bootstrap_iteration`, `prediction`).
- Consumer: `04_analyze_results.py` (aggregates only; no `.fit()`, no
  `np.random.choice()`).
- Paired by construction: same `bootstrap_idx` applied to all models per replicate.

### 3.8 Overall verdict

- 3 admitted sizes: Positive if ≥ 2 of 3 are Positive.
- 2 admitted sizes: Positive only if both are Positive.
- 1 admitted size: Insufficient admitted sizes.
- 0 admitted sizes: Invalid experiment.

### 3.9 DMRG convergence gate (N = 20)

- Scan `χ ∈ {64, 128, 256, 512}`.
- Admit if `|M_AF²(512) - M_AF²(256)| ≤ 0.01` (or stricter if YAML says so).
- Otherwise mark `admitted_for_sampling = false`; N=20 excluded from analysis;
  documented in `gate_report.violations`.

---

## 4. Gate structure (A–E)

| Gate | Script(s) | Purpose |
|---|---|---|
| **A** | `exp01_checks.py` + callers | Config integrity, gate_report readiness, admitted_sizes, N=20 audit, bootstrap budget, CLI overrides, critical-point policy, baselines spec |
| **B** | `run_03_train_phi_and_lp.py` | Training invariants (no leakage, weak labels from ref, equal Δ weights, LOO/inner CV grouping, random-φ matching, ZZ shape, bootstrap outputs, extrap refit, symmetry-structure at Δ-level, Δ=1.0 exclusion) |
| **C** | `run_04_analyze_results.py` | Analysis invariants (no fit/resample, paired bootstrap, B=5000, R² on 8 Δ, summary fields, snapshot diagnostics flagged, Bonferroni family=3, percentile CI, strong-negative rules, per-N + overall verdict, bootstrap_idx mismatch raises, tuple uniqueness) |
| **D** | `tests/test_gate_d_units.py` | Unit tests (coverage, determinism, leakage rejection, paired bootstrap consistency, INVALID gate blocks 03+04) |
| **E** | `tests/test_gate_e_integration.py` | Integration tests (synthetic pipeline, known-null, known-signal, known-strong-negative, corrupted gate blocks, missing gate blocks) |

**Pre-execution Checklist v1.0** status: LOCKED.

---

## 5. Open items (resolved)

- [x] `exp01/config/exp01_locked.yaml` — full content, hashed.
- [x] `exp01/research/checklist_v1_0.md` — finalized Checklist v1.0.
- [x] `exp01/research/test_matrix_v1_0.md` — finalized Test Matrix v1.0 (3 parts).
- [x] `run_log.json` — schema defined; populated.
- [x] Header fields of Checklist filled: `config_sha256`, `checklist_sha256`,
      `freeze_date`, `signed_by`.
- [x] Gate A tests written and passed.
- [x] Gate D tests written and passed.
- [x] Gate E tests written and passed.
- [x] `src/exp01_checks.py` — final version with `verify_checklist_lock()`.

---

## 6. Non-goals for EXP-01 (enforced)

- No new Hamiltonian pair.
- No Gapless test point.
- No zero-shot transfer claim.
- No order-parameter discovery claim.
- No "mechanism shift" claim.
- No post-hoc threshold adjustment.
- No test-set-driven model selection.
- No CLI override of bootstrap resamples.
- No BC/BCa in the primary decision path.
- No use of `Δ ∈ {2.25, 2.5}` in any selection or threshold decision.

---

## Execution Status (as of 2026-12-18)

**Overall completion:** 47 / 48 items PASS (E02 BLOCKED — documented gap)
**Tests:** 198 passed, 1 skipped, 0 failed

| Gate | Status | Items | Notes |
|---|---|---|---|
| A — Config & Data Integrity | **PASS** | 8/8 | Config checksum, gate_report, admitted_sizes, N=20 audit, bootstrap budget, CLI overrides, critical-point policy, baselines spec |
| B — Training Invariants | **PASS** | 14/14 | Snapshot reader, VAE, linear probe, baselines, bootstrap, run_03 B12 helpers |
| C — Analysis Invariants | **PASS** | 15/15 | Percentile CI, Bonferroni, classification, overall verdict, prediction validation |
| D — Unit Tests | **PASS** | 5/5 | D01 (coverage ≥ 90%) resolved |
| E — Integration Tests | **PASS (5/6)** | 5/6 | E01 (end-to-end) resolved; E02 BLOCKED (minimum_sst) |

### Blocked Item

- **E02** — Known-null test. **BLOCKED** because `minimum_sst` threshold is unresolved (`get_minimum_sst()` returns `None`). Documented as a specification gap, not a failure.

### Code Artifacts

**Modules** (`exp01/src/`): `exp01_checks.py`, `snapshots_reader.py`, `vae_model.py`, `linear_probe.py`, `baselines.py`, `bootstrap.py`, `analysis_helpers.py`, `run_03_train_phi_and_lp.py`, `run_04_analyze_results.py`.

**Test files** (`exp01/tests/`): 11 files, 198 passing tests, 1 skipped.

**Checklist SHA-256**: `77dc782ac5524e962699361f5fd610759defb697ee62552c7f8a209117fcbe98`

**Config SHA-256**: `d6a0cf7df18d73ccaa7da9916710cdeb98a161dcb0934ad70edae070198cc7a7`

### Data Format Decision

`bootstrap_data_contract.file_format` updated from `parquet` to `csv` because `pyarrow`/`fastparquet` cannot be built on Termux/Android (Python 3.13 ARM64). All bootstrap outputs are saved as CSV with the same column schema.

---

## EXP-01 Scientific Result (2026-12-18)

**Overall classification:** Strong negative (both arms).

### Detailed classification

| Metric | primary_raw | sign_invariant |
|---|---|---|
| Positive | false | false |
| Strong Negative ABS | true | true |
| Strong Negative AND | true | false |

### R² summary

| Model | primary_raw | sign_invariant |
|---|---|---|
| φ | -0.203 | -0.005 |
| random_φ | -0.154 | -0.031 |
| symmetry_structure | +0.041 | +0.220 |
| zz_raw | +0.099 | +0.099 |

### Interpretation

- VAE on TFIM does not transfer to XXZ at N=12.
- `zz_raw` outperforms φ in both arms.
- `symmetry_structure` improves dramatically in `sign_invariant`.
- Strong negative result: no representation-level transfer demonstrated.

### Gates (final)

| Gate | Status |
|---|---|
| A | PASS (8/8) |
| B | PASS (14/14) |
| C | PASS (15/15) |
| D | PASS (5/5) |
| E | PASS (5/6, E02 BLOCKED) |

### Caveats

- N=12 only (N=16, N=20 deferred).
- Single latent_dim (`d=8`).
- B=5000 bootstrap (95% CI).
- `symmetry_structure` NOT_APPLICABLE for bootstrap (Amendment 001).

---

## 7. Version history

- **v0.1**: initial charter consolidating all frozen decisions from the
  design phase. Status DRAFT_TO_LOCK pending completion of Section 5.
  DOI 10.5281/zenodo.25371981 reserved via Zenodo.
- **v0.2** (2026-12-18): execution complete for EXP-01. All open items
  resolved. Status LOCKED. Scientific result recorded: Strong negative
  (both arms). E02 BLOCKED (documented gap).

---

## Methodological Findings

### EXP01-MF-001 — LOO-CV and α selection

**Date:** 2026-12-19
**Status:** Recorded

**Finding:** The EXP-01 analysis path uses `train_and_bootstrap_lp()`,
not `run_loo_nested_cv()`.

The α for the Ridge probe is selected on the full XXZ training Δ grid
(9 values) before leave-one-out (LOO) cross-validation is performed.

**Consequence:** LOO predictions are not a fully independent evaluation
of hyperparameter selection. The α used for each fold was selected using
all 9 Δ values, including the Δ held out in that fold.

**Impact:** The main result (strong negative) remains. The R² values
reported are correct for the α that was used. The evaluation cannot
be described as "nested LOO-CV" in the strict sense.

**Action:** Documented as a methodological finding. EXP-01 results
remain as reported. EXP-02 does not inherit this issue (see EXP-02
design decisions).

**Files:** `exp01/src/linear_probe.py`, `exp01/src/run_03_train_phi_and_lp.py`

---
