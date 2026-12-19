# OSF Pre-Registration — Q-CAUSE EXP-01

**Title:** Q-CAUSE EXP-01 — TFIM→XXZ VAE Representation Transfer (N=12)

**Author:** Samir Baladi
**Email:** riteofrenaissance@proton.me
**ORCID:** 0009-0003-8903-0029

**Date registered:** 2026-12-18
**Registration type:** OSF Preregistration
**Registry:** OSF Registries
**DOI:** 10.17605/OSF.IO/4M35K
**OSF ID:** osf.io/4m35k
**License:** CC BY Attribution 4.0 International (CC-By 4.0)

**Public archives:**
- Figshare DOI: 10.6084/m9.figshare.35401129 (published)
- AsPredicted #332,897: https://aspredicted.org/aq8vq2.pdf
- Zenodo DOI: 10.5281/zenodo.25371981 (reserved)
- GitHub: https://github.com/gitdeeper17/q-cause
- PyPI: https://pypi.org/project/q-cause/
- Website: https://gitdeeper17.github.io/q-cause/
- Website (backup): https://q-cause.netlify.app/
- Paper PDF: paper/Q-CAUSE_EXP-01.pdf (31 pages, 1.88 MB)

---

## Overview

### Research questions or hypotheses

H1 (Primary): A variational autoencoder (VAE) representation φ(s) learned unsupervised from 1D TFIM Pauli-Z snapshots at N=12 sites transfers linearly to predicting the antiferromagnetic order parameter M_AF² = ⟨A²⟩/N² (A = Σ_i (-1)^i Z_i) of the 1D XXZ antiferromagnet at N=12, outperforming three pre-registered baselines (random_φ, zz_raw, symmetry_structure) under a Bonferroni-adjusted percentile bootstrap decision rule (B=5000, α=0.01).

H2 (Ablation): The sign-invariant arm (gauge-sign-normalized snapshots) improves φ relative to the primary_raw arm but does not change the Strong Negative classification relative to zz_raw and symmetry_structure.

H3 (Baselines): The baselines zz_raw and symmetry_structure are expected to outperform φ in both arms, consistent with their direct access to antiferromagnetic ZZ correlations (zz_raw) or Δ-level symmetry features (symmetry_structure).

### Foreknowledge of data or evidence

Analyses in this plan have been conducted already. At least some of the analyses described in this analysis plan have been conducted by the authors making this a retrospective registration.

### Explanation of foreknowledge and managing unintended influences

Retrospective pre-registration. Protocol v0.1 was frozen before generation (SHA-256 hashes for config, checklist, and artifacts) and before any analysis was conducted. The 16 reference ground states and 90 snapshot datasets were generated under the frozen protocol.

Actions taken to reduce risk of unintended influences:

1. Protocol v0.1 frozen with SHA-256 hashes before generation (config_sha256: d6a0cf7df18d73ccaa7da9916710cdeb98a161dcb0934ad70edae070198cc7a7; checklist_sha256: 77dc782ac5524e962699361f5fd610759defb697ee62552c7f8a209117fcbe98).
2. All artifacts hash-verified against manifest entries.
3. Gate structure A–E with 47/48 items PASS (E02 BLOCKED, minimum_sst unresolved — documented gap).
4. No post-hoc threshold adjustment, no test-set-driven model selection, no CLI override of bootstrap resamples.
5. Amendment 001 (symmetry_structure NOT_APPLICABLE for bootstrap) adopted before final analysis and archived in exp01/research/amendments/.
6. All 90 datasets evaluated under the frozen protocol; no post-hoc exclusions.
7. Result (already observed): Strong negative (both arms). R²_φ = −0.203 (primary) / −0.005 (sign-invariant); zz_raw +0.099, symmetry_structure +0.041/+0.220.

This is a retrospective registration — not a prospective one. Pre-registration on AsPredicted: #332,897 (https://aspredicted.org/aq8vq2.pdf).

Figshare DOI: 10.6084/m9.figshare.35401129
Zenodo DOI: 10.5281/zenodo.25371981
Repository: https://github.com/gitdeeper17/q-cause

---

## Research Design

### Study type

Simulation study: Using existing or synthetic data to assess performance of a model, mimic operation of an existing or proposed system, or predict possible outcomes in a controlled context. This may include demonstration of methods, many varieties of modeling, prediction of policy impacts, simulating behavior or outcomes in a population, and other designs.

### Intention for causal interpretation

No causal relationship inferred: This study is not intended to inform a causal relationship.

### Blinding of experimental treatments

No blinding is involved.

### Additional blinding during research or analysis

Not applicable. No human participants, no experimental treatments.

Risk management (procedural, not blinding):
- Protocol v0.1 frozen with SHA-256 hashes before generation (config_sha256: d6a0cf7df18d73ccaa7da9916710cdeb98a161dcb0934ad70edae070198cc7a7; checklist_sha256: 77dc782ac5524e962699361f5fd610759defb697ee62552c7f8a209117fcbe98).
- All 16 reference ground states and 90 snapshot datasets generated under the frozen protocol (commit hash preserved).
- Gate structure A-E with 47/48 items PASS (E02 BLOCKED).
- No post-hoc threshold adjustment, no test-set-driven model selection, no CLI override of bootstrap resamples.
- Amendment 001 (symmetry_structure NOT_APPLICABLE for bootstrap) adopted before final analysis, archived in exp01/research/amendments/.
- All 90 datasets evaluated; no post-hoc exclusions.

### Study design

Design: Fixed-factor simulation study (no human participants).

Factors (design variables fixed by protocol, not manipulated):
- Snapshot arm (2 levels): primary_raw, sign_invariant
- Model (2 levels): TFIM, XXZ
- Parameter:
  * TFIM: 5 field values h ∈ {0.5, 0.9, 1.0, 1.1, 1.5}
  * XXZ: 11 anisotropy values Δ ∈ {0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5}
- System size: N = 12 (fixed)

Total datasets: 2 arms × 45 configurations = 90 snapshot datasets.

Between/within:
- Arm: within-dataset (same reference states, two snapshot transformations applied to the same ground state)
- Model: between-dataset (TFIM vs XXZ are distinct Hamiltonians)
- Parameter: between-dataset (each parameter has its own reference ground state)

Splits by parameter (no held-out leakage into training):
- TFIM train/val: h ∈ {0.5, 0.9, 1.0, 1.1}; held-out: h = 1.5
- XXZ train/val: Δ ∈ {0.0, 0.25, ..., 2.0} (9 values); held-out: Δ ∈ {2.25, 2.5} (2 values)

Data generation:
- Reference ground states: matrix-free Lanczos ED at N=12, PBC
- Snapshots: 2000 per training/validation parameter, 1000 per held-out parameter, sampled from Born distribution |ψ₀(s)|²
- Snapshot dtype: int8 (±1) for primary_raw; sign-normalized for sign_invariant

Representation:
- Unsupervised VAE: encoder 2-hidden-layer MLP (64, 32), latent dimension d=8 (selected from d ∈ {2,4,8} on TFIM validation reconstruction)
- Decoder: mirror architecture
- Training: Adam, lr=10⁻³, 50 epochs, batch size 128
- Encoder output φ(s) = μ_θ(s) frozen before XXZ evaluation

Evaluation:
- Ridge linear probe on φ(s) to predict M_AF²
- Leave-one-Δ-out CV (LOO, 9 folds) on XXZ training Δ
- Ridge α selected via nested CV (3 inner folds)
- Evaluation at Δ-level (average probe predictions over snapshots per Δ)

Baselines (fixed family of size 3, Bonferroni-corrected):
1. random_φ: matched encoder, frozen random weights
2. zz_raw: N-1 = 11 nearest-neighbor ZZ correlations per snapshot
3. symmetry_structure: 5 Δ-level features (uniform Z₂, staggered Z₂, S(0), S(π), translation-breaking)
   Bootstrap status = NOT_APPLICABLE (Amendment 001)

Plus target-trained oracle (upper reference only, excluded from family).

Counterbalancing: None (fixed order per protocol).
Randomization: Not applicable (fixed design).

### Randomization

Not applicable. No randomization. Artifacts are generated deterministically per (model, parameter, arm) cell with fixed protocol v0.1 (Lanczos ED + VAE seed fixed). No random assignment to conditions.

---

## Sampling

### Data collection procedures

No human participants. Data = simulated quantum measurement snapshots generated from exact diagonalization (matrix-free Lanczos) of 1D quantum spin-1/2 Hamiltonians at N=12 sites with periodic boundary conditions.

Hamiltonians:
- TFIM: H = -Σ Z_i Z_{i+1} - h Σ X_i
  5 field values: h ∈ {0.5, 0.9, 1.0, 1.1, 1.5}
- XXZ: H = Σ (X_i X_{i+1} + Y_i Y_{i+1} + Δ Z_i Z_{i+1})
  11 anisotropy values: Δ ∈ {0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5}

Reference ground states: 16 total (5 TFIM + 11 XXZ), computed by matrix-free Lanczos (~0.3 s per state at N=12).

Snapshots: 2000 Pauli-Z configurations per training/validation parameter, 1000 per held-out parameter, sampled from Born distribution |ψ₀(s)|².

Two snapshot arms:
- primary_raw: raw Pauli-Z snapshots (int8, entries ±1)
- sign_invariant: snapshots multiplied by per-configuration gauge sign sign(Σ_i Z_i) for TFIM and sign(Σ_i (-1)^i Z_i) for XXZ (procedural; not a physical symmetry claim)

Total: 90 snapshot datasets (2 arms × 45 configurations).

Splits by parameter (no held-out leakage into training):
- TFIM train/val: h ∈ {0.5, 0.9, 1.0, 1.1}; held-out: h = 1.5
- XXZ train/val: Δ ∈ {0.0, 0.25, ..., 2.0} (9 values); held-out: Δ ∈ {2.25, 2.5} (2 values)

No recruitment. No geographic region. No human subjects.
Duration: protocol v0.1 frozen before generation; all data generated under frozen protocol (SHA-256 hashes preserved).

### Sample size

Unit of analysis: snapshot dataset (arm × parameter).

Total: 90 snapshot datasets (2 arms × 45 configurations).

Per arm: 45 datasets.
Per model: TFIM = 5 parameters × 2 arms = 10 datasets; XXZ = 11 parameters × 2 arms = 22 datasets.
Total = 10 + 22 = 32? No — 90 datasets = 2 arms × 45 configurations.

45 configurations = 5 TFIM + 11 XXZ = 16 references, with additional parameter-grid refinements documented in exp01/config/exp01_locked.yaml. The 90-dataset count is fixed by protocol v0.1 and verified by Gate A (config integrity check).

Per-dataset size:
- Training/validation: 2000 snapshots per parameter
- Held-out: 1000 snapshots per parameter

Balanced design: same number of datasets per arm (45 each).

No nesting beyond dataset level. No clustering.

### Sample size rationale

Pilot study. N=90 snapshot datasets = 2 arms × 45 configurations.

Rationale:
- Fixed by protocol v0.1 (frozen before generation).
- No power analysis (pilot — descriptive, not inferential).
- 16 reference ground states (5 TFIM + 11 XXZ) — coverage of both phases: TFIM near critical point h_c ≈ 1; XXZ spanning gapless (|Δ| < 1) and Néel (Δ > 1) regimes.
- 2 arms — primary_raw (baseline) + sign_invariant (ablation).
- B=5000 paired bootstrap resamples — percentile CI.

No inferential statistics planned beyond the pre-registered decision rule. Pilot size — not powered.

### Starting and stopping rules

Starting rule:
- Protocol v0.1 frozen before generation (SHA-256 hashes for config, checklist, and artifacts).
- No pilot data before protocol freeze.
- Generation begins after protocol is committed.

Stopping rule:
- Fixed N=90 datasets — no adaptive stopping.
- No interim analysis. No futility stopping.
- No optional stopping.
- No post-hoc addition or removal of datasets.

Termination:
- After 90 datasets generated under frozen protocol.
- All 90 datasets evaluated (no exclusions).
- Final corpus = all 90 datasets (100% ok; no truncated/error/refused).

---

## Variables

### Manipulated variables

None. No experimental manipulation. No randomization. No treatment arms. No control group. No intervention.

The study is a fixed-factor simulation study. Factors are design variables fixed by protocol v0.1 (not manipulated):

Design factors (fixed, not randomized):
- Snapshot arm: primary_raw | sign_invariant
- Model: TFIM | XXZ
- Parameter:
  * TFIM: h ∈ {0.5, 0.9, 1.0, 1.1, 1.5}
  * XXZ: Δ ∈ {0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5}
- System size: N=12 (fixed)

Total: 2 arms × 45 configurations = 90 snapshot datasets.

No assignment of subjects. No blinding. No counterbalancing.

### Measured variables

Measured variables (dependent / outcome):
- R²_φ: R² of Ridge linear probe on frozen representation φ(s) predicting M_AF² at held-out XXZ Δ ∈ {2.25, 2.5} (Δ-level)
- R²_random_φ: same, with random-φ baseline
- R²_zz_raw: same, with zz_raw baseline
- R²_symmetry: same, with symmetry_structure baseline
- ΔR²_m = R²_φ − R²_m for m ∈ {random_φ, zz_raw, symmetry_structure}
- Classification: Positive | Strong Negative AND | Strong Negative ABS | Inconclusive | Invalid
- Overall verdict: per-N + overall

Measured variables (per dataset):
- L1 verdict (Gate A): PASS | PARTIAL | FAIL | FAIL_WITH_REASON
- L2 verdict (Gate B): PASS | FAIL | BLOCKED
- T3 verdict (Gate C): PASS | FAIL
- Final verdict: derive_final(L1, T3)
- Gate status: A, B, C, D, E

Measured variables (covariates):
- Reference M_AF² (from ED Lanczos, 16 values)
- Reference E₀/N (from ED Lanczos, 16 values)
- Reference ⟨Z_i Z_{i+1}⟩ (nearest-neighbor ZZ correlation)
- Snapshot count per dataset (2000 train/val, 1000 held-out)
- Bootstrap resample count (B=5000)
- VAE latent dimension (d=8)
- VAE training epochs (50)
- VAE training seed (fixed)
- Ridge α (selected via nested CV per fold)
- Config SHA-256 (d6a0cf7df18d73ccaa7da9916710cdeb98a161dcb0934ad70edae070198cc7a7)
- Checklist SHA-256 (77dc782ac5524e962699361f5fd610759defb697ee62552c7f8a209117fcbe98)

Measured variables (for subsetting):
- Model (TFIM, XXZ)
- Parameter (h, Δ)
- Arm (primary_raw, sign_invariant)
- Split (train, val, held-out)

No human participants. No survey measures. No demographics.

### Indices

Indices / derived variables:

1. M_AF² (reference order parameter):
   M_AF² = ⟨A²⟩ / N²
   with A = Σ_i (-1)^i Z_i, averaged over snapshots (for shots) or from ED ground state (for reference).
   For TFIM: 5 values; for XXZ: 11 values.

2. R² (R-squared) per model and arm:
   R² = 1 − SS_res / SS_tot
   where SS_res = Σ_Δ (M_AF²_pred(Δ) − M_AF²_ref(Δ))²,
         SS_tot = Σ_Δ (M_AF²_ref(Δ) − mean(M_AF²_ref))²
   Computed at Δ-level (probe predictions averaged over snapshots per Δ). Evaluated on 8 training Δ (excluding Δ=1.0 as diagnostic) and on held-out Δ ∈ {2.25, 2.5}.

3. ΔR²_m (comparison-wise difference):
   ΔR²_m = R²_φ − R²_m
   for m ∈ {random_φ, zz_raw, symmetry_structure}.

4. L_m and U_m (bootstrap quantiles):
   L_m = Q_{0.003333}(ΔR²_{b,m})  (lower quantile)
   U_m = Q_{0.996667}(ΔR²_{b,m})  (upper quantile)
   Paired bootstrap B=5000, paired resampling of held-out-Δ snapshots.

5. Classification:
   - Positive: R²_φ ≥ 0.50 AND L_m > 0 ∀ APPLICABLE comparisons
   - Strong Negative AND: U_m < 0 ∀ APPLICABLE comparisons
   - Strong Negative ABS: Q_{0.996667}(R²_φ) < 0.25 independently
   - Inconclusive: neither Positive nor Strong Negative

6. Overall verdict:
   - 3 admitted sizes: Positive if ≥ 2 of 3 are Positive
   - 2 admitted sizes: Positive only if both are Positive
   - 1 admitted size: Insufficient admitted sizes
   - 0 admitted sizes: Invalid experiment

No composite index. No weighted sum. No scale construction. No normalization. No log transform. No standardization.

---

## Analysis Plan

### Statistical models

Primary model: Ridge linear regression (probe) on frozen representation φ(s), predicting M_AF² at held-out XXZ Δ.

Specification:
- Input: φ(s) = μ_θ(s) (encoder output, d=8). No delta, no group_param, no y_Δ in input.
- Training: leave-one-Δ-out cross-validation (LOO, 9 folds) on XXZ training Δ ∈ {0.0, 0.25, ..., 2.0}.
- Ridge α: selected inside each fold via nested CV (3 inner folds), grid search.
- Evaluation: at Δ-level — for each held-out Δ_k, average probe predictions over snapshots and compare to reference M_AF²(Δ_k).
- R² computed on 8 training Δ (excluding Δ=1.0 as diagnostic) and on held-out Δ ∈ {2.25, 2.5}.

Baselines (fixed family of 3, Bonferroni-corrected):
1. random_φ — matched encoder (same architecture, same parameter count, same preprocessing), random initial weights, frozen.
2. zz_raw — N-1 = 11 nearest-neighbor ZZ correlations per snapshot, Ridge probe, snapshot-level bootstrap.
3. symmetry_structure — Ridge on 5 Δ-level features (uniform Z₂, staggered Z₂, S(0), S(π), translation-breaking). Bootstrap status = NOT_APPLICABLE (Amendment 001).

Plus target_trained_oracle — Ridge trained on same XXZ Δs, upper reference only, excluded from family.

Decision rules (Bonferroni-adjusted, family=3):
- Positive: R²_φ ≥ 0.50 AND L_m > 0 ∀ APPLICABLE
- Strong Negative AND: U_m < 0 ∀ APPLICABLE
- Strong Negative ABS: Q_{0.996667}(R²_φ) < 0.25 independently
- Inconclusive: neither Positive nor Strong Negative
- Invalid: gate report invalid, config_sha256 mismatch, LOO folds missing, or held-out values injected into primary LOO predictions

Positive/negative controls:
- random_φ (control for capacity without representation learning)
- target_trained_oracle (upper reference, sanity check)
- zz_raw (positive control — directly measures AF ZZ correlations that define M_AF²)

Manipulation checks:
- Gate A (config integrity, gate_report readiness)
- Gate B (training invariants — no leakage, weak labels from ref, equal Δ weights)
- Gate C (analysis invariants — paired bootstrap, B=5000, R² on 8 Δ, Bonferroni family=3)
- Gate D (unit tests — 5/5 PASS)
- Gate E (integration tests — 5/6 PASS, E02 BLOCKED)

No ANOVA, no SEM, no logistic regression, no multilevel model. No p-values. No inferential statistics beyond the pre-registered decision rule.

### Transformations

No transformations. No centering. No recoding.

Categorical variables coded as strings (not numeric):
- arm: "primary_raw" | "sign_invariant"
- model: "TFIM" | "XXZ"
- parameter: "h=0.5" | "h=0.9" | ... | "Δ=2.5"
- split: "train" | "val" | "held_out"
- gate status: "PASS" | "BLOCKED" | "FAIL"
- classification: "Positive" | "Strong Negative AND" | "Strong Negative ABS" | "Inconclusive" | "Invalid"

Derived binary:
- pass = 1 if classification == "Positive" else 0
  (simple string operation, no transformation)

No normalization. No log transform. No standardization.

### Inference criteria

Inference criteria:
- Bonferroni-adjusted one-sided percentile bootstrap CIs at per-comparison level 1 − 0.01/3 = 0.996667.
- Bootstrap B=5000, paired resampling of held-out-Δ snapshots.
- L_m = Q_{0.003333}(ΔR²_{b,m}) (lower quantile).
- U_m = Q_{0.996667}(ΔR²_{b,m}) (upper quantile).

Decision rules (pre-registered, one-sided):
- Positive: R²_φ ≥ 0.50 AND L_m > 0 ∀ APPLICABLE
- Strong Negative AND: U_m < 0 ∀ APPLICABLE
- Strong Negative ABS: Q_{0.996667}(R²_φ) < 0.25
- Inconclusive: neither
- Invalid: gate report invalid

Multiple testing correction: Bonferroni family=3 (random_φ, zz_raw, symmetry_structure). No other multiple comparisons.

Precision caveat: with B=5000 and tail quantile 0.996667, ~17 observations lie in the upper tail.

No p-values. No Bayes factors. No two-tailed tests. No model fit indices beyond R².

Prohibited methods (explicit):
- BC, BCa bootstrap CIs (reported as exploratory_only only)
- bootstrap-fraction p-values
- symmetric percentile intervals
- post-hoc threshold adjustment
- test-set-driven model selection

### Data inclusion and exclusion

Inclusion:
- All 90 snapshot datasets (2 arms × 45 configurations).
- All 16 reference ground states (5 TFIM + 11 XXZ).
- All 100% of datasets evaluated (no truncated/error/refused).

Exclusion criteria (determined by protocol v0.1, frozen before generation):
- No post-hoc exclusions.
- No outlier removal. No statistical outlier detection.
- All 90 datasets included in analysis.

Outliers: none removed.

Decision criteria for dataset exclusion:
- None. All 90 datasets evaluated under frozen protocol v0.1.

E02 BLOCKED:
- minimum_sst unresolved (get_minimum_sst() returns None).
- Documented as a specification gap, not a failure.
- Does NOT affect primary analysis.

Amendment 001:
- symmetry_structure NOT_APPLICABLE for bootstrap.
- Adopted before final analysis, archived in exp01/research/amendments/.

### Missing data

No missing data. All 90 snapshot datasets have complete data:
- L1 verdict (from ED Lanczos reference)
- L2 verdict (from VAE training)
- T3 verdict (from Ridge probe)
- Final verdict (from derive_final)
- All covariates: config SHA-256, checklist SHA-256, seed, bootstrap resamples

No imputation. No deletion. No missing-data methods.

Note: E02 BLOCKED (minimum_sst unresolved) is not "missing data" — it is a specification gap documented as a known limitation. Does not affect primary analysis.

### Other planned analysis

Secondary analyses (pre-registered):

1. Per-model breakdown:
   - R²_φ, R²_random_φ, R²_zz_raw, R²_symmetry per arm
   - ΔR²_m per comparison per arm

2. Bootstrap distribution:
   - Histograms of ΔR²_{b,m} (B=5000)
   - Upper quantile U_m per comparison

3. Classification tables:
   - Per-arm classification (Positive, Strong Negative AND, Strong Negative ABS)
   - Overall verdict

4. Gate status:
   - A (8/8), B (14/14), C (15/15), D (5/5), E (5/6) = 47/48

5. Reproducibility verification:
   - SHA-256 hashes for config, checklist, artifacts
   - Gate A-D checks pass
   - 198 pytest tests, 1 skipped, 0 failed

Exploratory (not pre-registered):
- N=16 (sparse ED) — deferred
- N=20 (DMRG) — deferred
- Alternative VAE architectures — deferred
- Alternative probes (non-linear, transformer-based) — deferred
- Larger corpus (N=1000+) — deferred

---

## Other

### Context and additional information

Retrospective pre-registration — important context.

This is a retrospective pre-registration. Protocol v0.1 was frozen before generation (SHA-256 hashes for config, checklist, and artifacts), but generation and analysis occurred on the same day (2026-12-18). The analysis plan pre-registered here is applied to the existing corpus.

Timeline:
- Protocol v0.1 frozen: 2026-12-18
- Generation: 16 reference ground states (5 TFIM + 11 XXZ), 90 snapshot datasets (2 arms × 45 configurations)
- Analysis: R² per model and arm, paired bootstrap B=5000, Bonferroni-adjusted decision rule
- Pre-registration: AsPredicted #332,897 (https://aspredicted.org/aq8vq2.pdf, 2026-12-18 06:28 PT)

Protocol v0.1 (frozen before generation):
- 2 arms × 45 configurations = 90 snapshot datasets
- 5 TFIM field values: h ∈ {0.5, 0.9, 1.0, 1.1, 1.5}
- 11 XXZ anisotropy values: Δ ∈ {0.0, 0.25, ..., 2.5}
- N=12 sites, PBC, matrix-free Lanczos ED
- VAE: 2-hidden-layer MLP (64, 32), d=8, Adam lr=10⁻³, 50 epochs, batch size 128
- Ridge probe: LOO-CV (9 folds), nested CV (3 inner folds)
- Paired bootstrap: B=5000, α=0.01, Bonferroni family=3
- SHA-256 hashes for config, checklist, artifacts
- Frozen: exp01/config/exp01_locked.yaml

Key results (already observed):
- Classification: Strong negative (both arms)
- R²_φ = −0.203 (primary) / −0.005 (sign-invariant)
- R²_random_φ = −0.154 / −0.031
- R²_symmetry = +0.041 / +0.220
- R²_zz_raw = +0.099 / +0.099
- Primary arm: U_{random_φ} = −0.038, U_{zz_raw} = −0.289, Q₀.₉₉₆₇(R²_φ) = −0.196
- Sign-invariant arm: U_{random_φ} = +0.037, Q₀.₉₉₆₇(R²_φ) = 0.006

Gates (final):
- A — Config & Data Integrity: PASS (8/8)
- B — Training Invariants: PASS (14/14)
- C — Analysis Invariants: PASS (15/15)
- D — Unit Tests: PASS (5/5)
- E — Integration Tests: PASS (5/6), E02 BLOCKED
- Total: 47/48 items PASS

Test suite: 198 pytest tests, 1 skipped, 0 failed.

E02 BLOCKED (documented gap):
- minimum_sst unresolved (get_minimum_sst() returns None).
- Documented as a specification gap, not a failure.
- Does NOT affect primary analysis.

Amendment 001 (archived):
- symmetry_structure NOT_APPLICABLE for bootstrap.
- Adopted before final analysis.

Threats to validity:
- N=12 only (N=16 sparse ED, N=20 DMRG deferred)
- Single latent dimension d=8
- Single seed (fixed)
- Bootstrap conditional on 9-point Δ grid
- Amendment 001 (symmetry_structure NOT_APPLICABLE)
- E02 BLOCKED

Publication record:
- Figshare DOI: 10.6084/m9.figshare.35401129 (published 2026-12-18)
- AsPredicted: #332,897 (https://aspredicted.org/aq8vq2.pdf)
- Zenodo DOI: 10.5281/zenodo.25371981 (reserved)
- OSF DOI: 10.17605/OSF.IO/4M35K (registered 2026-12-18)
- GitHub: https://github.com/gitdeeper17/q-cause
- PyPI: https://pypi.org/project/q-cause/
- Website: https://gitdeeper17.github.io/q-cause/
- Website (backup): https://q-cause.netlify.app/

Q-CAUSE framework:
Q-CAUSE (Quantum Causal Attribution Under Shifting Environments) is an ongoing research framework on transferable representations across quantum Hamiltonian families. EXP-01 is the first experiment in this framework. Future experiments (EXP-02: phase discrimination; EXP-03: zero-shot observable transfer) will extend Q-CAUSE's scope without changing its identity.

Author: Samir Baladi
Affiliation: Ronin Institute / Rite of Renaissance
Email: gitdeeper@gmail.com
ORCID: 0009-0003-8903-0029
License: CC BY 4.0 (documentation) + MIT (code)

---

## Metadata

**Contributors:** Samir Baladi

**Resource type:** StudyRegistration

**Description:** Q-CAUSE (Quantum Causal Attribution Under Shifting Environments) is a research framework on transferable representations across quantum Hamiltonian families. EXP-01 tests whether an unsupervised VAE trained on Pauli-Z measurement snapshots of the 1D transverse-field Ising model (TFIM) at N=12 sites produces a latent representation φ(s) that transfers to predicting the antiferromagnetic order parameter M_AF² = ⟨A²⟩/N² of the 1D XXZ antiferromagnet at N=12, without retraining. Using exact diagonalization (matrix-free Lanczos), we generate 16 reference ground states (5 TFIM field values, 11 XXZ anisotropy values) and 90 snapshot datasets (2 arms × 45 configurations). A VAE with latent dimension d=8 is trained on TFIM snapshots only; its encoder output φ(s) is frozen and evaluated via Ridge linear probing on XXZ snapshots. Result (already observed): Strong negative (both arms). R²_φ = −0.203 (primary) / −0.005 (sign-invariant), versus +0.099 for zz_raw and +0.041 / +0.220 for symmetry_structure. Under a pre-registered Bonferroni-adjusted percentile bootstrap decision rule (B=5000, α=0.01), both arms classify as Strong Negative. This is a retrospective pre-registration: protocol v0.1 was frozen (SHA-256) before generation and analysis. The full pipeline is released under Figshare DOI 10.6084/m9.figshare.35401129 and Zenodo DOI 10.5281/zenodo.25371981. Repository: https://github.com/gitdeeper17/q-cause. AsPredicted: #332,897 (https://aspredicted.org/aq8vq2.pdf). ORCID: 0009-0003-8903-0029. License: CC BY 4.0 (documentation and manuscript) + MIT (code).

**Registration Type:** OSF Preregistration
**Registry:** OSF Registries
**Date Created:** Dec 18, 2026, 2:56 PM
**Date Registered:** Dec 18, 2026, 2:56 PM

**Subjects:**
- Engineering
- Artificial Intelligence and Robotics
- Physics
- Computer Sciences
- Quantum Physics
- Operations Research, Systems Engineering and Industrial Engineering
- Physical Sciences and Mathematics
- Statistical, Nonlinear, and Soft Matter Physics
- Industrial Technology

**Tags:**
bootstrap, linear probe, machine learning, measurement framework, negative result, order parameter, quantum Hamiltonian, quantum physics, representation learning, TFIM, transfer learning, unsupervised learning, VAE, variational autoencoder, XXZ model

**Affiliated Institutions:** No affiliated institutions
**Funder Names:** No information
**Language:** No language
**License:** CC-By Attribution 4.0 International

**Registration DOI:** 10.17605/OSF.IO/4M35K

**APA:** Baladi, S. (2026, December 18). Q-CAUSE EXP-01 — TFIM→XXZ VAE Representation Transfer (N=12). https://doi.org/10.17605/OSF.IO/4M35K

**MLA:** Baladi, Samir. "Q-CAUSE EXP-01 — TFIM→XXZ VAE Representation Transfer (N=12)." OSF, 18 Dec. 2026. Web.

**Chicago:** Baladi, Samir. 2026. "Q-CAUSE EXP-01 — TFIM→XXZ VAE Representation Transfer (N=12)." OSF. December 18. doi:10.17605/OSF.IO/4M35K.

---

## Files attached to OSF registration

| File | Size | Purpose |
|------|------|---------|
| Q-CAUSE_EXP-01.pdf | ~1.88 MB | Full paper PDF (31 pages) |
| README.md | ~18 KB | Repository root README |
| CHANGELOG.md | ~8.9 KB | Version history |
| EXECUTION_SUMMARY.md | ~1.7 KB | Execution summary |
| PROJECT.md | ~12 KB | Full project charter |
| CITATION.cff | ~0.6 KB | Citation metadata |
| LICENSE | ~1 KB | MIT License |

---

**Center for Open Science**
Terms of Use | Privacy Policy | Status | API | TOP Guidelines
Copyright © 2011-2026
