<div align="center">

# Q-CAUSE

### Quantum Causal Attribution Under Shifting Environments

*A research framework for transferable representations across quantum Hamiltonian families, with frozen protocols, hash-verified artifacts and dual-verdict classification.*

[![Version](https://img.shields.io/badge/Version-0.3.0-brightgreen)](CHANGELOG.md)
[![Status](https://img.shields.io/badge/Status-EXP--01%20%2B%20EXP--02%20%2B%20EXP--03%20closed-brightgreen)](PROJECT.md)
[![EXP-03](https://img.shields.io/badge/EXP--03-closed%20(57%2F57%20tests)-brightgreen)](exp03/research/run_03_report.md)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25445391-brightgreen)](https://doi.org/10.5281/zenodo.25445391)
[![Figshare DOI](https://img.shields.io/badge/Figshare-10.6084%2Fm9.figshare.35401129-blue)](https://doi.org/10.6084/m9.figshare.35401129)
[![AsPredicted](https://img.shields.io/badge/AsPredicted-%23332897-blueviolet)](https://aspredicted.org/aq8vq2.pdf)
[![OSF](https://img.shields.io/badge/OSF-10.17605%2FOSF.IO%2F4M35K-teal)](https://doi.org/10.17605/OSF.IO/4M35K)
[![License: CC BY 4.0](https://img.shields.io/badge/Docs-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)
[![License: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--8903--0029-a6ce39?logo=orcid&logoColor=white)](https://orcid.org/0009-0003-8903-0029)
[![Figures](https://img.shields.io/badge/figures-18-blue)](#figures)
[![Acceptance tests](https://img.shields.io/badge/tests-276%2F276-brightgreen)](#acceptance-tests)
[![EXP-01 gates](https://img.shields.io/badge/EXP--01%20gates-47%2F48-brightgreen)](#gates)
[![PDF](https://img.shields.io/badge/paper-31%20pages-red)](paper/Q-CAUSE_EXP-01.pdf)
[![PyPI version](https://img.shields.io/pypi/v/q-cause?color=blue&logo=pypi&logoColor=white)](https://pypi.org/project/q-cause/)
[![PyPI downloads](https://img.shields.io/pypi/dm/q-cause?color=blue&logo=pypi&logoColor=white)](https://pypi.org/project/q-cause/)
[![PyPI Python versions](https://img.shields.io/pypi/pyversions/q-cause?color=blue&logo=python&logoColor=white)](https://pypi.org/project/q-cause/)
[![Website](https://img.shields.io/badge/website-gitdeeper17.github.io%2Fq--cause-blue?logo=githubpages&logoColor=white)](https://gitdeeper17.github.io/q-cause/)
[![Website backup](https://img.shields.io/badge/website-q--cause.netlify.app-teal?logo=netlify&logoColor=white)](https://q-cause.netlify.app/)

</div>

---

> [!IMPORTANT]
> **Status (v0.2.1): EXP-01, EXP-02 and EXP-03 are closed.**
>
> - **EXP-01** (cross-family transfer): 16 reference ground states (5 TFIM + 11 XXZ, N = 12) and 90 snapshot datasets (2 arms × 45 configurations). Of 48 gate items, 47 PASS and 1 is BLOCKED (E02, `minimum_sst` unresolved).
> - **EXP-02** (measurement-basis interventions): 64 snapshots, 8 VAEs, 6 / 6 primary H3 contrasts positive after Bonferroni correction. Corrective patch v0.2.1 published 2026-12-20.
> - **EXP-03** (v1.0, closed 2026-12-20): physical structure and measurement dependence of frozen quantum latent representations. Five locked analyses (A1, A2, B1, B2, C1), three runs, 57 / 57 tests. Descriptive only, with no statistical inference and no causal claims. **Released as v0.3.0 on PyPI.**
>
> **Scientific result of EXP-01: strong negative in both arms.** A VAE trained on TFIM at N = 12 does not transfer to XXZ at N = 12 under the frozen protocol. The baselines `zz_raw` (+0.099) and `symmetry_structure` (+0.041 / +0.220) outperform the frozen VAE representation φ (−0.203 / −0.005).
>
> **What does not exist yet:** N = 16 (sparse ED, deferred), N = 20 (DMRG, deferred), multi-architecture comparison, and post-hoc threshold adjustment. These are open research opportunities, not commitments.
>
> **Scope:** the EXP-01 conclusions apply to the 90 snapshot datasets under the frozen protocol v0.1 (N = 12, d = 8, B = 5000). The EXP-02 and EXP-03 conclusions apply only under their own locked protocols. None of them generalises beyond its stated scope. See `PROJECT.md`, section "Limitations".

## Contents

- [Overview](#overview)
- [Central question](#central-question)
- [Version history](#version-history)
- [EXP-02: Measurement-basis interventions](#exp-02)
- [EXP-03: Physical structure and measurement dependence](#exp-03)
- [EXP-01: Experiment design](#exp-01)
- [Evidentiary discipline](#evidentiary-discipline)
- [Scope](#scope)
- [What is measured vs. what is claimed](#what-is-measured-vs-what-is-claimed)
- [Key findings (EXP-01)](#key-findings-exp-01)
- [Results (EXP-01)](#results-exp-01)
- [Figures](#figures)
- [Acceptance tests](#acceptance-tests)
- [Gates](#gates)
- [Artifacts](#artifacts)
- [Methodological choices (EXP-01)](#methodological-choices-exp-01)
- [Open questions](#open-questions)
- [Manuscript](#manuscript)
- [Installation and reproduction](#installation-and-reproduction)
- [Repository structure](#repository-structure)
- [Repositories](#repositories)
- [What this project does not claim](#what-this-project-does-not-claim)
- [Limitations](#limitations)
- [Citation](#citation)
- [Author](#author)
- [License](#license)

---

## Overview

**Q-CAUSE** measures whether **AI systems can discover physically meaningful structures from quantum measurement data and transfer them across distinct Hamiltonian families**, under explicitly controlled symmetry conditions. The repository contains three closed experiments:

| Experiment | Focus |
|---|---|
| **EXP-01** | Cross-family transfer of a frozen VAE representation (TFIM → XXZ) |
| **EXP-02** | Measurement-basis interventions |
| **EXP-03** | Physical structure and measurement dependence of frozen latent representations (descriptive) |

EXP-01 combines three components:

- **L1:** Lanczos ground-state reference (exact diagonalization, N = 12).
- **T3:** frozen VAE representation φ with a Ridge linear probe.
- **`derive_final`:** the final verdict, derived from L1, T3 and bootstrapped R².

It answers one precise question:

> When an unsupervised VAE is trained on 1D TFIM snapshots, does its frozen representation transfer to predicting the antiferromagnetic order parameter of the 1D XXZ antiferromagnet at finite size?

The framework separates three verdict classes (`L_m` and `U_m` are defined in the paper):

- **PASS:** `R²_φ ≥ 0.50` and `L_m > 0` for all applicable comparisons.
- **FAIL (strong negative):** `U_m < 0` for all applicable comparisons, or `Q₀.₉₉₆₇(R²_φ) < 0.25`.
- **INDETERMINATE:** neither positive nor strong negative.

It uses a **two-layer verifier**, a Lanczos ED reference (L1) and a frozen-representation linear probe (T3), applied to **90 snapshot datasets** (2 arms × 45 configurations). A frozen generation protocol and an acceptance-test suite pin the verifier's behavior.

## Central question

> When an unsupervised VAE is trained on 1D TFIM snapshots, does its frozen representation transfer to predicting the antiferromagnetic order parameter `M_AF²` of the 1D XXZ antiferromagnet at finite size?

**Core contribution:** *a bounded internal-extrapolation framework for representation transfer across quantum Hamiltonian families, with frozen protocols, hash-verified artifacts and dual-verdict classification (L1 + T3).*

- A naive check asks: *does φ predict `M_AF²`?*
- **Q-CAUSE** asks: *does φ transfer beyond random-φ, `zz_raw` and `symmetry_structure`, with pre-registered statistics?*

## Version history

| Version | Adds | Status | DOI |
|---|---|---|---|
| **v0.1** | EXP-01: 16 references, 90 snapshots, VAE, linear probe, baselines, bootstrap, 198 tests, figures | Previous | [10.5281/zenodo.25371981](https://doi.org/10.5281/zenodo.25371981) |
| **v0.2** | **EXP-02:** 6-stage pipeline, 64 snapshots, 8 VAEs, 64 φ, 80 MSE, 60 bootstrap distributions, 6 H3 Δ, 216 tests | Previous | [10.5281/zenodo.25418492](https://doi.org/10.5281/zenodo.25418492) |
| **v0.2.1** | **EXP-02 corrective patch:** condition-specific test estimands, RUN-06 alignment, τ_interaction sign convention, RUN-04 report, 219 tests | Previous | [10.5281/zenodo.25445391](https://doi.org/10.5281/zenodo.25445391) |
| **v0.3.0** | EXP-03: physical structure and measurement dependence | **Current** | [PyPI 0.3.0](https://pypi.org/project/q-cause/0.3.0/) |

---

<a id="exp-02"></a>

## EXP-02: Measurement-basis interventions

**Status:** closed. RUN-01 to RUN-06 are done and **219 tests pass** (EXP-01 + EXP-02, as of v0.2.1).

**Design:** a 6-stage pipeline over 16 configurations (5 TFIM + 11 XXZ), 4 measurement bases (Z, X, Y, rot) and 3 conditions (S→S, S→T, T→T). The frozen protocol `exp02_locked.yaml` (SHA-256 `112fe0ca...`) is unchanged.

**Pipeline**

| RUN | Unit | Output | pytest | Status |
|---|---|---|:-:|:-:|
| RUN-01 | `run_01_generate_all_bases.py` | 64 snapshots | n/a | ✅ Done |
| RUN-02 | `run_02_train_vaes.py` | 8 VAEs | n/a | ✅ Done |
| RUN-03 | `run_03_extract_phi.py` | 64 φ | 13 / 13 | ✅ Done |
| RUN-04 | `run_04_ridge_mse.py` | 80 MSE + 12 α + 12 probes | 20 / 20 | ✅ Done |
| RUN-05 | `run_05_bootstrap.py` | 60 distributions + CIs | 17 / 17 | ✅ Done |
| RUN-06 | `run_06_h3.py` | 6 H3 Δ distributions + primary JSON | 15 / 15 | ✅ Done |

**Key findings (EXP-02)**

| # | Observation | Evidence |
|:-:|---|---|
| O1 | H3 primary: `Δ_source > 0`, **6 / 6 positive after Bonferroni** | `h3/h3_primary.json` |
| O2 | H1-B: `τ_test(S→T)` is inconclusive after Bonferroni (5 / 6 before) | `bootstrap/summary.json` |
| O3 | Δ range: +1.54e-02 to +3.74e-02 | `h3/h3_primary.json` |
| O4 | Exploratory H3 contrasts deferred (disjoint held-out) | `h3/exploratory_deferred.json` |
| O5 | Frozen protocol unchanged | SHA-256 `112fe0ca...` |

**Releases**

- Zenodo v0.2.1 (current): [10.5281/zenodo.25445391](https://doi.org/10.5281/zenodo.25445391), published 2026-12-20.
- Zenodo v0.2.0: [10.5281/zenodo.25418492](https://doi.org/10.5281/zenodo.25418492), published 2026-12-19.
- Zenodo v0.1.0 (EXP-01): [10.5281/zenodo.25371981](https://doi.org/10.5281/zenodo.25371981), published 2026-12-18.

See `exp02/research/run_05_report.md` and `exp02/research/run_06_report.md` for the full methodology and the locked scientific reading.

---

<a id="exp-03"></a>

## EXP-03: Physical structure and measurement dependence

*Full title: Physical Structure and Measurement Dependence of Frozen Quantum Latent Representations (short description: Effective Dimension and MSE Co-variation).*

**Status:** closed (2026-12-20), v1.0, protocol locked.
**Protocol:** [`exp03/config/exp03_locked.yaml`](exp03/config/exp03_locked.yaml) (SHA-256 `b6194b45...e159`, unchanged).
**Runs log:** [`exp03/research/runs_log.md`](exp03/research/runs_log.md).

> **Scope clarification.** The earlier planning label "zero-shot transfer" for EXP-03 does not describe the executed scope. The final locked protocol (`exp03_locked.yaml`, v1.0) defines EXP-03 as an analysis of physical structure and measurement dependence in frozen latent representations, covering A1, A2, B1, B2 and C1. This is a scope clarification, not a claim that a separate zero-shot transfer study was completed or formally cancelled.

**Pipeline**

| RUN | Unit | Output | pytest (cumulative) | Status |
|---|---|---|:-:|:-:|
| RUN-01 | `run_01_characterize.py` | 256 distributions + 256 PR values | 28 / 28 | ✅ Done |
| RUN-02 | `run_02_compare_bases.py` | 256 B1 + 256 B2 + manifest | 39 / 39 | ✅ Done |
| RUN-03 | `run_03_pr_mse.py` | 80 pairs + manifest + CSV | 57 / 57 | ✅ Done |

**Total tests:** 57 / 57 (28 in RUN-01, 11 in RUN-02, 18 in RUN-03).

**Locked analyses (5 / 5 executed)**

| ID | Description | Output |
|---|---|---|
| A1 | Distribution of φ across `b_te` | 256 distributions (mean + covariance + n) |
| A2 | Effective dimension (PR) across `b_te` | 256 PR values + eigenvalues |
| B1 | Distribution across `b_te` (recomputation) | 256 B1 + cross-validation (0 mismatches) |
| B2 | Effective dimension across `b_te` (recomputation) | 256 B2 + cross-validation (0 mismatches) |
| C1 | PR vs. MSE co-variation | 80 pairs (5 condition/config × 16 `b_tr`/`b_te`) |

**Key observations (EXP-03, descriptive only)**

| # | Observation | Evidence |
|:-:|---|---|
| O1 | PR range across 16 configurations: `[1.0009, 4.9086]` | `effective_dim.json` |
| O2 | RUN-02 recomputation matches RUN-01: 0 mismatches (`atol = 1e-6`) | `b1_comparison.json` |
| O3 | `b1_comparison.json` is byte-identical to `distributions.json` (SHA-256 `7e7fdd70...4ee0`) | Deterministic recomputation |
| O4 | C1: 80 pairs; PR is shared across conditions per `(config, b_tr, b_te)`; MSE differs | `c1_pr_mse_pairs.json` |
| O5 | C1: 3 unique configurations, 5 condition/config pairs, 48 unique `(config, b_tr, b_te)` tuples | `c1_pr_mse_pairs.json` |

**Non-commitments (EXP-03 v1.0)**

- No new VAE training and no snapshot generation.
- No modification of the frozen EXP-01 or EXP-02 artifacts.
- No statistical hypothesis tests, p-values, significance claims or thresholds.
- No causal or predictive claims.
- Exploratory analyses (A3, C2, C3) are deferred; excluded analyses (N1 to N9) are not executed.

**Release:** v0.3.0 on PyPI (2026-12-21).

**Documented process anomaly.** The message of commit `4be00cf` (RUN-02) stated that `runs_log.md` had been updated, but the committed tree showed the file unchanged. It was fixed retroactively in commit `02c23c9` (RUN-03), with no history rewrite, amend or rebase. See the [anomaly section of `run_03_report.md`](exp03/research/run_03_report.md#anomaly--runs_logmd-status).

**Final commit:** `02c23c9` on `origin/main` (2026-12-20). **EXP-03 is closed.**

---

<a id="exp-01"></a>

## EXP-01: Experiment design

| Element | Value |
|---|---|
| Training family | 1D TFIM (N = 12) |
| Transfer target | 1D XXZ antiferromagnet (N = 12) |
| Reference ground states | 16 (5 TFIM + 11 XXZ) |
| Snapshot datasets | 90 (2 arms × 45 configurations) |
| Arms | `primary_raw` and `sign_invariant` |
| Compared representations | frozen VAE φ, `zz_raw`, `symmetry_structure`, random-φ |
| Frozen protocol | v0.1 (`exp01/config/exp01_locked.yaml`) |

## Evidentiary discipline

**Verdict classes (EXP-01)**

| Class | Meaning | Exit code |
|---|---|:-:|
| **PASS** | `R²_φ ≥ 0.50` and `L_m > 0` for all applicable comparisons | 0 |
| **FAIL** | Strong negative: `U_m < 0` or `Q₀.₉₉₆₇(R²_φ) < 0.25` | 1 |
| **INDETERMINATE** | Neither positive nor strong negative | 2 |

**Rules**

- An INDETERMINATE verdict is a class of abstention, not a model error.
- Thresholds are frozen in advance. No post-hoc threshold adjustment is performed.
- The 90 EXP-01 datasets are never re-generated under any later analysis.

## Scope

**In scope**

- EXP-01: 90 snapshot datasets (2 arms × 45 configurations) built on 16 reference ground states, a two-layer verifier (L1 + T3) and a two-dimension verdict (L1 + T3 → final).
- EXP-02: measurement-basis interventions under the frozen protocol `exp02_locked.yaml`.
- EXP-03: a descriptive analysis of frozen latent representations under the frozen protocol `exp03_locked.yaml`.
- Frozen protocols, hash-verified artifacts and an acceptance-test suite (276 tests).
- Data figures and a draft PDF manuscript (EXP-01).
- A reproducible EXP-01 pipeline (`python3 exp01/src/run_04_analyze_results.py` → 47 / 48).

**Out of scope**

- Any claim about representation-learning quality in general.
- Generalisation beyond the datasets of each experiment.
- Statistical inference and causal claims for EXP-03.

**Deferred to future work**

- N = 16 sparse ED and N = 20 DMRG (originally planned for v0.2; no release is scheduled).
- A larger corpus (N = 1000+).
- Multi-architecture comparison.
- Exploratory EXP-03 analyses (A3, C2, C3).

## What is measured vs. what is claimed

**Documented**

- EXP-01: 90 snapshot datasets under the frozen protocol v0.1, all evaluated (90 / 90, 100%), on 16 reference ground states (5 TFIM + 11 XXZ).
- EXP-01 results: φ primary −0.203, φ `sign_invariant` −0.005, `zz_raw` +0.099, `symmetry_structure` +0.041 / +0.220.
- EXP-01: 47 / 48 gate items PASS (E02 BLOCKED).
- EXP-02: 64 snapshots, 8 VAEs, 64 φ, 80 MSE values, 60 bootstrap distributions and 6 H3 contrasts.
- EXP-03: 256 distributions, 256 PR values and 80 C1 pairs; 18 / 18 gate items PASS.
- 276 / 276 tests passing across the repository.

**Analytical (computed, not measured)**

- EXP-01: R² per model (4), per arm (2) and per cell (8); bootstrap distribution of ΔR² (B = 5000).
- EXP-03: all quantities are descriptive.

**Not claimed**

- That the 90 EXP-01 snapshot datasets form a statistically powered sample.
- That the verifier is complete or free of false positives.
- That φ transfer (or its absence) implies quantum-mechanical equivalence.
- That the negative EXP-01 result generalises beyond N = 12.
- That an INDETERMINATE verdict indicates a VAE error.
- That the sample size is sufficient for statistical inference.
- That EXP-03 is a zero-shot transfer study, or that it supports statistical, causal or predictive conclusions.

## Key findings (EXP-01)

| # | Observation | Evidence |
|:-:|---|---|
| O1 | 47 / 48 gate items PASS (E02 BLOCKED) | All gates |
| O2 | φ primary: R² = −0.203 (strong negative) | `primary_raw` arm |
| O3 | φ `sign_invariant`: R² = −0.005 (strong negative, ABS) | `sign_invariant` arm |
| O4 | `zz_raw`: +0.099 in both arms | `primary_raw` + `sign_invariant` |
| O5 | `symmetry_structure`: +0.041 → +0.220 | `primary_raw` → `sign_invariant` |
| O6 | 90 / 90 (100%) datasets evaluated | All 90 |
| O7 | E02 BLOCKED (`minimum_sst` unresolved) | Documented specification gap |

## Results (EXP-01)

| Verdict | Arms (of 2) | % |
|---|:-:|:-:|
| **Strong negative (ABS)** | **2** | **100%** |
| **Strong negative (AND)** | **1** | **50%** |
| **Positive** | **0** | **0%** |

**EXP-01 pass rate: 0 / 2 (0%). Strong negative in both arms.** This is a scientific verdict, not a software defect. For the positive EXP-02 H3 results, see `exp02/research/run_06_report.md`.

## Figures

The manuscript contains **18 figures**, stored in `docs/figures/`.

### Figure 01: Program map

<p align="center">
  <img src="docs/figures/Figure_01_ProgramMap.png" alt="Figure 01: Program map" width="900">
</p>

> **Figure 01.** Q-CAUSE program map: framework overview.

### Figure 02: Transfer matrix

<p align="center">
  <img src="docs/figures/Figure_02_TransferMatrix.png" alt="Figure 02: Transfer matrix" width="900">
</p>

> **Figure 02.** Transfer matrix: experimental design.

### Figure 03: Pipeline

<p align="center">
  <img src="docs/figures/Figure_03_Pipeline.png" alt="Figure 03: Pipeline" width="900">
</p>

> **Figure 03.** End-to-end pipeline.

### Figure 04: Parameter grid

<p align="center">
  <img src="docs/figures/Figure_04_ParameterGrid.png" alt="Figure 04: Parameter grid" width="900">
</p>

> **Figure 04.** Parameter grid for TFIM and XXZ.

### Figure 05: VAE architecture

<p align="center">
  <img src="docs/figures/Figure_05_VAEArchitecture.png" alt="Figure 05: VAE architecture" width="900">
</p>

> **Figure 05.** VAE architecture.

### Figure 06: Magnitude

<p align="center">
  <img src="docs/figures/Figure_06_Magnitude.png" alt="Figure 06: Magnitude" width="900">
</p>

> **Figure 06.** Magnitude analysis: `M_AF²` ranges.

### Figure 07: Energies

<p align="center">
  <img src="docs/figures/Figure_07_Energies.png" alt="Figure 07: Energies" width="900">
</p>

> **Figure 07.** Reference ground-state energies `E₀/N`.

### Figure 08: Decision rule

<p align="center">
  <img src="docs/figures/Figure_08_DecisionRule.png" alt="Figure 08: Decision rule" width="900">
</p>

> **Figure 08.** Pre-registered decision rule.

### Figure 09: VAE training

<p align="center">
  <img src="docs/figures/Figure_09_VAETraining.png" alt="Figure 09: VAE training" width="900">
</p>

> **Figure 09.** VAE training curves.

### Figure 10: R² comparison

<p align="center">
  <img src="docs/figures/Figure_10_R2.png" alt="Figure 10: R² comparison" width="900">
</p>

> **Figure 10.** R² comparison across models and arms.

### Figure 11: Bootstrap

<p align="center">
  <img src="docs/figures/Figure_11_Bootstrap.png" alt="Figure 11: Bootstrap" width="900">
</p>

> **Figure 11.** Paired bootstrap distributions (B = 5000).

### Figure 12: ΔR²

<p align="center">
  <img src="docs/figures/Figure_12_DeltaR2.png" alt="Figure 12: ΔR²" width="900">
</p>

> **Figure 12.** ΔR² distributions.

### Figure 13: Arms comparison

<p align="center">
  <img src="docs/figures/Figure_13_Arms.png" alt="Figure 13: Arms comparison" width="900">
</p>

> **Figure 13.** `primary_raw` vs. `sign_invariant` arms.

### Figure 14: Threshold gap

<p align="center">
  <img src="docs/figures/Figure_14_ThresholdGap.png" alt="Figure 14: Threshold gap" width="900">
</p>

> **Figure 14.** Threshold gap analysis.

### Figure 15: Gates

<p align="center">
  <img src="docs/figures/Figure_15_Gates.png" alt="Figure 15: Gates" width="900">
</p>

> **Figure 15.** EXP-01 gate status A to E (47 / 48 PASS).

### Figure 16: Hypotheses

<p align="center">
  <img src="docs/figures/Figure_16_Hypotheses.png" alt="Figure 16: Hypotheses" width="900">
</p>

> **Figure 16.** Evaluation of hypotheses H1 to H3 (descriptive only).

### Figure 17: LOO floor

<p align="center">
  <img src="docs/figures/Figure_17_LOOFloor.png" alt="Figure 17: LOO floor" width="900">
</p>

> **Figure 17.** Leave-one-out floor analysis.

### Figure 18: Outlook

<p align="center">
  <img src="docs/figures/Figure_18_Outlook.png" alt="Figure 18: Outlook" width="900">
</p>

> **Figure 18.** Outlook as planned at the time of the EXP-01 manuscript (EXP-02 and EXP-03).

## Acceptance tests

The verifier's behavior is pinned by pytest suites in `exp01/tests/`, `exp02/tests/` and `exp03/tests/`.

| Suite | Test files | Tests |
|---|:-:|:-:|
| EXP-01 + EXP-02 | 30 (16 + 14) | 219 |
| EXP-03 | 3 | 57 |
| **Total** | **33** | **276** |

The 219 figure is the reported EXP-01 + EXP-02 total (from `CHANGELOG.md`, v0.2.1). The split between EXP-01 and EXP-02 is not reported separately here.

## Gates

**EXP-01 gates**

| Gate | Items | Status |
|---|---:|---|
| A: Config and data | 8 / 8 | ✅ PASS |
| B: Training | 14 / 14 | ✅ PASS |
| C: Analysis | 15 / 15 | ✅ PASS |
| D: Unit tests | 5 / 5 | ✅ PASS |
| E: Integration | 5 / 6 | ✅ PASS (E02 BLOCKED) |
| **Total** | **47 / 48** | ✅ **PASS** |

**E02 BLOCKED:** the `minimum_sst` threshold is unresolved (`get_minimum_sst()` returns `None`). This is documented as a specification gap, not a failure.

**EXP-03 gates (18 / 18 passed)**

| Gate | Items | Status |
|---|---:|---|
| A: Scope and determinism | 5 / 5 | ✅ PASS |
| B: Coverage and integrity | 7 / 7 | ✅ PASS |
| C: Output schema | 6 / 6 | ✅ PASS |
| **Total** | **18 / 18** | ✅ **PASS** |

## Artifacts

**EXP-01.** The 90 snapshot datasets under `exp01/artifacts/` are the authoritative corpus. Each run directory contains:

- `snapshots.{int8,json}`: the extracted snapshots.
- A `manifest.json` entry: metadata and SHA-256 hash.
- An `evaluation.json` entry: the L1 verdict, the T3 verdict and the final verdict.

**EXP-03.** Artifacts under `exp03/artifacts/`:

- `distributions.json` (256 entries, RUN-01): mean, covariance and n per `(config, b_tr, b_te)`.
- `effective_dim.json` (256 entries, RUN-01): PR and eigenvalues per `(config, b_tr, b_te)`.
- `b1_comparison.json` (256 entries, RUN-02): byte-identical to `distributions.json` (SHA-256 `7e7fdd70...4ee0`).
- `b2_pr_comparison.json` (256 entries, RUN-02): PR across `b_te`.
- `c1_pr_mse_pairs.json` (80 entries, RUN-03): PR vs. MSE pairs (SHA-256 `21bac828...35c967`).
- `c1_pr_mse_pairs.csv` (80 entries, LF line endings, SHA-256 `986bad36...5d972b`).
- `run_01_manifest.json`, `run_02_manifest.json`, `run_03_manifest.json`: SHA-256 manifests.

EXP-03 reads `exp02/artifacts/tau/mse_grid.json` (MSE source, SHA-256 `224404b0...4292`) and `exp03/artifacts/effective_dim.json` (PR source) as frozen inputs. It does not recompute PR or MSE.

## Methodological choices (EXP-01)

**Model**

| Parameter | Value |
|---|---|
| Unit of analysis | One snapshot dataset (arm × parameter) |
| Comparison type | Stratified (2 arms × 5 to 11 parameters) |
| Evidence extraction | L1 (Lanczos ED), T3 (frozen VAE + Ridge probe) |
| Final verdict | `derive_final(L1, T3)` |
| Protocol | v0.1 (frozen, SHA-256 hashed) |
| Frozen parameters | N = 12, d = 8, B = 5000 |
| Generator | Lanczos ED |
| Immutability | The 90 datasets are never re-generated |

**Evaluation protocol**

| Step | Method |
|---|---|
| Source selection | 90 datasets from EXP-01 v0.1 |
| Frozen methodology | `exp01/config/exp01_locked.yaml` |
| Acceptance tests | pytest suite (198 tests at v0.1; see [Acceptance tests](#acceptance-tests)) |
| Comparative synthesis | R² per model and per arm |
| Hypotheses | H1 to H3 stated, descriptive only |
| Reproducibility | 90 `evaluation.json` files, data figures, 47 / 48 gates |

## Open questions

The following are **independent research opportunities**, not commitments.

| ID | Question | Status |
|---|---|---|
| **OQ-01** | N = 16 sparse ED | Open (future) |
| **OQ-02** | N = 20 DMRG | Open (future) |
| **OQ-03** | Phase discrimination (the earlier planning label for EXP-02, which was executed as measurement-basis interventions) | Open (future) |
| **OQ-04** | EXP-03 (physical structure and measurement dependence) | Closed 2026-12-20 (released as v0.3.0) |
| **OQ-05** | Larger corpus (N = 1000+) | Open (future) |
| **OQ-06** | Multi-architecture comparison | Open (future) |
| **OQ-07** | Generalisation beyond N = 12 | Open (future) |
| **OQ-08** | Different Hamiltonian pairs | Open (future) |
| **OQ-09** | Better VAE architectures | Open (future) |

## Manuscript

A manuscript is included in `paper/`:

| File | Description |
|---|---|
| [`paper/Q-CAUSE_EXP-01.pdf`](paper/Q-CAUSE_EXP-01.pdf) | Draft manuscript, EXP-01 (31 pages) |
| `paper/Q-CAUSE_EXP-01.html` | HTML rendering |
| `paper/00_abstract.md` to `paper/06_back_matter.md` | Markdown chapters |
| `paper/md/` | Markdown source (`appendix_a.md`, `refs.md`, `s1.md` to `s6.md`) |
| `paper/before.tex`, `paper/header.tex` | LaTeX source |
| `paper/build_pdf.py`, `paper/build.sh` | PDF build |
| `paper/figs.py`, `paper/style.css`, `paper/bg.png`, `paper/bg.py`, `paper/autowidth.py`, `paper/derived.json` | Build helpers |

## Installation and reproduction

```bash
pip install q-cause
```

To reproduce the EXP-01 gate report from the frozen artifacts:

```bash
python3 exp01/src/run_04_analyze_results.py   # expected: 47/48 gates
```

The EXP-02 and EXP-03 pipeline units are listed in their sections above. See `exp02/research/` and `exp03/research/` for run reports, run logs and checksums.

## Repository structure

```text
Q-CAUSE/
├── README.md                              # this file
├── PROJECT.md                             # full project charter (15 sections)
├── CHANGELOG.md                           # version history (v0.2.1 current)
├── EXECUTION_SUMMARY.md                   # EXP-01 execution summary
├── INVENTORY.md                           # artifact inventory
├── OSF_REGISTRATION.md                    # pre-registration
├── CITATION.cff                           # CFF 1.2.0
├── AUTHORS.md                             # authors and contributors
├── LICENSE                                # MIT (code) + CC BY 4.0 (docs)
├── CONTRIBUTING.md
├── SECURITY.md
├── ENVIRONMENT.md
├── DEPLOY.md
├── INSTALL.md
├── MANIFEST.in
├── pyproject.toml
├── upload_qcause.py                       # PyPI upload helper
├── exp03_exploration.md                   # EXP-03 exploration notes
├── run_log.json                           # EXP-01 execution/gate log
│
├── dist/                                  # distribution artifacts (built packages)
│   ├── q_cause-0.2.1-py3-none-any.whl
│   └── q_cause-0.2.1.tar.gz
│
├── docs/                                  # public documentation (site, guides)
│   ├── index.html
│   ├── dashboard.html
│   ├── documentation.html
│   ├── reports.html
│   ├── project.json
│   ├── robots.txt
│   ├── sitemap.xml
│   └── figures/                           # Figure_01 ... Figure_18 (PNG)
│
├── paper/
│   ├── Q-CAUSE_EXP-01.pdf                 # draft manuscript
│   ├── Q-CAUSE_EXP-01.html                # HTML rendering
│   ├── 00_abstract.md ... 06_back_matter.md
│   ├── before.tex, header.tex             # LaTeX source
│   ├── build_pdf.py, build.sh             # PDF build
│   ├── figs.py, style.css, bg.png, bg.py, autowidth.py, derived.json
│   └── md/                                # Markdown chapters
│       ├── appendix_a.md, refs.md
│       └── s1.md ... s6.md
│
├── exp01/                                 # EXP-01 (cross-family transfer)
│   ├── config/exp01_locked.yaml           # locked protocol
│   ├── data/                              # ED/DMRG references, snapshots
│   │   ├── raw_ref/
│   │   └── snapshots/
│   ├── artifacts/                         # gate reports, φ weights, probe outputs
│   │   ├── final_reports/
│   │   ├── gates/
│   │   ├── probes/
│   │   └── vae_phi/
│   ├── src/                               # 12 modules
│   │   ├── __init__.py
│   │   ├── analysis_helpers.py, baselines.py, bootstrap.py
│   │   ├── exp01_checks.py, linear_probe.py, snapshots_reader.py
│   │   ├── run_01_generate_snapshots.py, run_02_verify_gates.py
│   │   ├── run_03_train_phi_and_lp.py, run_04_analyze_results.py
│   │   └── vae_model.py
│   ├── tests/                             # 16 test files
│   └── research/                          # checklist, test matrix, amendments
│       └── amendments/
│
├── exp02/                                 # EXP-02 (measurement-basis interventions)
│   ├── config/exp02_locked.yaml           # locked protocol
│   ├── data/snapshots/
│   ├── artifacts/
│   │   ├── phi/                           # 64 φ matrices
│   │   ├── tau/                           # MSE grid, α, probes, bootstrap, H3
│   │   └── vae_phi/                       # 8 VAE weights
│   ├── src/                               # RUN modules + helpers
│   │   ├── run_01_generate_all_bases.py ... run_06_h3.py
│   │   └── (helpers: bases, bootstrap, ed_solver, mse_probe, rotation, tau_estimator, vae_model, analysis_helpers)
│   ├── tests/                             # 14 test files
│   └── research/                          # reports, checklist, test matrix
│       ├── run_01_report.md ... run_06_report.md
│       ├── runs_log.md, checklist_v1_0.md, test_matrix_v1_0.md
│       ├── checksums_run_*.sha256
│       └── splits_*.md
│
└── exp03/                                 # EXP-03 (physical structure and measurement dependence, closed)
    ├── config/exp03_locked.yaml           # locked protocol v1.0
    ├── artifacts/                         # distributions, effective_dim, C1 pairs, manifests
    │   ├── distributions.json, effective_dim.json
    │   ├── b1_comparison.json, b2_pr_comparison.json
    │   ├── c1_pr_mse_pairs.json, c1_pr_mse_pairs.csv
    │   └── run_01_manifest.json, run_02_manifest.json, run_03_manifest.json
    ├── src/
    │   ├── run_01_characterize.py
    │   ├── run_02_compare_bases.py
    │   └── run_03_pr_mse.py
    ├── tests/                             # 3 test files (57 tests)
    └── research/                          # runs log, scope, reports, inventory
        ├── run_01_report.md ... run_03_report.md
        ├── run_03_scope.md, runs_log.md
        ├── checklist_v1_0.md, test_matrix_v1_0.md
        └── exploration.md, inventory_report.md, inventory_raw.txt
```

## Repositories

| Platform | URL |
|---|---|
| GitHub | <https://github.com/gitdeeper17/q-cause> |
| GitLab | <https://gitlab.com/gitdeeper17/q-cause> |
| Gitea | <https://gitea.com/gitdeeper17/q-cause> |
| Codeberg | <https://codeberg.org/gitdeeper17/q-cause> |
| Bitbucket | <https://bitbucket.org/gitdeeper-17/q-cause> |
| PyPI | <https://pypi.org/project/q-cause/> |
| Website (primary) | <https://gitdeeper17.github.io/q-cause/> |
| Website (backup) | <https://q-cause.netlify.app/> |
| AsPredicted | <https://aspredicted.org/aq8vq2.pdf> |
| OSF | <https://doi.org/10.17605/OSF.IO/4M35K> |
| Zenodo (v0.2.1) | <https://doi.org/10.5281/zenodo.25445391> |
| Figshare | <https://doi.org/10.6084/m9.figshare.35401129> |

## What this project does not claim

- ✖ That the 90 EXP-01 snapshot datasets form a statistically powered sample.
- ✖ That the sample size is sufficient for statistical inference.
- ✖ That the verifier is complete or free of false positives.
- ✖ That φ transfer, or its absence, implies quantum-mechanical equivalence.
- ✖ That the negative EXP-01 result generalises beyond N = 12.
- ✖ That an INDETERMINATE verdict indicates a VAE error.
- ✖ That the 90 EXP-01 datasets are re-generated under any later analysis.
- ✖ That EXP-03 is a zero-shot transfer study, or that it supports statistical, causal or predictive conclusions.

## Limitations

| # | Experiment | Limitation | Description |
|:-:|:-:|---|---|
| L1 | EXP-01 | Scope boundary | The analysis is bounded by the 90 datasets under the frozen protocol v0.1. |
| L2 | EXP-01 | Small system size | N = 12 only. N = 16 and N = 20 are deferred. |
| L3 | EXP-01 | Negative result | A negative result under this protocol does not establish that no transferable representation exists. |
| L4 | EXP-01 | Sample size | N = 90: descriptive, not statistically powered. |
| L5 | EXP-01 | Single architecture | One VAE architecture and one Ridge linear probe. |
| L6 | EXP-01 | Single Hamiltonian pair | TFIM to XXZ only. |
| L7 | EXP-01 | Unresolved gate | E02 is BLOCKED because `minimum_sst` is unresolved. |
| L8 | EXP-01 | No generalisation | Results do not generalise beyond the 90 datasets. |
| L9 | EXP-03 | Coverage | C1 uses 3 unique configurations (`tfim_1.50`, `xxz_2.25`, `xxz_2.50`) and 5 condition/config pairs. |
| L10 | EXP-03 | Non-independence | The 80 C1 rows are not 80 independent observations: PR is shared per `(config, b_tr, b_te)` across conditions. |
| L11 | EXP-03 | Descriptive only | No statistical tests, p-values, significance claims or thresholds. |
| L12 | EXP-03 | Released | EXP-03 released as v0.3.0 on PyPI (2026-12-21). |

> **Methodological note (EXP01-MF-001).** The EXP-01 analysis path (`train_and_bootstrap_lp()`) selects the Ridge α on the full training Δ grid before leave-one-out cross-validation. The evaluation is therefore not a strict nested LOO-CV. The reported R² values are correct for the α used. See `PROJECT.md`, section "Methodological Findings", for details. EXP-02 does not inherit this issue.

## Citation

If you use Q-CAUSE in your research, please cite:

**APA (current release, v0.2.1)**

> Baladi, S. (2026). *Q-CAUSE v0.2.1: Measurement-Basis Interventions (EXP-02)* (Version 0.2.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25445391

**Previous releases**

> Baladi, S. (2026). *Q-CAUSE v0.2.0: Measurement-Basis Interventions (EXP-02)* (Version 0.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25418492

> Baladi, S. (2026). *Q-CAUSE: Quantum Causal Attribution Under Shifting Environments* (Version 0.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25371981

Concept DOI (all versions): <https://doi.org/10.5281/zenodo.25371980>
Alternative DOI (Figshare): <https://doi.org/10.6084/m9.figshare.35401129>

**Pre-registration**

- AsPredicted #332897: <https://aspredicted.org/aq8vq2.pdf>
- OSF: <https://doi.org/10.17605/OSF.IO/4M35K>

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@software{baladi2026qcausev021,
  author    = {Baladi, Samir},
  title     = {Q-CAUSE v0.2.1: Measurement-Basis Interventions (EXP-02)},
  year      = {2026},
  version   = {0.2.1},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25445391},
  url       = {https://doi.org/10.5281/zenodo.25445391},
  note      = {Concept DOI: 10.5281/zenodo.25371980. Previous versions: v0.2.0 (10.5281/zenodo.25418492), v0.1.0 (10.5281/zenodo.25371981). Alternative DOI (Figshare): 10.6084/m9.figshare.35401129. AsPredicted #332897. OSF: 10.17605/OSF.IO/4M35K}
}
```

</details>

## Author

**Samir Baladi**, author and coordinating editor

| | |
|---|---|
| Affiliation | Ronin Institute / Rite of Renaissance |
| Email | gitdeeper@gmail.com |
| ORCID | [0009-0003-8903-0029](https://orcid.org/0009-0003-8903-0029) |
| GitHub | [gitdeeper17](https://github.com/gitdeeper17) |

## License

- **Documentation and manuscript:** CC BY 4.0 (see [LICENSE](LICENSE)).
- **Code (analysis modules, tests):** MIT.

---

<div align="center">

**Q-CAUSE v0.3.0** (EXP-01, EXP-02, and EXP-03): quantum causal attribution under shifting environments.

© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance

DOI: 10.5281/zenodo.25445391 (v0.2.1) · 10.5281/zenodo.25418492 (v0.2.0) · 10.5281/zenodo.25371981 (v0.1.0) · Figshare: 10.6084/m9.figshare.35401129 · OSF: 10.17605/OSF.IO/4M35K · AsPredicted #332897 · PyPI: q-cause · ORCID: 0009-0003-8903-0029

</div>
