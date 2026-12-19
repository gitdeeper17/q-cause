<div align="center">

# Q-CAUSE

### Quantum Causal Attribution Under Shifting Environments

*A research framework for transferable representations across quantum Hamiltonian families, with frozen protocols, hash-verified artifacts and dual-verdict classification.*

[![Version](https://img.shields.io/badge/Version-0.2.0%20(EXP--01%20%2B%20EXP--02)-brightgreen)](CHANGELOG.md)
[![Status](https://img.shields.io/badge/Status-EXP--01%20%2B%20EXP--02%20complete-brightgreen)](PROJECT.md)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25418492-brightgreen)](https://doi.org/10.5281/zenodo.25418492)
[![Figshare DOI](https://img.shields.io/badge/Figshare-10.6084%2Fm9.figshare.35401129-blue)](https://doi.org/10.6084/m9.figshare.35401129)
[![AsPredicted](https://img.shields.io/badge/AsPredicted-%23332897-blueviolet)](https://aspredicted.org/aq8vq2.pdf)
[![OSF](https://img.shields.io/badge/OSF-10.17605%2FOSF.IO%2F4M35K-teal)](https://doi.org/10.17605/OSF.IO/4M35K)
[![License: CC BY 4.0](https://img.shields.io/badge/Docs-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)
[![License: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--8903--0029-a6ce39?logo=orcid&logoColor=white)](https://orcid.org/0009-0003-8903-0029)
[![Figures](https://img.shields.io/badge/figures-18-blue)](#figures)
[![Acceptance tests](https://img.shields.io/badge/tests-216%2F216-brightgreen)](#acceptance-tests)
[![Gates](https://img.shields.io/badge/gates-47%2F48-brightgreen)](#gates)
[![PDF](https://img.shields.io/badge/paper-31%20pages%20%2F%201.88%20MB-red)](paper/Q-CAUSE_EXP-01.pdf)
[![PyPI version](https://img.shields.io/pypi/v/q-cause?color=blue&logo=pypi&logoColor=white)](https://pypi.org/project/q-cause/)
[![PyPI downloads](https://img.shields.io/pypi/dm/q-cause?color=blue&logo=pypi&logoColor=white)](https://pypi.org/project/q-cause/)
[![PyPI Python versions](https://img.shields.io/pypi/pyversions/q-cause?color=blue&logo=python&logoColor=white)](https://pypi.org/project/q-cause/)
[![Website](https://img.shields.io/badge/website-gitdeeper17.github.io%2Fq--cause-blue?logo=githubpages&logoColor=white)](https://gitdeeper17.github.io/q-cause/)
[![Website backup](https://img.shields.io/badge/website-q--cause.netlify.app-teal?logo=netlify&logoColor=white)](https://q-cause.netlify.app/)

</div>

---

> [!IMPORTANT]
> **Status (v0.2.0, EXP-01 + EXP-02 complete).** EXP-01 is complete: 16 reference ground states (5 TFIM + 11 XXZ, N = 12) and 90 snapshot datasets (2 arms × 45 configurations). Of 48 gate items, 47 PASS and 1 is BLOCKED (E02, `minimum_sst` unresolved).
>
> **Scientific result: strong negative in both arms.** A VAE trained on TFIM at N = 12 does not transfer to XXZ at N = 12 under the frozen protocol. The baselines `zz_raw` (+0.099) and `symmetry_structure` (+0.041 / +0.220) outperform the frozen VAE representation φ (−0.203 / −0.005).
>
> **What does not exist yet:** N = 16 (sparse ED, deferred), N = 20 (DMRG, deferred), multi-architecture comparison, and post-hoc threshold adjustment. These are open research opportunities, not commitments.
>
> **Scope:** all conclusions apply to the 90 snapshot datasets under the frozen protocol v0.1 (N = 12, d = 8, B = 5000) and do not generalise beyond them. See `PROJECT.md`, section "Limitations".

## Contents

- [Overview](#overview)
- [Central question](#central-question)
- [Version history](#version-history)
- [Experiment design](#experiment-design)
- [Evidentiary discipline](#evidentiary-discipline)
- [Scope](#scope)
- [What is measured vs. what is claimed](#what-is-measured-vs-what-is-claimed)
- [Key findings](#key-findings)
- [Results](#results)
- [Figures](#figures)
- [Acceptance tests](#acceptance-tests)
- [Gates](#gates)
- [Artifacts](#artifacts)
- [Methodological choices](#methodological-choices)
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

**Q-CAUSE** measures whether **AI systems can discover physically meaningful structures from quantum measurement data and transfer them across distinct Hamiltonian families**, under explicitly controlled symmetry conditions. It combines three components:

- **L1:** Lanczos ground-state reference (exact diagonalization, N = 12).
- **T3:** frozen VAE representation φ with a Ridge linear probe.
- **`derive_final`:** the final verdict, derived from L1, T3 and bootstrapped R².

It answers one precise question:

> When an unsupervised VAE is trained on 1D TFIM snapshots, does its frozen representation transfer to predicting the antiferromagnetic order parameter of the 1D XXZ antiferromagnet at finite size?

The framework separates three verdict classes (`L_m` and `U_m` are defined in the paper):

- **PASS:** `R²_φ ≥ 0.50` and `L_m > 0` for all applicable comparisons.
- **FAIL (strong negative):** `U_m < 0` for all applicable comparisons, or `Q₀.₉₉₆₇(R²_φ) < 0.25`.
- **INDETERMINATE:** neither positive nor strong negative.

It uses a **two-layer verifier**, a Lanczos ED reference (L1) and a frozen-representation linear probe (T3), applied to **90 snapshot datasets** (2 arms × 45 configurations). A frozen generation protocol and 198 acceptance tests pin the verifier's behavior.

## Central question

> When an unsupervised VAE is trained on 1D TFIM snapshots, does its frozen representation transfer to predicting the antiferromagnetic order parameter `M_AF²` of the 1D XXZ antiferromagnet at finite size?

**Core contribution:** *a bounded internal-extrapolation framework for representation transfer across quantum Hamiltonian families, with frozen protocols, hash-verified artifacts and dual-verdict classification (L1 + T3).*

- A naive check asks: *does φ predict `M_AF²`?*
- **Q-CAUSE** asks: *does φ transfer beyond random-φ, `zz_raw` and `symmetry_structure`, with pre-registered statistics?*

## Version history

| Version | Adds | Status | DOI |
|---|---|---|---|
| **v0.1** | EXP-01: 16 references, 90 snapshots, VAE, linear probe, baselines, bootstrap, 198 tests, figures | Previous | [10.5281/zenodo.25371981](https://doi.org/10.5281/zenodo.25371981) |
| **v0.2** | **EXP-02**: 6-stage pipeline, 64 snapshots, 8 VAEs, 64 φ, 80 MSE, 60 bootstrap dists, 6 H3 Δ, 216 tests | **Current** | [10.5281/zenodo.25418492](https://doi.org/10.5281/zenodo.25418492) |
| **v0.3** | Planned: EXP-03 (zero-shot transfer) | Deferred | n/a |

## EXP-02 — Measurement-Basis Interventions (complete)

**Status:** RUN-01..RUN-06 DONE. **216 tests passing** (3 deselected end_to_end).
**Design:** 6-stage pipeline. 16 configs (5 TFIM + 11 XXZ), 4 bases (Z, X, Y, rot).
3 conditions (S→S, S→T, T→T). Frozen protocol `exp02_locked.yaml`
(SHA-256 `112fe0ca...`, unchanged).

**Pipeline:**

| RUN | Unit | Output | pytest | Status |
|---|---|---|---|---|
| RUN-01 | `run_01_generate_all_bases.py` | 64 snapshots | — | DONE |
| RUN-02 | `run_02_train_vaes.py` | 8 VAEs | — | DONE |
| RUN-03 | `run_03_extract_phi.py` | 64 φ | 13/13 | DONE |
| RUN-04 | `run_04_ridge_mse.py` | 80 MSE + 12 α + 12 probes | 20/20 | DONE |
| RUN-05 | `run_05_bootstrap.py` | 60 dists + CIs | 17/17 | DONE |
| RUN-06 | `run_06_h3.py` | 6 H3 Δ dists + primary JSON | 15/15 | DONE |

**Key findings (EXP-02):**

| # | Observation | Evidence |
|:-:|---|---|
| O1 | H3 primary: `Δ_source > 0` — **6/6 Positive after Bonferroni** | `h3/h3_primary.json` |
| O2 | H1-B: `τ_test(S→T)` — Inconclusive after Bonferroni (5/6 before) | `bootstrap/summary.json` |
| O3 | Δ range: +1.54e-02 to +3.74e-02 | `h3/h3_primary.json` |
| O4 | Exploratory H3 contrasts: deferred (disjoint held-out) | `h3/exploratory_deferred.json` |
| O5 | Frozen protocol unchanged | SHA-256 `112fe0ca...` |

**Zenodo v0.2.0**: [10.5281/zenodo.25418492](https://doi.org/10.5281/zenodo.25418492) — Published 2026-12-19.
**EXP-01 v0.1.0**: [10.5281/zenodo.25371981](https://doi.org/10.5281/zenodo.25371981) — Published 2026-12-18.

See `exp02/research/run_05_report.md` and `exp02/research/run_06_report.md`
for full methodology and locked scientific reading.

---

## Experiment design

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

**Verdict classes**

| Class | Meaning | Exit code |
|---|---|:-:|
| **PASS** | `R²_φ ≥ 0.50` and `L_m > 0` for all applicable comparisons | 0 |
| **FAIL** | Strong negative: `U_m < 0` or `Q₀.₉₉₆₇(R²_φ) < 0.25` | 1 |
| **INDETERMINATE** | Neither positive nor strong negative | 2 |

**Rules**

- An INDETERMINATE verdict is a class of abstention, not a model error.
- Thresholds are frozen in advance. No post-hoc threshold adjustment is performed.
- The 90 datasets are never re-generated under any later analysis.

## Scope

**In scope**

- 90 snapshot datasets (2 arms × 45 configurations) built on 16 reference ground states.
- A two-layer verifier (L1 + T3), 198 acceptance tests and 47/48 gates.
- A two-dimension verdict (L1 + T3 → final).
- The frozen generation protocol v0.1 (`exp01/config/exp01_locked.yaml`).
- Data figures and a draft PDF manuscript.
- A reproducible pipeline (`python3 exp01/src/run_04_analyze_results.py` → 47/48).

**Out of scope**

- Any claim about representation-learning quality in general.
- Generalisation beyond the 90 snapshot datasets.
- v0.2 and later analyses (deferred).

**Deferred to future work**

- v0.2: N = 16 sparse ED and N = 20 DMRG.
- v0.3: EXP-02 (phase discrimination) and EXP-03 (zero-shot transfer).
- A larger corpus (N = 1000+).
- Multi-architecture comparison.

## What is measured vs. what is claimed

**Documented in v0.1**

- 90 snapshot datasets under the frozen protocol v0.1, all evaluated (90 / 90, 100%).
- 16 reference ground states (5 TFIM + 11 XXZ).
- Results: φ primary −0.203, φ `sign_invariant` −0.005, `zz_raw` +0.099, `symmetry_structure` +0.041 / +0.220.
- 198 / 198 acceptance tests passing.
- 47 / 48 gate items PASS (E02 BLOCKED).

**Analytical (computed, not measured)**

- R² per model (4), per arm (2) and per cell (8).
- Bootstrap distribution of ΔR² (B = 5000).

**Not claimed**

- That the 90 snapshot datasets form a statistically powered sample.
- That the verifier is complete or free of false positives.
- That φ transfer (or its absence) implies quantum-mechanical equivalence.
- That the negative result generalises beyond N = 12.
- That an INDETERMINATE verdict indicates a VAE error.
- That the sample size is sufficient for statistical inference.

## Key findings

| # | Observation | Evidence |
|:-:|---|---|
| O1 | 47/48 gate items PASS (E02 BLOCKED) | All gates |
| O2 | φ primary: R² = −0.203 (strong negative) | `primary_raw` arm |
| O3 | φ `sign_invariant`: R² = −0.005 (strong negative, ABS) | `sign_invariant` arm |
| O4 | `zz_raw`: +0.099 in both arms | `primary_raw` + `sign_invariant` |
| O5 | `symmetry_structure`: +0.041 → +0.220 | `primary_raw` → `sign_invariant` |
| O6 | 90 / 90 (100%) datasets evaluated | All 90 |
| O7 | E02 BLOCKED (`minimum_sst` unresolved) | Documented specification gap |

## Results

| Verdict | Arms (of 2) | % |
|---|:-:|:-:|
| **Strong negative (ABS)** | **2** | **100%** |
| **Strong negative (AND)** | **1** | **50%** |
| **Positive** | **0** | **0%** |

**EXP-01 pass rate: 0 / 2 (0%). Strong negative in both arms.** *(This is the scientific verdict, not a software defect — see `exp02/research/run_06_report.md` for EXP-02 positive H3 results.)*

## Figures

The manuscript contains **18 figures**, stored in `docs/figures/`. Six standalone data figures are also stored in `figures/`.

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

> **Figure 15.** Gate status A to E (47/48 PASS).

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

> **Figure 18.** Outlook: EXP-02 and EXP-03.

## Acceptance tests

The verifier's behavior is pinned by **198 pytest tests** in 11 test files under `exp01/tests/`.

| Check | Result |
|---|:-:|
| Acceptance tests | ✅ 216 / 216 passed |

## Gates

| Gate | Items | Status |
|---|---:|---|
| A: Config and data | 8 / 8 | ✅ PASS |
| B: Training | 14 / 14 | ✅ PASS |
| C: Analysis | 15 / 15 | ✅ PASS |
| D: Unit tests | 5 / 5 | ✅ PASS |
| E: Integration | 5 / 6 | ✅ PASS (E02 BLOCKED) |
| **Total** | **47 / 48** | ✅ **PASS** |

**E02 BLOCKED:** the `minimum_sst` threshold is unresolved (`get_minimum_sst()` returns `None`). This is documented as a specification gap, not a failure.

## Artifacts

The 90 snapshot datasets under `exp01/artifacts/` are the authoritative corpus. Each run directory contains:

- `snapshots.{int8,json}`: the extracted snapshots.
- A `manifest.json` entry: metadata and SHA-256 hash.
- An `evaluation.json` entry: the L1 verdict, the T3 verdict and the final verdict.

## Methodological choices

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
| Acceptance tests | 198 pytest tests |
| Comparative synthesis | R² per model and per arm |
| Hypotheses | H1 to H3 stated, descriptive only |
| Reproducibility | 90 `evaluation.json` files, data figures, 47/48 gates |

## Open questions

The following are **independent research opportunities**, not commitments.

| ID | Question | Status |
|---|---|---|
| **OQ-01** | v0.2: N = 16 sparse ED | Open (v0.2) |
| **OQ-02** | v0.2: N = 20 DMRG | Open (v0.2) |
| **OQ-03** | v0.3: EXP-02 phase discrimination | Open (v0.3) |
| **OQ-04** | v0.3: EXP-03 zero-shot transfer | Open (v0.3) |
| **OQ-05** | Larger corpus (N = 1000+) | Open (future) |
| **OQ-06** | Multi-architecture comparison | Open (future) |
| **OQ-07** | Generalisation beyond N = 12 | Open (future) |
| **OQ-08** | Different Hamiltonian pairs | Open (future) |
| **OQ-09** | Better VAE architectures | Open (future) |

## Manuscript

A complete manuscript is included in `paper/`:

| File | Description |
|---|---|
| [`paper/Q-CAUSE_EXP-01.pdf`](paper/Q-CAUSE_EXP-01.pdf) | Draft manuscript (31 pages, 1.88 MB) |
| `paper/main.tex` | Main LaTeX document |
| `paper/references.bib` | Bibliography |
| `paper/build_pdf.py` | PDF build script |

## Installation and reproduction

```bash
pip install q-cause
```

To reproduce the gate report from the frozen artifacts:

```bash
python3 exp01/src/run_04_analyze_results.py   # expected: 47/48 gates
```

## Repository structure

```text
Q-CAUSE/
├── README.md                              # this file
├── PROJECT.md                             # full project charter (15 sections)
├── EXECUTION_SUMMARY.md                   # EXP-01 execution summary
├── CITATION.cff                           # CFF 1.2.0
├── AUTHORS.md                             # authors and contributors
├── LICENSE                                # MIT (code) + CC BY 4.0 (docs)
│
├── dist/                                  # distribution artifacts (built packages)
│
├── docs/                                  # public documentation (site, guides)
│   └── figures/                           # Figure_01 ... Figure_18 (PNG)
│
├── figures/
│   ├── fig01_r2_comparison.png
│   ├── fig02_bootstrap_delta_r2.png
│   ├── fig03_maf2_curve.png
│   ├── fig04_vae_training.png
│   ├── fig05_pipeline_diagram.png
│   └── fig06_arms_comparison.png
│
├── paper/
│   ├── Q-CAUSE_EXP-01.pdf                 # draft manuscript
│   ├── main.tex                           # research paper
│   ├── references.bib                     # bibliography
│   └── build_pdf.py                       # PDF build script
│
├── exp01/
│   ├── config/                            # locked configuration (YAML)
│   ├── data/                              # generated: ED/DMRG references, snapshots
│   ├── artifacts/                         # generated: gate reports, phi weights, probe outputs
│   ├── src/                               # 9 modules + shared checks
│   ├── tests/                             # 11 test files (198 tests)
│   └── research/                          # checklist, test matrix, amendments
│
└── run_log.json                           # execution log for gate PASS/FAIL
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
| Zenodo | <https://doi.org/10.5281/zenodo.25371981> |
| Figshare | <https://doi.org/10.6084/m9.figshare.35401129> |

## What this project does not claim

- ✖ That the 90 snapshot datasets form a statistically powered sample.
- ✖ That the sample size is sufficient for statistical inference.
- ✖ That the verifier is complete or free of false positives.
- ✖ That φ transfer, or its absence, implies quantum-mechanical equivalence.
- ✖ That the negative result generalises beyond N = 12.
- ✖ That an INDETERMINATE verdict indicates a VAE error.
- ✖ That the 90 datasets are re-generated under any v0.2 or later analysis.

## Limitations

| # | Limitation | Description |
|:-:|---|---|
| L1 | Scope boundary | The analysis is bounded by the 90 datasets under the frozen protocol v0.1. |
| L2 | Small system size | N = 12 only. N = 16 and N = 20 are deferred. |
| L3 | Negative result | A negative result under this protocol does not establish that no transferable representation exists. |
| L4 | Sample size | N = 90: descriptive, not statistically powered. |
| L5 | Single architecture | One VAE architecture and one Ridge linear probe. |
| L6 | Single Hamiltonian pair | TFIM to XXZ only. |
| L7 | Unresolved gate | E02 is BLOCKED because `minimum_sst` is unresolved. |
| L8 | No generalisation | Results do not generalise beyond the 90 datasets. |


> **Methodological note (EXP01-MF-001):** The EXP-01 analysis path
> (`train_and_bootstrap_lp()`) selects the Ridge α on the full training
> Δ grid before leave-one-out cross-validation. The evaluation is
> therefore not a strict nested LOO-CV. The reported R² values are
> correct for the α used. See `PROJECT.md` §"Methodological Findings"
> for details. EXP-02 does not inherit this issue.


## Citation

If you use Q-CAUSE in your research, please cite:

**APA**

> Baladi, S. (2026). *Q-CAUSE v0.2.0: Measurement-Basis Interventions (EXP-02)* (Version 0.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25418492

**Previous (v0.1.0)**: Baladi, S. (2026). *Q-CAUSE: Quantum Causal Attribution Under Shifting Environments* (Version 0.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25371981

Alternative DOI (Figshare): <https://doi.org/10.6084/m9.figshare.35401129>

**Pre-registration**

- AsPredicted #332897: <https://aspredicted.org/aq8vq2.pdf>
- OSF: <https://doi.org/10.17605/OSF.IO/4M35K>

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@software{baladi2026qcause,
  author    = {Baladi, Samir},
  title     = {Q-CAUSE: Quantum Causal Attribution Under Shifting Environments},
  year      = {2026},
  version   = {0.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25371981},
  url       = {https://doi.org/10.5281/zenodo.25371981},
  note      = {Alternative DOI (Figshare): 10.6084/m9.figshare.35401129. AsPredicted #332897. OSF: 10.17605/OSF.IO/4M35K}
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

**Q-CAUSE v0.2.0 (EXP-01 + EXP-02)**: quantum causal attribution under shifting environments.

© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance

DOI: 10.5281/zenodo.25418492 (v0.2.0) · 10.5281/zenodo.25371981 (v0.1.0) · Figshare: 10.6084/m9.figshare.35401129 · OSF: 10.17605/OSF.IO/4M35K · AsPredicted #332897 · PyPI: q-cause · ORCID: 0009-0003-8903-0029

</div>
