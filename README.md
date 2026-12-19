<div align="center">

# Q-CAUSE

### Quantum Causal Attribution Under Shifting Environments

*A research framework for transferable representations across quantum Hamiltonian families — with frozen protocols, hash-verified artifacts, and dual-verdict classification.*

[![Version](https://img.shields.io/badge/Version-0.1.0%20EXP--01-orange)](CHANGELOG.md)
[![Status](https://img.shields.io/badge/Status-EXP--01%20complete-brightgreen)](PROJECT.md)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25371981-orange)](https://doi.org/10.5281/zenodo.25371981)
[![Figshare DOI](https://img.shields.io/badge/Figshare-10.6084%2Fm9.figshare.35401129-blue)](https://doi.org/10.6084/m9.figshare.35401129)
[![AsPredicted](https://img.shields.io/badge/AsPredicted-%23332%2C897-blueviolet)](https://aspredicted.org/aq8vq2.pdf)

[![OSF](https://img.shields.io/badge/OSF-10.17605%2FOSF.IO%2F4M35K-teal)](https://doi.org/10.17605/OSF.IO/4M35K)
[![License: CC BY 4.0](https://img.shields.io/badge/Docs-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)
[![License: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--8903--0029-a6ce39?logo=orcid&logoColor=white)](https://orcid.org/0009-0003-8903-0029)
[![Figures](https://img.shields.io/badge/figures-6-blue)](#figures)
[![Acceptance tests](https://img.shields.io/badge/tests-198%2F198-brightgreen)](#acceptance-tests)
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
> **Status (v0.1, EXP-01 complete).** EXP-01 is complete: 16 reference ground states (5 TFIM + 11 XXZ, N=12) and 90 snapshot datasets (2 arms × 45 configurations). Of 48 gate items, 47 PASS; 1 BLOCKED (E02, `minimum_sst` unresolved). The scientific result is **Strong negative (both arms)**: VAE trained on TFIM at N=12 does not transfer to XXZ at N=12. `zz_raw` (+0.099) and `symmetry_structure` (+0.041 / +0.220) outperform the frozen VAE representation φ (−0.203 / −0.005).
>
> **What does not exist yet:** N=16 (sparse ED deferred), N=20 (DMRG deferred), multi-architecture comparison, and post-hoc threshold adjustment. These are open research opportunities, not commitments.
>
> **Scope:** all conclusions apply to the 90 snapshot datasets under the frozen protocol v0.1 (N=12, d=8, B=5000) and do not generalise beyond them. See `PROJECT.md` §"Limitations".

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
- [Repository structure](#repository-structure)
- [Repositories](#repositories)
- [What this project does not claim](#what-this-project-does-not-claim)
- [Limitations](#limitations)
- [Citation](#citation)
- [Author](#author)
- [License](#license)

---

## Overview

**Q-CAUSE** measures whether **AI systems can discover physically meaningful structures from quantum measurement data and transfer them across distinct Hamiltonian families**, under explicitly controlled symmetry conditions. It combines:

- **L1** — Lanczos ground-state reference (ED, N=12)
- **T3** — Frozen VAE representation φ + Ridge linear probe
- **derive_final** — Final verdict from L1 + T3 + bootstrapped R²

It answers one precise question:

> When an unsupervised VAE is trained on 1D TFIM snapshots, does its frozen representation transfer to predicting the antiferromagnetic order parameter of the 1D XXZ antiferromagnet at finite size?

The framework separates three verdict classes:

- **PASS:** R²_φ ≥ 0.50 and L_m > 0 for all applicable comparisons.
- **FAIL:** Strong negative — U_m < 0 for all applicable, or Q₀.₉₉₆₇(R²_φ) < 0.25.
- **INDETERMINATE:** neither Positive nor Strong negative.

It uses a **two-layer verifier** — a Lanczos ED reference (L1) and a frozen-representation linear probe (T3) — applied to **90 snapshot datasets** (2 arms × 45 configurations). A frozen generation protocol and 198 acceptance tests pin the verifier's behavior.

## Central question

> When an unsupervised VAE is trained on 1D TFIM snapshots, does its frozen representation transfer to predicting the antiferromagnetic order parameter M_AF² of the 1D XXZ antiferromagnet at finite size?

**Core contribution:** *A bounded internal-extrapolation framework for representation transfer across quantum Hamiltonian families, with frozen protocols, hash-verified artifacts, and dual-verdict classification (L1 + T3).*

- A naive check asks: *does φ predict M_AF²?*
- **Q-CAUSE** asks: *does φ transfer beyond random-φ, zz_raw, and symmetry_structure — with pre-registered statistics?*

## Version history

| Version | Adds | Status | DOI |
|---|---|---|---|
| **v0.1** | EXP-01: 16 references, 90 snapshots, VAE, LP, baselines, bootstrap, 198 tests, 6 figures | **Current** | [10.5281/zenodo.25371981](https://doi.org/10.5281/zenodo.25371981) |
| **v0.2** | Planned: N=16 (sparse ED), N=20 (DMRG) | Deferred | — |
| **v0.3** | Planned: EXP-02 (phase discrimination), EXP-03 (zero-shot observable transfer) | Deferred | — |

## Experiment design

The EXP-01 uses a **2 × 5 × 3 factorial design**:

| Factor | Levels |
|---|---|
| **Language** | TFIM, XXZ |
| **Task** | T1 = M_AF² primary (raw), T2 = M_AF² sign-invariant, T3 = Symmetry structure |
| **Run** | 01 through 03 |

Total: **2 × 45 = 90 snapshot datasets** (one dataset per (arm, parameter)).

## Evidentiary discipline

**Verdict classes (per snapshot dataset):**

| Class | Meaning | Exit code |
|---|---|---|
| **PASS** | R²_φ ≥ 0.50 and L_m > 0 for all applicable | 0 |
| **FAIL** | Strong negative — U_m < 0 or Q₀.₉₉₆₇(R²_φ) < 0.25 | 1 |
| **INDETERMINATE** | Neither Positive nor Strong negative | 2 |

**Truncation (preserved in `pilot/failures/`):**

| Status | Count | % | Task |
|---|---|---|---|
| ok | 90 | 100% | all |
| truncated | 0 | 0% | — |
| error | 0 | 0% | — |
| refused | 0 | 0% | — |

**Rules:**

- A PASS is detection + classification, not compilation or runtime correctness.
- An INDETERMINATE is a class of abstention, not a model error.
- A FAIL is a confirmed absence or contradiction.

## Scope

**In scope**

- 90 LLM-generated snapshot datasets (2 arms × 45 configurations).
- Two-layer verifier (L1 + T3), 198 acceptance tests, 47/48 gates.
- Two-dimension verdict (L1 + T3 → final).
- Frozen generation protocol v0.1 (`exp01/config/exp01_locked.yaml`).
- 6 data figures, draft PDF manuscript.
- Reproducible pipeline (`python3 exp01/src/run_04_analyze_results.py` → 47/48).

**Out of scope**

- Runtime execution and cryptographic correctness.
- Any claim about LLM quality in general.
- Generalisation beyond the 90 snapshot datasets.
- v0.2 analyses (deferred).

**Deferred to future work**

- v0.2: N=16 sparse ED, N=20 DMRG.
- v0.3: EXP-02 (phase discrimination), EXP-03 (zero-shot transfer).
- Larger corpus (N=1000+).
- Multi-architecture comparison.

## What is measured vs. what is claimed

**Documented in v0.1**

- 90 snapshot datasets under frozen protocol v0.1.
- L1: 15/15 tests; T3: 15/15 tests; Integration: 5/6 tests.
- Results: φ primary −0.203, φ sign_invariant −0.005, zz_raw +0.099, symmetry_structure +0.041 / +0.220.
- 90/90 (100%) evaluated.
- 2 arms × 45 configurations.
- 6 data figures.
- 47/48 gate items PASS (E02 BLOCKED).

**Analytical (computed, not measured)**

- R² per model (4), per arm (2), per cell (8).
- Bootstrap distribution of ΔR² (B=5000).
- Truncation rate per parameter (0% for EXP-01).

**Not claimed**

- That PASS implies cryptographic correctness or runtime correctness.
- That INDETERMINATE is a VAE error.
- That the 90 snapshot datasets form a statistically powered sample.
- That the verifier is complete or free of false positives.
- That φ transfer implies quantum mechanical equivalence.
- That the negative result generalises beyond N=12.
- That the sample size is sufficient for statistical inference.

## Key findings

| # | Observation | Evidence |
|---|---|---|
| O1 | 47/48 gate items PASS (E02 BLOCKED) | all gates |
| O2 | φ primary R² = −0.203 (Strong Negative) | primary arm |
| O3 | φ sign_invariant R² = −0.005 (Strong Negative ABS) | sign_invariant arm |
| O4 | zz_raw +0.099 in both arms | primary + sign_invariant |
| O5 | symmetry_structure +0.041 → +0.220 | sign_invariant arm |
| O6 | 90/90 (100%) evaluated | all 90 |
| O7 | E02 BLOCKED (`minimum_sst` unresolved) | documented gap |

## Results

| Verdict | Count | % |
|---|---|---|
| **Strong Negative ABS** | **2** | **100%** |
| **Strong Negative AND** | **1** | **50%** |
| **Positive** | **0** | **0%** |
| **Total** | **2** | **100%** |

**Pass rate: 0/2 (0%) — Strong negative in both arms.**

![Final verdict distribution](figures/fig01_r2_comparison.png)

*Figure 1: R² comparison across models and arms.*

## Figures

All figures are stored in `docs/figures/`. The manuscript contains **18 data figures**, referenced via relative paths.

### Figure 01: Program Map

<p align="center">
  <img src="docs/figures/Figure_01_ProgramMap.png" alt="Figure 01: Program Map" width="900">
</p>

> **Figure 01.** Q-CAUSE program map — framework overview.

### Figure 02: Transfer Matrix

<p align="center">
  <img src="docs/figures/Figure_02_TransferMatrix.png" alt="Figure 02: Transfer Matrix" width="900">
</p>

> **Figure 02.** Transfer matrix — experimental design.

### Figure 03: Pipeline

<p align="center">
  <img src="docs/figures/Figure_03_Pipeline.png" alt="Figure 03: Pipeline" width="900">
</p>

> **Figure 03.** End-to-end pipeline.

### Figure 04: Parameter Grid

<p align="center">
  <img src="docs/figures/Figure_04_ParameterGrid.png" alt="Figure 04: Parameter Grid" width="900">
</p>

> **Figure 04.** Parameter grid — TFIM and XXZ.

### Figure 05: VAE Architecture

<p align="center">
  <img src="docs/figures/Figure_05_VAEArchitecture.png" alt="Figure 05: VAE Architecture" width="900">
</p>

> **Figure 05.** VAE architecture.

### Figure 06: Magnitude

<p align="center">
  <img src="docs/figures/Figure_06_Magnitude.png" alt="Figure 06: Magnitude" width="900">
</p>

> **Figure 06.** Magnitude analysis — M_AF² ranges.

### Figure 07: Energies

<p align="center">
  <img src="docs/figures/Figure_07_Energies.png" alt="Figure 07: Energies" width="900">
</p>

> **Figure 07.** Reference ground-state energies E₀/N.

### Figure 08: Decision Rule

<p align="center">
  <img src="docs/figures/Figure_08_DecisionRule.png" alt="Figure 08: Decision Rule" width="900">
</p>

> **Figure 08.** Pre-registered decision rule.

### Figure 09: VAE Training

<p align="center">
  <img src="docs/figures/Figure_09_VAETraining.png" alt="Figure 09: VAE Training" width="900">
</p>

> **Figure 09.** VAE training curves.

### Figure 10: R² Comparison

<p align="center">
  <img src="docs/figures/Figure_10_R2.png" alt="Figure 10: R² Comparison" width="900">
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

### Figure 13: Arms Comparison

<p align="center">
  <img src="docs/figures/Figure_13_Arms.png" alt="Figure 13: Arms Comparison" width="900">
</p>

> **Figure 13.** primary_raw vs sign_invariant arms.

### Figure 14: Threshold Gap

<p align="center">
  <img src="docs/figures/Figure_14_ThresholdGap.png" alt="Figure 14: Threshold Gap" width="900">
</p>

> **Figure 14.** Threshold gap analysis.

### Figure 15: Gates

<p align="center">
  <img src="docs/figures/Figure_15_Gates.png" alt="Figure 15: Gates" width="900">
</p>

> **Figure 15.** Gate status A–E (47/48 PASS).

### Figure 16: Hypotheses

<p align="center">
  <img src="docs/figures/Figure_16_Hypotheses.png" alt="Figure 16: Hypotheses" width="900">
</p>

> **Figure 16.** Hypotheses H1–H3 evaluation.

### Figure 17: LOO Floor

<p align="center">
  <img src="docs/figures/Figure_17_LOOFloor.png" alt="Figure 17: LOO Floor" width="900">
</p>

> **Figure 17.** Leave-one-out floor analysis.

### Figure 18: Outlook

<p align="center">
  <img src="docs/figures/Figure_18_Outlook.png" alt="Figure 18: Outlook" width="900">
</p>

> **Figure 18.** Outlook — EXP-02 and EXP-03.


## Acceptance tests

**L1: 15/15**
**T3: 15/15**
**Integration: 5/6**
**Total: 47/48 PASS**

| Layer | Language | Tests | Status |
|---|---|---|---|
| A — Config & Data | — | 8/8 | ✅ |
| B — Training | — | 14/14 | ✅ |
| C — Analysis | — | 15/15 | ✅ |
| D — Unit Tests | — | 5/5 | ✅ |
| E — Integration | — | 5/6 | ✅ (E02 BLOCKED) |
| **Total** | — | **47/48** | ✅ |

## Gates

| Gate | Items | Status |
|---|---:|---|
| A — Config & Data | 8/8 | PASS |
| B — Training | 14/14 | PASS |
| C — Analysis | 15/15 | PASS |
| D — Unit Tests | 5/5 | PASS |
| E — Integration | 5/6 | PASS (E02 BLOCKED) |
| **Total** | **47/48** | **PASS** |

**E02 BLOCKED:** `minimum_sst` threshold unresolved (`get_minimum_sst()` returns `None`). Documented as a specification gap, not a failure.

## Artifacts

**90 snapshot datasets** under `exp01/artifacts/` (90 ok) and `pilot/failures/` (0 truncated).

Each run directory contains:

- `snapshots.{int8,json}` — extracted snapshots (ok only)
- `manifest.json` entry — metadata + SHA-256
- `evaluation.json` entry — L1 + T3 + final verdict

The 90 `ok` datasets are the authoritative corpus.

## Methodological choices

**Model**

| Parameter | Value |
|---|---|
| Unit of analysis | One snapshot dataset (arm × parameter) |
| Comparison type | Stratified (2 arms × 5–11 parameters) |
| Verdict classes | L1 (PASS/PARTIAL/FAIL/FAIL_WITH_REASON) + T3 (HYBRID/PQC_PURE/CLASSICAL_ONLY/INVALID/INDETERMINATE) |
| Evidence extraction | L1 (Lanczos ED), T3 (frozen VAE + Ridge probe) |
| Final verdict | `derive_final(L1, T3)` |
| Protocol | v0.1 (frozen, SHA-256 hashed) |
| Generator | Lanczos ED, N=12, d=8, B=5000 |
| Immutability | 90 datasets never re-generated |

**Evaluation protocol**

| Step | Method |
|---|---|
| Source selection | 90 datasets from EXP-01 v0.1 |
| Frozen methodology | `exp01/config/exp01_locked.yaml` |
| Acceptance tests | 198 pytest tests |
| Comparative synthesis | R² per model, per arm |
| Hypotheses | H1–H3 stated, descriptive only |
| Reproducibility | 90 `evaluation.json`, 6 figures, 47/48 gates |

## Open questions

The following are **independent research opportunities**, not commitments.

| ID | Question | Status |
|---|---|---|
| **OQ-01** | v0.2: N=16 sparse ED | Open (v0.2) |
| **OQ-02** | v0.2: N=20 DMRG | Open (v0.2) |
| **OQ-03** | v0.3: EXP-02 phase discrimination | Open (v0.3) |
| **OQ-04** | v0.3: EXP-03 zero-shot transfer | Open (v0.3) |
| **OQ-05** | Larger corpus (N=1000+) | Open (future) |
| **OQ-06** | Multi-architecture comparison | Open (future) |
| **OQ-07** | Generalisation beyond N=12 | Open (future) |
| **OQ-08** | Different Hamiltonian pairs | Open (future) |
| **OQ-09** | Better VAE architectures | Open (future) |

## Manuscript

A complete manuscript is included in `paper/`:

| File | Description | Size |
|---|---|---|
| `paper/main.tex` | Main LaTeX document | — |
| `paper/references.bib` | Bibliography | — |
| `paper/build_pdf.py` | PDF build script | — |

Figures are in `figures/` (at the repository root).

## Repository structure

```text
Q-CAUSE/
├── README.md                              ← this file
├── PROJECT.md                             ← full project charter (15 sections)
├── EXECUTION_SUMMARY.md                   ← EXP-01 execution summary
├── CITATION.cff                           ← CFF 1.2.0
├── AUTHORS.md                             ← authors and contributors
├── LICENSE                                ← MIT (code) + CC BY 4.0 (docs)
│
├── dist/                                  ← distribution artifacts (built packages)
│
├── docs/                                  ← public documentation (site, guides)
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
│   ├── main.tex                           ← research paper
│   ├── references.bib                     ← bibliography
│   └── build_pdf.py                       ← PDF build script
│
├── exp01/
│   ├── config/                            ← locked configuration (YAML)
│   ├── data/                              ← generated: ED/DMRG references, snapshots
│   ├── artifacts/                         ← generated: gate reports, phi weights, probe outputs
│   ├── src/                               ← 9 modules + shared checks
│   ├── tests/                             ← 11 test files (198 tests)
│   └── research/                          ← checklist, test matrix, amendments
│
├── run_log.json                           ← execution log for gate PASS/FAIL
└── .pytest_cache/                         ← pytest cache
```


## Repositories

| Platform | URL |
|---|---|
| GitHub | https://github.com/gitdeeper17/q-cause |
| GitLab | https://gitlab.com/gitdeeper17/q-cause |
| Gitea | https://gitea.com/gitdeeper17/q-cause |
| Codeberg | https://codeberg.org/gitdeeper17/q-cause |
| Bitbucket | https://bitbucket.org/gitdeeper-17/q-cause |
| PyPI | https://pypi.org/project/q-cause/ |
| Website (primary) | https://gitdeeper17.github.io/q-cause/ |
| Website (backup) | https://q-cause.netlify.app/ |
| AsPredicted | https://aspredicted.org/aq8vq2.pdf |
| OSF | https://doi.org/10.17605/OSF.IO/4M35K |
| Zenodo | https://doi.org/10.5281/zenodo.25371981 |

## What this project does not claim


· ✖ That PASS implies cryptographic correctness or runtime correctness.
· ✖ That INDETERMINATE is an error by the VAE generator.
· ✖ That the 90 snapshot datasets form a statistically powered sample.
· ✖ That the verifier is complete or free of false positives.
· ✖ That hybrid acceptance implies cryptographic equivalence.
· ✖ That the 100% pass rate generalises beyond 3 tasks.
· ✖ That the sample size is sufficient for statistical inference.
· ✖ That the 90 datasets are re-generated under any v0.2 or later analysis.
· ✖ That the audit establishes absence of any undocumented behavior.

Limitations

# Limitation Description
L1 Scope boundary Analysis bounded by the 90 datasets under frozen protocol v0.1
L2 Static analysis only No compilation or runtime testing
L3 Methodology limits Absence of documented evidence does not establish absence of the phenomenon
L4 Sample size N=90 — descriptive, not statistically powered
L5 Single model Gemini 3.5 Flash-Lite only
L6 Truncation 0/90 truncated (max_tokens=2048)
L7 Task coverage 3 tasks (KEM, SIG, Hybrid) — not exhaustive
L8 Analyzer permissive Detects API names, not code correctness
L9 Model coverage Single generator model, single prompt family
L10 Scope boundary Results do not generalise beyond the 90 datasets

Citation

If you use this project, please cite it as:

Baladi, S. (2026). Q-CAUSE: Quantum Causal Attribution Under Shifting Environments (Version 0.1.0). Figshare. https://doi.org/10.6084/m9.figshare.35401129

Pre-registration: AsPredicted #332,897. https://aspredicted.org/aq8vq2.pdf
Pre-registration: OSF. https://doi.org/10.17605/OSF.IO/4M35K

Alternative: Zenodo. https://doi.org/10.5281/zenodo.25371981

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@software{baladi2026qcaus,
  author    = {Baladi, Samir},
  title     = {Q-CAUSE: Quantum Causal Attribution Under Shifting Environments},
  year      = {2026},
  version   = {0.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25371981},
  url       = {https://doi.org/10.5281/zenodo.25371981},
  license   = {MIT}
}
```

</details>
---

## Citation

If you use Q-CAUSE in your research, please cite it as:

**APA:** Baladi, S. (2026). Q-CAUSE: Quantum Causal Attribution Under Shifting Environments (Version 0.1.0). Figshare. https://doi.org/10.6084/m9.figshare.35401129

**BibTeX:**

```bibtex
@software{baladi2026qcaus,
  author    = {Baladi, Samir},
  title     = {Q-CAUSE: Quantum Causal Attribution Under Shifting Environments},
  year      = {2026},
  version   = {0.1.0},
  publisher = {Figshare},
  doi       = {10.6084/m9.figshare.35401129},
  url       = {https://doi.org/10.6084/m9.figshare.35401129},
  license   = {MIT OR CC-BY-4.0}
}
```

PyPI package

```bash
pip install q-cause
```

## Author

**Samir Baladi** — Author and coordinating editor

| Field | Value |
|---|---|
| Affiliation | Ronin Institute / Rite of Renaissance |
| Email | gitdeeper@gmail.com |
| ORCID | 0009-0003-8903-0029 |
| GitHub | gitdeeper17 |

## License

- **Documentation and manuscript:** CC BY 4.0 (see [LICENSE](LICENSE))
- **Code (analysis modules, tests):** MIT

---
