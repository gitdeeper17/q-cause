# Q-CAUSE — Repository Inventory

**Quantum Causal Attribution Under Shifting Environments**

Version: 0.3.0 (EXP-01 + EXP-02 + EXP-03 complete)
Date: 2026-12-21
DOI (Zenodo, v0.3.0): [10.5281/zenodo.25481253](https://doi.org/10.5281/zenodo.25481253)
Concept DOI: [10.5281/zenodo.25371980](https://doi.org/10.5281/zenodo.25371980)

---

## Root documentation

| File | Purpose |
|------|---------|
| `README.md` | Project overview, results, design |
| `PROJECT.md` | Full project charter (15 sections) |
| `EXECUTION_SUMMARY.md` | EXP-01 execution summary |
| `CHANGELOG.md` | Version history |
| `ENVIRONMENT.md` | Pinned library and model versions |
| `AUTHORS.md` | Author and affiliation |
| `CITATION.cff` | Citation metadata (CFF 1.2.0) |
| `CONTRIBUTING.md` | Contribution guidelines |
| `SECURITY.md` | Security policy |
| `INSTALL.md` | Installation / reproducibility |
| `DEPLOY.md` | Deployment / publication policy |
| `INVENTORY.md` | This file |
| `LICENSE` | Split license (CC BY 4.0 + MIT) |
| `.gitignore` | Git ignore rules |
| `pyproject.toml` | Package metadata (`q-cause`) |
| `MANIFEST.in` | Sdist manifest |
| `.gitlab-ci.yml` | CI verification |
| `.pre-commit-config.yaml` | Pre-commit hooks |
| `.readthedocs.yaml` | ReadTheDocs placeholder |
| `upload_qcause.py` | PyPI upload helper |
| `exp03_exploration.md` | EXP-03 exploration notes |
| `run_log.json` | EXP-01 execution/gate log |

---

## EXP-01 — experimental pipeline

| Path | Purpose |
|------|---------|
| `exp01/config/exp01_locked.yaml` | Locked configuration (YAML) |
| `exp01/data/` | Generated: ED references, Pauli-Z snapshots |
| `exp01/artifacts/` | Generated: gate reports, φ weights, probe outputs |
| `exp01/src/` | 12 modules + shared checks |
| `exp01/tests/` | 16 test files |
| `exp01/research/` | Checklist, test matrix, amendments |

Total: **90 snapshot datasets** (2 arms × 45 configurations).

---

## EXP-02 — experimental pipeline (complete)

**Protocol:** 6-stage pipeline (RUN-01..RUN-06). See `exp02/research/runs_log.md`.

| Path | Purpose |
|------|---------|
| `exp02/config/exp02_locked.yaml` | Locked configuration (frozen, SHA-256 `112fe0ca...`) |
| `exp02/data/snapshots/` | Generated: 64 raw snapshots (16 configs × 4 bases) |
| `exp02/artifacts/vae_phi/` | Generated: 8 frozen VAEs (2 families × 4 bases) |
| `exp02/artifacts/phi/` | Generated: 64 φ NPZ + `phi_manifest.json` |
| `exp02/artifacts/tau/` | Generated: MSE grid, α, probes, bootstrap, H3 |
| `exp02/src/` | 14 modules (`run_01..run_06` + helpers) |
| `exp02/tests/` | 14 test files |
| `exp02/research/` | checklist, splits_table, runs_log, reports |

**Grid:**
- TFIM: 5 configs (h ∈ {0.5, 0.9, 1.0, 1.1, 1.5})
- XXZ: 11 configs (Δ ∈ {0.0, 0.25, ..., 2.5})
- N = 12, Bases: Z, X, Y, rot (θ=π/4)

**Stage status:**

| RUN | Unit | Output | pytest | Status |
|---|---|---|---|---|
| RUN-01 | `run_01_generate_all_bases.py` | 64 snapshots + manifest | — | DONE |
| RUN-02 | `run_02_train_vaes.py` | 8 VAEs + manifest | — | DONE |
| RUN-03 | `run_03_extract_phi.py` | 64 φ + manifest | 13/13 | DONE |
| RUN-04 | `run_04_ridge_mse.py` | 80 MSE + 12 α + 12 probes + τ | 20/20 | DONE |
| RUN-05 | `run_05_bootstrap.py` | 60 dists + CIs | 17/17 | DONE |
| RUN-06 | `run_06_h3.py` | 6 H3 Δ + primary JSON | 15/15 | DONE |

**Total exp01+exp02 tests:** 219 passed (EXP-01 + EXP-02, as of v0.2.1).

**Artifacts verified:**
- `exp02/research/checksums_run_03.sha256` — 67/67 OK
- `exp02/research/checksums_run_05.sha256` — 76/76 OK
- `exp02/research/checksums_run_06.sha256` — 11/11 OK
- `exp02/research/run_03_metadata.json` — machine-readable
- Reports: `run_01_report.md` .. `run_06_report.md`

**Locked design:** `exp02_locked.yaml` unchanged (SHA-256 `112fe0ca...`).

---

## EXP-03 — experimental pipeline (closed)

**Title:** Physical Structure and Measurement Dependence of Frozen Quantum Latent Representations
**Short description:** Effective Dimension & MSE Co-variation
**Status:** CLOSED (2026-12-20) — v1.0, protocol locked
**Released as:** v0.3.0 (PyPI: `q-cause==0.3.0`)

| Path | Purpose |
|------|---------|
| `exp03/config/exp03_locked.yaml` | Locked protocol v1.0 (SHA-256 `b6194b45...e159`) |
| `exp03/artifacts/distributions.json` | 256 entries (RUN-01) — mean + covariance + n |
| `exp03/artifacts/effective_dim.json` | 256 entries (RUN-01) — PR + eigenvalues |
| `exp03/artifacts/b1_comparison.json` | 256 entries (RUN-02) — byte-identical to distributions.json |
| `exp03/artifacts/b2_pr_comparison.json` | 256 entries (RUN-02) — PR across b_te |
| `exp03/artifacts/c1_pr_mse_pairs.json` | 80 entries (RUN-03) — PR vs MSE pairs |
| `exp03/artifacts/c1_pr_mse_pairs.csv` | 80 entries (RUN-03) — CSV, LF |
| `exp03/artifacts/run_01..03_manifest.json` | SHA-256 manifests |
| `exp03/src/` | 3 modules (`run_01..run_03`) |
| `exp03/tests/` | 3 test files (57 tests) |
| `exp03/research/` | reports, scope, runs_log, checklist, test_matrix, exploration, inventory |

**Locked analyses (5/5 executed):**

| ID | Description | Output |
|---|---|---|
| A1 | Distribution of φ across `b_te` | 256 distributions |
| A2 | Effective dimension (PR) across `b_te` | 256 PR values + eigenvalues |
| B1 | Distribution across `b_te` (recomputation) | 256 B1 + cross-validation |
| B2 | Effective dimension across `b_te` (recomputation) | 256 B2 + cross-validation |
| C1 | PR vs MSE co-variation | 80 pairs |

**Stage status:**

| RUN | Unit | Output | pytest | Status |
|---|---|---|---|---|
| RUN-01 | `run_01_characterize.py` | 256 distributions + 256 PR values | 28/28 | DONE |
| RUN-02 | `run_02_compare_bases.py` | 256 B1 + 256 B2 + manifest | 39/39 | DONE |
| RUN-03 | `run_03_pr_mse.py` | 80 pairs + manifest + CSV | 57/57 | DONE |

**Total exp03 tests:** 57 passed.
**EXP-03 gates:** 18/18 PASSED.

**Coverage:**
- 3 unique held-out configs (`tfim_1.50`, `xxz_2.25`, `xxz_2.50`)
- 5 condition/config pairs (`S_to_S`, `S_to_T`, `T_to_T`)
- 48 unique `(config, b_tr, b_te)` tuples
- 80 C1 pairs

**Non-commitments (EXP-03 v1.0):**
- No new VAE training, no snapshot generation
- No modification of the frozen EXP-01 or EXP-02 artifacts
- No statistical hypothesis tests, p-values, significance claims, thresholds
- No causal or predictive claims
- Exploratory analyses (A3, C2, C3) deferred
- Excluded analyses (N1–N9) not executed

**Documented process anomaly:** commit `4be00cf` (RUN-02) claimed `runs_log.md` update; file was unchanged. Fixed retroactively in commit `02c23c9` (RUN-03). No history rewrite.

---

## Figures

| Path | Purpose |
|------|---------|
| `docs/figures/Figure_01_ProgramMap.png` | Q-CAUSE program map |
| `docs/figures/Figure_02_TransferMatrix.png` | Transfer matrix |
| `docs/figures/Figure_03_Pipeline.png` | End-to-end pipeline |
| `docs/figures/Figure_04_ParameterGrid.png` | Parameter grid for TFIM and XXZ |
| `docs/figures/Figure_05_VAEArchitecture.png` | VAE architecture |
| `docs/figures/Figure_06_Magnitude.png` | Magnitude analysis: `M_AF²` ranges |
| `docs/figures/Figure_07_Energies.png` | Reference ground-state energies `E₀/N` |
| `docs/figures/Figure_08_DecisionRule.png` | Pre-registered decision rule |
| `docs/figures/Figure_09_VAETraining.png` | VAE training curves |
| `docs/figures/Figure_10_R2.png` | R² comparison across models and arms |
| `docs/figures/Figure_11_Bootstrap.png` | Paired bootstrap distributions (B = 5000) |
| `docs/figures/Figure_12_DeltaR2.png` | ΔR² distributions |
| `docs/figures/Figure_13_Arms.png` | primary_raw vs sign_invariant arms |
| `docs/figures/Figure_14_ThresholdGap.png` | Threshold gap analysis |
| `docs/figures/Figure_15_Gates.png` | EXP-01 gate status A to E (47/48 PASS) |
| `docs/figures/Figure_16_Hypotheses.png` | Evaluation of hypotheses H1 to H3 |
| `docs/figures/Figure_17_LOOFloor.png` | Leave-one-out floor analysis |
| `docs/figures/Figure_18_Outlook.png` | Outlook (EXP-02 and EXP-03) |

Total: **18 figures** (PNG, in `docs/figures/`).

---

## Paper

| Path | Purpose |
|------|---------|
| `paper/Q-CAUSE_EXP-01.pdf` | Draft manuscript (31 pages, 1.88 MB) |
| `paper/Q-CAUSE_EXP-01.html` | HTML rendering |
| `paper/00_abstract.md` ... `paper/06_back_matter.md` | Markdown chapters |
| `paper/md/` | Markdown source (`appendix_a.md`, `refs.md`, `s1.md` ... `s6.md`) |
| `paper/before.tex`, `paper/header.tex` | LaTeX source |
| `paper/build_pdf.py`, `paper/build.sh` | PDF build |
| `paper/figs.py`, `paper/style.css`, `paper/bg.png`, `paper/bg.py`, `paper/autowidth.py`, `paper/derived.json` | Build helpers |

---

## Other directories

| Path | Purpose |
|------|---------|
| `docs/` | Public documentation (site, guides) — includes `docs/figures/` |
| `dist/` | Distribution artifacts (built packages) |
| `.scratch/` | Scratch work (non-published) |

---

## Publication record

| Platform | Identifier | Status |
|----------|-----------|--------|
| **Figshare** | [10.6084/m9.figshare.35401129](https://doi.org/10.6084/m9.figshare.35401129) | Published ✅ |
| **AsPredicted** | [#332,897](https://aspredicted.org/aq8vq2.pdf) | Approved ✅ |
| **OSF** | [10.17605/OSF.IO/4M35K](https://doi.org/10.17605/OSF.IO/4M35K) | Registered ✅ |
| **Zenodo (v0.3.0)** | [10.5281/zenodo.25481253](https://doi.org/10.5281/zenodo.25481253) | Published ✅ |
| **Zenodo (v0.2.1)** | [10.5281/zenodo.25445391](https://doi.org/10.5281/zenodo.25445391) | Published ✅ |
| **Zenodo (v0.2.0)** | [10.5281/zenodo.25418492](https://doi.org/10.5281/zenodo.25418492) | Published ✅ |
| **Zenodo (v0.1.0)** | [10.5281/zenodo.25371981](https://doi.org/10.5281/zenodo.25371981) | Published ✅ |
| **Zenodo concept** | [10.5281/zenodo.25371980](https://doi.org/10.5281/zenodo.25371980) | All versions |
| **PyPI** | [q-cause](https://pypi.org/project/q-cause/) | Published (v0.3.0) ✅ |
| **GitHub** | [gitdeeper17/q-cause](https://github.com/gitdeeper17/q-cause) | Published ✅ |
| **GitLab** | [gitdeeper17/q-cause](https://gitlab.com/gitdeeper17/q-cause) | Published ✅ |
| **Gitea** | [gitdeeper17/q-cause](https://gitea.com/gitdeeper17/q-cause) | Published ✅ |
| **Codeberg** | [gitdeeper17/q-cause](https://codeberg.org/gitdeeper17/q-cause) | Published ✅ |
| **Bitbucket** | [gitdeeper-17/q-cause](https://bitbucket.org/gitdeeper-17/q-cause) | Published ✅ |
| **Website (primary)** | [gitdeeper17.github.io/q-cause/](https://gitdeeper17.github.io/q-cause/) | Published ✅ |
| **Website (backup)** | [q-cause.netlify.app/](https://q-cause.netlify.app/) | Published ✅ |

---

## Related projects

| Project | Version | DOI | Status |
|---------|---------|-----|--------|
| LLMPolyPQC | v1.0 | 10.6084/m9.figshare.35342395 | Complete |
| LLMCryptoDrift | v0.2 | 10.5281/zenodo.25233092 | Closed |

---

## License

- **Documentation and manuscript:** CC BY 4.0
- **Code (evaluators, pilot scripts, tests):** MIT

---

## Author

**Samir Baladi** — Ronin Institute / Rite of Renaissance
- ORCID: 0009-0003-8903-0029
- Email: gitdeeper@gmail.com
- GitHub: gitdeeper17

---

© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance
