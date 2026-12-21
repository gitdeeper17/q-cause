# Changelog

All notable changes to Q-CAUSE are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.3.0] — 2026-12-21

### Added
- **EXP-03**: Physical Structure and Measurement Dependence of Frozen Quantum Latent Representations
- 5 locked analyses: A1, A2, B1, B2, C1
- 3 RUNs: RUN-01 (characterize), RUN-02 (compare bases), RUN-03 (PR vs MSE)
- 57/57 EXP-03 tests (33 test files total across EXP-01/02/03)
- 80 C1 pairs (5 condition/config × 16 b_tr/b_te)
- EXP-03 gates: 18/18 PASSED

### Changed
- README updated: EXP-03 closed, 276/276 tests (219 + 57)
- Repositories table: real URLs for GitLab/Gitea/Codeberg/Bitbucket
- Headings: `##` added to Repositories, Repository structure, What this project does not claim, Limitations, Author, License
- Limitations: H1 → H2, L1-L12 as Markdown tables

### Non-commitments
- No new VAE training
- No snapshot generation
- No modification to EXP-01/EXP-02 frozen artifacts
- No statistical hypothesis tests, no p-values
- No causal or predictive claims
- No thresholds

---

## [0.3.0] — 2026-12-21

### Added
- **EXP-03**: Physical Structure and Measurement Dependence of Frozen Quantum Latent Representations
- 5 locked analyses: A1, A2, B1, B2, C1
- 3 RUNs: RUN-01 (characterize), RUN-02 (compare bases), RUN-03 (PR vs MSE)
- 57/57 EXP-03 tests
- 80 C1 pairs (5 condition/config × 16 b_tr/b_te)
- EXP-03 gates: 18/18 PASSED

### Changed
- README updated: EXP-03 closed, 276/276 tests (219 + 57)
- Repositories table: real URLs
- Headings: `##` added to Repositories, Repository structure, What this project does not claim, Limitations, Author, License
- Limitations: H1 -> H2, L1-L12 as Markdown tables

### Non-commitments
- No new VAE training
- No snapshot generation
- No modification to EXP-01/EXP-02 frozen artifacts
- No statistical hypothesis tests, no p-values
- No causal or predictive claims

---

## [0.2.1] — 2026-12-20 — EXP-02 corrective patch

### Fixed
- **RUN-04**: condition-specific test estimand keys (`tau_test_S_to_S`,
  `tau_test_S_to_T`, `tau_test_T_to_T`) via `condition` parameter in
  `tau_summary()`. Previously all three conditions wrote the same key.
- **RUN-06**: consumes `tau_test_T_to_T` for the T→T point estimates
  (was incorrectly reading `tau_test_S_to_T`).
- **τ_interaction**: corrected sign convention
  (`MSE(b,Z) + MSE(Z,b) − MSE(Z,Z) − MSE(b,b)`; mathematically equivalent
  to previous form, documentation updated in `tau_estimator.py` and
  `run_05_report.md`).

### Changed
- **Estimand classification**: `tau_aligned` and `tau_interaction`
  reclassified as **secondary** (was exploratory).
  `EXPLORATORY_ESTIMANDS` now contains only the three H3 interactions.
- **Tests**: `test_run_04`, `test_run_06`, `test_tau_estimator` updated
  for new keys and classification. **219 passing** (was 216).
- **Docs**: `exp02/research/run_04_report.md` added; `README.md`,
  `runs_log.md`, `checklist_v1_0.md`, `test_matrix_v1_0.md` updated.

### Preserved
- `mse_grid.json` and `alpha_selection.json` — unchanged (hashes preserved).
- `tau_point.json` — values unchanged; condition-specific keys corrected;
  manifest hash refreshed.
- Bootstrap distributions (RUN-05) — unchanged (comment-only edit in
  `run_05_bootstrap.py`, checksum refreshed).
- Frozen protocol `exp02_locked.yaml` — unchanged (SHA-256 `112fe0ca...`).

### Artifacts
- **Zenodo v0.2.1**: [10.5281/zenodo.25445391](https://doi.org/10.5281/zenodo.25445391) — published 2026-12-20.
- **GitHub Release**: `v0.2.1` → `6d67af9`.
- **Commit**: `6d67af9` — `fix(exp02): correct condition-specific tau estimands`.
- **README update**: `47f5a7a` — `docs(readme): update to v0.2.1 with Zenodo DOI`.

### Not changed
- Scientific results and conclusions from v0.2.0 (H3 primary 6/6 positive
  after Bonferroni; H1-B inconclusive; exploratory H3 deferred).
- No new experimental run, MSE computation, Ridge training, or bootstrap
  execution.

---

## [0.2.0] — 2026-12-19 — EXP-02 complete

### Added
- EXP-02 locked protocol (`exp02/config/exp02_locked.yaml`, SHA-256 `112fe0ca...`)
- 64 raw snapshots (16 configs × 4 bases, RUN-01)
- 8 frozen VAEs (2 families × 4 bases, RUN-02)
- 64 φ representations + manifest (RUN-03, 13/13 pytest)
- 80 MSE values + 12 α selections + 12 probes (RUN-04, 20/20 pytest)
- 60 bootstrap distributions + summary (RUN-05, 17/17 pytest)
- 6 H3 primary Δ distributions + primary JSON (RUN-06, 15/15 pytest)
- 6-stage pipeline (RUN-01..RUN-06)
- `exp02/research/runs_log.md` — central run tracker
- Reports: `run_01..run_06_report.md`
- Metadata: `run_03_metadata.json`, `run_05_metadata.json`, `run_06_metadata.json`
- Checksums: `checksums_run_03.sha256` (67 lines), `checksums_run_05.sha256` (76 lines), `checksums_run_06.sha256` (11 lines)
- `exp02/README.md` — operational guide
- `.zenodo.json` — Zenodo metadata for v0.2.0

### Scientific results
- **H3 primary**: `Δ_source = τ_S2T − τ_T2T` — **6/6 Positive after Bonferroni**
  (range: +1.54e-02 to +3.74e-02)
- **H1-B primary (S→T alone)**: Inconclusive after Bonferroni (5/6 before)
- **Exploratory H3**: deferred (disjoint held-out configurations)

### Changed
- Numbering: 5-stage → 6-stage (see `exp02/research/splits_changelog.md` v0.4.1)
- `checklist_v1_0.md` and `test_matrix_v1_0.md` → v1.1
- Version bump: 0.1.0 → 0.2.0
- `exp02_locked.yaml`: **unchanged** (design frozen)

### Fixed
- RUN-03 docstring: 72 → 64 files
- `test_load_maf2_ref`: `0.7328` → `0.7327696166384402`
- `test_load_distributions_60` → `test_load_distributions_15_tau_test`

### Not changed
- EXP-01 artifacts and results (untouched)
- `exp02_locked.yaml` design parameters
- All frozen modules (`mse_probe`, `tau_estimator`, `bootstrap`, `analysis_helpers`)

## [0.2.0-dev] — 2026-12-19 — EXP-02 in progress

### Added
- EXP-02 locked protocol (`exp02/config/exp02_locked.yaml`, SHA-256 `112fe0ca...`)
- 64 raw snapshots (16 configs × 4 bases, RUN-01)
- 8 frozen VAEs (2 families × 4 bases, RUN-02)
- 64 φ representations + manifest (RUN-03, 13/13 pytest)
- 6-stage pipeline (RUN-01..RUN-06)
- `exp02/research/runs_log.md` — central run tracker
- Reports: `run_01_report.md`, `run_02_report.md`, `run_03_report.md`
- Checksums: `exp02/research/checksums_run_03.sha256` (67 lines, 67/67 OK)
- Machine-readable metadata: `exp02/research/run_03_metadata.json`
- `exp02/README.md` — operational guide

### Changed
- Numbering revision: 5-stage → 6-stage (see `exp02/research/splits_changelog.md` v0.4.1)
- `exp02/research/checklist_v1_0.md` updated to v1.1
- `exp02/research/test_matrix_v1_0.md` updated to v1.1
- Version bump: 0.1.0 → 0.2.0-dev

### Fixed
- RUN-03 docstring: 72 → 64 files (TFIM has 5 configs, not 7)
- `test_load_maf2_ref`: `0.7328` → `0.7327696166384402` (exact value from `raw_ref`)

### Not changed
- `exp02_locked.yaml` design parameters (frozen, SHA-256 `112fe0ca...`)
- EXP-01 artifacts (untouched)
- EXP-01 results (strong negative, both arms)

## [0.1.0] — 2026-12-18

**Status**: EXP-01 complete — Strong negative result (both arms). Figshare DOI: [10.6084/m9.figshare.35401129](https://doi.org/10.6084/m9.figshare.35401129). AsPredicted #332,897: [aspredicted.org/aq8vq2.pdf](https://aspredicted.org/aq8vq2.pdf). OSF DOI: [10.17605/OSF.IO/4M35K](https://doi.org/10.17605/OSF.IO/4M35K). Zenodo DOI (reserved): 10.5281/zenodo.25371981.

### Added

- **Research framework (Q-CAUSE)**
  - `PROJECT.md` — full project charter (15 sections)
  - `README.md` — project overview + results
  - `EXECUTION_SUMMARY.md` — EXP-01 execution summary
  - `CITATION.cff` — CFF 1.2.0 with reserved DOI
  - `AUTHORS.md` — authors and contributors
  - `OSF_REGISTRATION.md` — OSF pre-registration record

- **EXP-01 — experimental pipeline**
  - 16 reference ground states: 5 TFIM (h ∈ {0.5, 0.9, 1.0, 1.1, 1.5}) + 11 XXZ (Δ ∈ {0.0, 0.25, ..., 2.5})
  - 90 snapshot datasets (2 arms × 45 configurations)
  - N = 12 sites, periodic boundary conditions, matrix-free Lanczos ED
  - Two arms: `primary_raw` and `sign_invariant_ablation`

- **VAE + linear probe**
  - 2-hidden-layer MLP encoder (64, 32), latent dim d=8
  - Ridge linear probe with leave-one-Δ-out CV (9 folds) + nested CV (3 inner folds)
  - Frozen φ(s) = μ_θ(s) before XXZ evaluation

- **Baselines (family of 3 + oracle)**
  - `random_φ` (control, matched capacity, frozen)
  - `zz_raw` (11 nearest-neighbor ZZ correlations per snapshot)
  - `symmetry_structure` (5 Δ-level features)
  - `target_trained_oracle` (upper reference only)

- **Statistics**
  - Bonferroni-adjusted percentile bootstrap, B=5000, α=0.01
  - Decision rules: Positive / Strong Negative AND / Strong Negative ABS

- **Gates (A–E)**
  - Gate A — Config & Data: 8/8 PASS
  - Gate B — Training: 14/14 PASS
  - Gate C — Analysis: 15/15 PASS
  - Gate D — Unit Tests: 5/5 PASS
  - Gate E — Integration: 5/6 PASS (E02 BLOCKED)
  - Total: **47/48 items PASS**

- **Test suite**
  - 198 pytest tests, 1 skipped, 0 failed
  - 11 test files (Gates A–E)
  - 9 modules under `exp01/src/`

- **Documentation**
  - `exp01/research/checklist_v1_0.md`
  - `exp01/research/test_matrix_v1_0.md`
  - `exp01/research/amendments/` (Amendment 001)
  - `run_log.json` — execution log

- **Figures (6 PNG, 300 DPI)**
  - `figures/fig01_r2_comparison.png` — R² comparison across models and arms
  - `figures/fig02_bootstrap_delta_r2.png` — bootstrap ΔR² distributions
  - `figures/fig03_maf2_curve.png` — M_AF² vs Δ
  - `figures/fig04_vae_training.png` — VAE reconstruction loss vs epoch
  - `figures/fig05_pipeline_diagram.png` — end-to-end pipeline
  - `figures/fig06_arms_comparison.png` — primary_raw vs sign_invariant

- **Paper**
  - `paper/main.tex` — research paper (Q-CAUSE / EXP-01)
  - `paper/references.bib` — bibliography
  - `paper/Q-CAUSE_EXP-01.pdf` — 31 pages, 1.88 MB
  - `paper/build_pdf.py` — PDF build script

### Scientific Result

**Classification**: Strong negative (both arms).

| Metric | primary_raw | sign_invariant |
|---|---|---|
| Positive | false | false |
| Strong Negative ABS | true | true |
| Strong Negative AND | true | false |

**R² summary**:

| Model | primary_raw | sign_invariant |
|---|---|---|
| φ | -0.203 | -0.005 |
| random_φ | -0.154 | -0.031 |
| symmetry_structure | +0.041 | +0.220 |
| zz_raw | +0.099 | +0.099 |

**Interpretation**: VAE on TFIM does not transfer to XXZ at N=12. `zz_raw` and `symmetry_structure` outperform φ.

### Pre-registrations

- **AsPredicted**: #332,897 — https://aspredicted.org/aq8vq2.pdf (approved 2026-12-18)
- **OSF**: 10.17605/OSF.IO/4M35K — https://doi.org/10.17605/OSF.IO/4M35K (registered 2026-12-18)

### Publications

- **Figshare**: 10.6084/m9.figshare.35401129 — https://doi.org/10.6084/m9.figshare.35401129 (published 2026-12-18)
- **Zenodo**: 10.5281/zenodo.25371981 — reserved

### Fixed

- **`run_log.json`** — corrected E01 status from "pending" to "resolved"
- **`EXECUTION_SUMMARY.md`** — resolved inconsistency between legacy section (46/48, 159 tests) and final section (47/48, 198 tests)
- **`PROJECT.md`** — merged 3 duplicate "Execution Status" sections into 1; updated open items to resolved
- **`README.md`** — added `dist/` and `docs/` to repository structure; updated all repository URLs to `gitdeeper17`
- **`CITATION.cff`** — filled `date-released` (was `__TBD__`); unified license with AUTHORS.md (dual CC BY 4.0 + MIT)
- **Figures** — converted from JPEG (mis-named `.png`) to true PNG (fixed header `ff d8 ff e0` → `89 50 4e 47`)
- **`CHANGELOG.md`** — replaced LLMPolyPQC content with Q-CAUSE v0.1.0 content

### Changed

- **Repository URL** — `gitdeeper16/LLMPolyPQC` → `gitdeeper17/q-cause` across all files
- **Internal docs directory** — `exp01/docs/` → `exp01/research/` (to distinguish from root `docs/` for public documentation)
- **PyPI package name** — `llmpolypqc` → `q-cause`

### Deprecated

- None (initial release)

### Security

- **API keys** — none used in EXP-01 (no LLM API calls; all data generated by Lanczos ED)
- **No secrets** in repository

### Removed

- **Nothing removed** — v0.1.0 is initial release

---

## [Unreleased]

### Fixed (audit-recorded, not code-modified)

- **RUN-05 audit record**: documented a partial-validity finding in
  `exp02/src/run_05_bootstrap.py`. The bootstrap distributions for
  `tau_train` and (indirectly) `tau_interaction` were constructed with
  an incorrect MSE component (`phi_ZZ` instead of
  `phi_all[cid][b]["Z"]`). The affected distributions and their
  classifications are excluded from scientific inference.
  `tau_test` and `tau_aligned` bootstrap distributions are retained as
  valid within the frozen protocol. RUN-04 point estimates for
  `tau_train` and `tau_interaction` remain valid as point estimates
  only. No code change, no artifact change, no v0.2.2 release at this
  stage. See `exp02/research/run_05_report.md` §"Audit Record".

### Planned

- **v0.2** — N=16 (sparse ED), N=20 (DMRG convergence gate)
- **v0.3** — EXP-02 (phase discrimination), EXP-03 (zero-shot observable transfer)
- **Multi-architecture comparison** (alternative VAE architectures)
- **Larger corpus** (N=1000+)
- **Better probes** (non-linear, transformer-based)
- **arXiv submission** — quant-ph
- **Journal submission** — Physical Review E, MLST

---

## Release Notes — v0.1.0

**Q-CAUSE v0.1.0** — initial release (EXP-01 complete).

**Main result**: Strong negative (both arms) — VAE on TFIM does not transfer to XXZ at N=12. `zz_raw` (+0.099) and `symmetry_structure` (+0.041 / +0.220) outperform φ (−0.203 / −0.005).

**Components**:
- 16 reference ground states (ED, N=12)
- 90 snapshot datasets (2 arms × 45 configurations)
- 198 pytest tests (Gates A–E)
- 47/48 gate items PASS (E02 BLOCKED)
- 6 figures (PNG, 300 DPI)
- Research paper (Q-CAUSE / EXP-01, 31 pages)
- MIT license
- Figshare DOI: 10.6084/m9.figshare.35401129
- AsPredicted: #332,897
- OSF DOI: 10.17605/OSF.IO/4M35K
- Zenodo DOI: 10.5281/zenodo.25371981 (reserved)

**Reproducibility**:
```bash
cd exp01/tests && pytest -q          # 198 tests
python3 exp01/src/run_04_analyze_results.py  # 47/48 gates
```

Threats to validity:

· N=12 only (N=16, N=20 deferred)
· Single latent dimension (d=8)
· Single seed (fixed)
· Bootstrap conditional on 9-point Δ grid
· Amendment 001 (symmetry_structure NOT_APPLICABLE)
· E02 BLOCKED (minimum_sst unresolved, documented gap)

Links:

· Figshare DOI: https://doi.org/10.6084/m9.figshare.35401129
· AsPredicted: https://aspredicted.org/aq8vq2.pdf
· OSF DOI: https://doi.org/10.17605/OSF.IO/4M35K
· Zenodo DOI: https://doi.org/10.5281/zenodo.25371981
· GitHub: https://github.com/gitdeeper17/q-cause
· PyPI: https://pypi.org/project/q-cause/
· Website: https://gitdeeper17.github.io/q-cause/
· Website (backup): https://q-cause.netlify.app/

---

Format

· Added — new features
· Changed — changes in existing functionality
· Deprecated — soon-to-be removed features
· Removed — removed features
· Fixed — bug fixes
· Security — security-related changes

---

End of Changelog

### Methodological

- **EXP01-MF-001** — Documented that EXP-01 uses `train_and_bootstrap_lp()`
  with α selected on the full Δ grid before LOO. The evaluation is
  therefore not a strict nested LOO-CV. EXP-01 results remain as reported;
  the finding is recorded for transparency. EXP-02 does not inherit this
  issue (Ridge-only LOO, α selected in `ridge_development_pool`).

### Methodological

- **EXP01-MF-001** — Documented that EXP-01 uses `train_and_bootstrap_lp()`
  with α selected on the full Δ grid before LOO. The evaluation is
  therefore not a strict nested LOO-CV. EXP-01 results remain as reported;
  the finding is recorded for transparency. EXP-02 does not inherit this
  issue (Ridge-only LOO, α selected in `ridge_development_pool`).
