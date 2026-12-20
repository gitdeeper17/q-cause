# Q-CAUSE — Repository Inventory

**Quantum Causal Attribution Under Shifting Environments**

Version: 0.2.1 (EXP-01 + EXP-02 complete)
Date: 2026-12-20
DOI (Zenodo, v0.2.1): [10.5281/zenodo.25445391](https://doi.org/10.5281/zenodo.25445391)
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

---

## EXP-01 — experimental pipeline

| Path | Purpose |
|------|---------|
| `exp01/config/` | Locked configuration (YAML) |
| `exp01/data/` | Generated: ED references, Pauli-Z snapshots |
| `exp01/artifacts/` | Generated: gate reports, phi weights, probe outputs |
| `exp01/src/` | 9 modules + shared checks |
| `exp01/tests/` | 11 test files (198 tests) |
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
| `exp02/src/` | 12 modules (`run_01..run_03` + helpers) |
| `exp02/tests/` | 11 test files (166 tests) |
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
| RUN-03 | `run_03_extract_phi.py` | 64 φ + manifest | 13/13 | **DONE** |
| RUN-04 | `run_04_ridge_mse.py` | 80 MSE + 12 α + 12 probes + τ | 20/20 | **DONE** |
| RUN-05 | `run_05_bootstrap.py` | 60 dists + CIs | 17/17 | **DONE** |
| RUN-06 | `run_06_h3.py` | 6 H3 Δ + primary JSON | 15/15 | **DONE** |

**Total exp02 tests:** 219 passed (EXP-01 198 + EXP-02 21).

**Artifacts verified:**
- `exp02/research/checksums_run_03.sha256` — 67/67 OK
- `exp02/research/checksums_run_05.sha256` — 76/76 OK
- `exp02/research/checksums_run_06.sha256` — 11/11 OK
- `exp02/research/run_03_metadata.json` — machine-readable
- Reports: `run_01_report.md` .. `run_06_report.md`

**Locked design:** `exp02_locked.yaml` unchanged (SHA-256 `112fe0ca...`).
Execution status tracked in `runs_log.md`, not in locked config.

---

## Figures

| Path | Purpose |
|------|---------|
| `figures/fig01_r2_comparison.png` | R² comparison across models and arms |
| `figures/fig02_bootstrap_delta_r2.png` | Bootstrap ΔR² distributions |
| `figures/fig03_maf2_curve.png` | M_AF² vs Δ |
| `figures/fig04_vae_training.png` | VAE reconstruction loss vs epoch |
| `figures/fig05_pipeline_diagram.png` | End-to-end pipeline |
| `figures/fig06_arms_comparison.png` | primary_raw vs sign_invariant |

Total: **6 data figures** (PNG, 300 DPI).

---

## Paper

| Path | Purpose |
|------|---------|
| `paper/main.tex` | Main LaTeX document |
| `paper/references.bib` | Bibliography |
| `paper/build_pdf.py` | PDF build script |

---

## Other directories

| Path | Purpose |
|------|---------|
| `docs/` | Public documentation (site, guides) |
| `dist/` | Distribution artifacts (built packages) |

---

## Publication record

| Platform | Identifier | Status |
|----------|-----------|--------|
| **Figshare** | [10.6084/m9.figshare.35401129](https://doi.org/10.6084/m9.figshare.35401129) | Published ✅ |
| **AsPredicted** | [#332,897](https://aspredicted.org/aq8vq2.pdf) | Approved ✅ |
| **OSF** | [10.17605/OSF.IO/4M35K](https://doi.org/10.17605/OSF.IO/4M35K) | Registered ✅ |
| **Zenodo (v0.2.1)** | [10.5281/zenodo.25445391](https://doi.org/10.5281/zenodo.25445391) | Published ✅ |
| **Zenodo (v0.2.0)** | [10.5281/zenodo.25418492](https://doi.org/10.5281/zenodo.25418492) | Published ✅ |
| **Zenodo (v0.1.0)** | 10.5281/zenodo.25371981 | Published ✅ |
| **Zenodo concept** | 10.5281/zenodo.25371980 | All versions |
| **PyPI** | q-cause | Planned (v0.1.0) |
| **GitHub** | gitdeeper17/q-cause | Planned |
| **GitLab** | gitdeeper17/q-cause | Planned |
| **Gitea** | gitdeeper17/q-cause | Planned |
| **Codeberg** | gitdeeper17/q-cause | Planned |
| **Bitbucket** | gitdeeper-17/q-cause | Planned |
| **Website (primary)** | gitdeeper17.github.io/q-cause/ | Planned |
| **Website (backup)** | q-cause.netlify.app/ | Planned |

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
