# Q-CAUSE — Repository Inventory

**Quantum Causal Attribution Under Shifting Environments**

Version: 0.1.0 (EXP-01 complete)
Date: 2026-12-18
DOI (Zenodo, reserved): [10.5281/zenodo.25371981](https://doi.org/10.5281/zenodo.25371981)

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
| **Zenodo** | 10.5281/zenodo.25371981 | Reserved |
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
