# Deployment Policy

**Q-CAUSE — Quantum Causal Attribution Under Shifting Environments**

DOI (Figshare, published): [10.6084/m9.figshare.35401129](https://doi.org/10.6084/m9.figshare.35401129)
AsPredicted pre-registration: [#332,897](https://aspredicted.org/aq8vq2.pdf)
OSF pre-registration: [10.17605/OSF.IO/4M35K](https://doi.org/10.17605/OSF.IO/4M35K)
DOI (Zenodo, reserved): [10.5281/zenodo.25371981](https://doi.org/10.5281/zenodo.25371981)

---

## Overview

This repository contains an empirical pilot study (EXP-01), not a software application. "Deployment" refers to publishing the study and its associated records.

---

## Publication Steps

1. **Final review** — verify the 90 snapshot datasets, the 90 verdicts, the frozen methodology, and the metadata are consistent.
2. **Zenodo upload** — upload the manuscript, the 90 dataset records, the acceptance tests, and the metadata.
3. **DOI registration** — the reserved Zenodo DOI `10.5281/zenodo.25371981` is registered at publication.
4. **PyPI release** — `q-cause==0.1.0` (analysis package).
5. **Preprint** — optionally submit to arXiv (quant-ph or cs.LG).
6. **Journal submission** — submit to a peer-reviewed venue (Physical Review E, MLST).

---

## What "deployment" does NOT mean here

- No web application is deployed.
- No CI pipeline builds binaries.
- No Docker container is built.
- The 90 datasets are not deployed code; they are study data.

---

## Versioning

- Study versions: `v0.1.0`, `v0.2.0`, …
- Zenodo DOI `10.5281/zenodo.25371981` refers to v0.1.0. Future versions receive new DOIs (concept DOI remains stable).

---

© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance
