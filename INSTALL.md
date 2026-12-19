# Installation Guide

**Q-CAUSE — Quantum Causal Attribution Under Shifting Environments**

DOI (Zenodo, reserved): [10.5281/zenodo.25371981](https://doi.org/10.5281/zenodo.25371981)

---

## Reading the documentation

No installation required.

```bash
git clone https://github.com/gitdeeper17/q-cause.git
cd q-cause
cat README.md
```

Documents in order:

1. README.md — start here
2. PROJECT.md — frozen project charter
3. EXECUTION_SUMMARY.md — EXP-01 execution summary
4. exp01/research/checklist_v1_0.md — pre-execution checklist
5. exp01/research/test_matrix_v1_0.md — test matrix (48 items)
6. exp01/config/ — locked configuration (YAML)

---

Reproducing the design

No API key is required to inspect the design. The design is frozen and fully specified in:

· exp01/config/ — task specifications and Hamiltonian grids
· exp01/src/ — 9 modules (ED, VAE, LP, baselines, bootstrap, analysis)
· exp01/tests/ — acceptance tests (198 tests)

Reproduce verdicts without any API key:

```bash
cd exp01/tests
pytest -q
```

Expected: 198 tests pass, 1 skipped, 0 failed.

---

Re-running the full pipeline (optional)

```bash
# From exp01/
python3 src/run_01_generate_snapshots.py
python3 src/run_02_verify_gates.py
python3 src/run_03_train_phi_and_lp.py
python3 src/run_04_analyze_results.py
```

See ENVIRONMENT.md for pinned versions.

---

What this repository does NOT require

· No Docker container
· No database or server
· No .env file inside the repository
· No GPU

---

© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance
