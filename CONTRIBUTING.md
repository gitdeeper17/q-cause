# Contributing to Q-CAUSE

**Quantum Causal Attribution Under Shifting Environments**

DOI (Zenodo, reserved): [10.5281/zenodo.25371981](https://doi.org/10.5281/zenodo.25371981)

---

## Code of Conduct

By participating, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Project Status

Q-CAUSE v0.1.0 (EXP-01) is **complete** — Strong negative result (both arms). The methodology, decisions, and task specifications are frozen. Future versions (v0.2, v0.3) will extend the framework.

Contributions are welcome in the form of:

- Corrections to factual claims (with sources)
- Suggestions for additional evidence
- Methodological critiques
- Alternative VAE architectures
- Higher-N analyses (N=16 sparse ED, N=20 DMRG)
- Reproducibility checks on the published artifacts

---

## How to Contribute

1. Open an issue describing the proposed change and its justification.
2. Provide sources for any factual claim you propose to add or modify.
3. Respect the frozen v0.1 scope. The methodology, decisions, task specs, and Hamiltonian grids are frozen.
4. Do not alter the 90 snapshot datasets or their verdicts once produced. They are immutable evidence.
5. Do not add unattributed claims.

---

## What We Will Not Accept

- Claims without sources
- Marketing language or promotional framing
- Generalisations beyond the evidence (e.g., "VAE never transfers")
- Claims that conflate Strong Negative with "VAE is useless"
- Re-generation of the 90 datasets to "fix" results
- Silent edits to the frozen semantic contracts

---

## Running the acceptance tests locally

```bash
cd exp01/tests
pytest -q
```

Expected: 198 tests pass, 1 skipped, 0 failed.

---

Reproducibility

See PROJECT.md §"Reproducibility" and INSTALL.md.

---

© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance
