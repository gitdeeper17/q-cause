# ENVIRONMENT — Q-CAUSE v0.1 (EXP-01)

## Platform

- Termux (Android)
- Python 3.13.13

## Reference eigensolver

- **Lanczos** (matrix-free, ED at N=12)
- No external quantum libraries (no QuSpin, no qutip)
- Ground states per (model, parameter) — 16 total

## Languages — runtime for evaluation

| Language | Runtime | Version | Purpose |
|----------|---------|---------|---------|
| Python | Python | 3.13.13 | ED, VAE, linear probe, bootstrap |
| Python | NumPy | pinned | Linear algebra, bootstrap |
| Python | PyTorch | pinned | VAE training |
| Python | SciPy | pinned | Lanczos eigensolver |

## Reference libraries (allowed)

| Language | Libraries |
|----------|-----------|
| Python | numpy, scipy, torch, pytest |

## Frozen library versions

To be recorded at first artifact generation per language.

## Scientific constraints

See `PROJECT.md` §"Non-goals for EXP-01".

---

© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance
