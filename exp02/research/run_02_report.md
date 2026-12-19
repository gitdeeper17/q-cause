# EXP-02 — RUN-02 Report: VAE Training

**Version:** 1.0
**Date:** 2026-12-19
**Status:** COMPLETE
**Predecessor:** RUN-01
**Successor:** RUN-03

## Scope
Training of 8 frozen VAEs — 2 families × 4 training bases.

## Inputs
- `exp02/data/snapshots/{b_te}/` (RUN-01)
- `exp02/src/vae_model.py` (VAE architecture)

## Outputs
| Artefact | Path | Count |
|---|---|---|
| VAE checkpoints | `exp02/artifacts/vae_phi/{b_tr}_{family}.pt` | 8 |
| Manifest | `exp02/artifacts/vae_phi/training_manifest.json` | 1 |

Per-VAE contract:
- Architecture: 2-layer MLP (64, 32), latent dim 8
- Optimizer: Adam, lr=1e-3, 50 epochs, batch=128
- Seeds: fixed per `(b_tr, family)` (YAML `seeds.vae_train = 2003`)
- Training data: `vae_train` configs ONLY (no dev, no held-out)
- Stored: `seed`, `encoder` state, `decoder` state

## Verification
| Check | Result |
|---|---|
| Total `.pt` | 8 |
| Families | tfim, xxz |
| Bases | Z, X, Y, rot |
| Held-out excluded from training | ✅ (per splits_table_v0.4) |

## Notes
- VAEs are frozen after RUN-02 — no retraining in RUN-03/04/05/06.
- Encoder is used in `eval()` mode in all subsequent runs.
