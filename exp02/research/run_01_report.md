# EXP-02 — RUN-01 Report: Data Generation

**Version:** 1.0
**Date:** 2026-12-19
**Status:** COMPLETE
**Successor:** RUN-02

## Scope
Generation of raw snapshots for the 16 configurations × 4 bases.

## Inputs
- `exp02/config/exp02_locked.yaml` (grid, seeds)
- `exp02/src/bases.py`, `exp02/src/rotation.py`
- `exp01/data/raw_ref/` (16 reference files: `{family}_N12_{h|delta}*.npz`)

## Outputs
| Artefact | Path | Count |
|---|---|---|
| Snapshots | `exp02/data/snapshots/{b_te}/{cid}.npz` | 64 |
| Manifest | `exp02/data/generation_manifest.json` | 1 |

Layout per file:
- `snapshots`: raw measurement outcomes
- Metadata: `b_te`, `family`, `config_id`, `N`, `seed_data_gen`

## Verification
| Check | Result |
|---|---|
| Total NPZ | 64 |
| Layout | `{b_te}/{cid}.npz` (16 per basis) |
| Grid | TFIM 5 + XXZ 11 = 16 configs |
| Bases | Z, X, Y, rot (θ=π/4) |
| Held-out snapshots present | ✅ (for evaluation) |

## Notes
- Snapshots generated per `(config, test_basis)` — shared across training_basis cells (Option B, splits_table_v0.4).
- `maf2_ref` is NOT recomputed; it is read from `exp01/data/raw_ref/` by RUN-03.
