# EXP-02 — RUN-03 Report: φ Extraction

**Version:** 1.0
**Date:** 2026-12-19
**Status:** COMPLETE
**Predecessors:** RUN-01, RUN-02
**Successor:** RUN-04

## Scope
Extraction of φ representations from frozen VAEs.
**No Ridge, no MSE, no training.**

## Inputs
| Artefact | Path | Count |
|---|---|---|
| Frozen VAEs | `exp02/artifacts/vae_phi/{b_tr}_{family}.pt` | 8 |
| Raw snapshots | `exp02/data/snapshots/{b_te}/{cid}.npz` | 64 |
| Locked config | `exp02/config/exp02_locked.yaml` | — |
| Split table | `exp02/research/splits_table_v0.4.md` | — |

## Outputs
| Artefact | Path | Count |
|---|---|---|
| φ NPZ | `exp02/artifacts/phi/{b_tr}/{family}/{cid}.npz` | **64** (20 TFIM + 44 XXZ) |
| Manifest | `exp02/artifacts/phi/phi_manifest.json` | 64 entries |

## Per-file Contract
Each NPZ contains:
- `phi_Z, phi_X, phi_Y, phi_rot`: `(2000, 8) float32`
- `b_tr, family, config_id, seed, n_snapshots, latent_dim, source_vae`

`source_vae = "{b_tr}_{family}.pt"`. No `condition` in path (φ reusable across conditions).

## Execution
```

python3 -m exp02.src.run_03_extract_phi
→ Generated 64 φ files
→ Manifest written to exp02/artifacts/phi/phi_manifest.json

```

## Verification (actual)
| Check | Result |
|---|---|
| Total NPZ | 64 |
| TFIM / XXZ | 20 / 44 |
| Per basis (Z/X/Y/rot) | 16 / 16 / 16 / 16 |
| manifest `n_entries` | 64 |
| Coverage `missing / extra` | 0 / 0 |
| Full-file audit (64) | 64 OK, 0 bad |
| Reuse across conditions | 4 paths per `(cid, b_tr)` |
| Held-out extraction allowed | ✅ (tfim_1.50, xxz_2.25, xxz_2.50) |
| Held-out excluded from `vae_train` | ✅ |
| pytest | **13 passed, 0 failed** (collected 13, 3.47s) |

## Corrections Applied
| # | Before | After | Reason |
|---|---|---|---|
| 1 | docstring `72 files (28 TFIM)` | `64 files (20 TFIM)` | TFIM has 5 configs, not 7 |
| 2 | `test_tfim_total_files` self-talk comment | clean | remove internal dialogue |
| 3 | `pytest.approx(0.7328)` | `pytest.approx(0.7327696166384402)` | exact value from `raw_ref/xxz_N12_delta2.50.npz` |

## Locked Decisions Honoured
- No `condition` in path — φ reusable across conditions ✅
- Held-out configs allowed for extraction, forbidden from `vae_train` ✅
- No VAE retraining ✅
- 64 files exactly ✅

## Numbering Note
`checklist_v1_0.md` (original v1.0) placed `run_03_evaluate_i4.py` at position 3.
The actual implementation inserted φ extraction as RUN-03, shifting Ridge+MSE+τ to RUN-04,
Bootstrap to RUN-05, H3 to RUN-06. See `runs_log.md` and `checklist_v1_0.md` (v1.1).

## Artifacts Integrity
- Checksums: `exp02/research/checksums_run_03.sha256` (67 lines: 64 NPZ + manifest + 2 Python files)
- Manifest SHA-256: `9021a7b7bcc90344a8b62915454a7f034a042c5cda90dda4594dc503d9e77974`
- `run_03_extract_phi.py` SHA-256: `dcaefb5d91e0d64eb8189d0de5dc57ac3ddbec70c31e674582a3116eaa85db89`
- `test_run_03.py` SHA-256: `107133afdd7fc9cf1fda6bf9c92b08f9273141b8ae9c12a7b0068a9d086acfab`
