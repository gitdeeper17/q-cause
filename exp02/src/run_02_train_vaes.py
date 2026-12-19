"""EXP-02 run_02 — train 8 VAEs (4 bases × 2 families).

Frozen decisions (from exp02_locked.yaml):
- Architecture: 2-layer MLP (64, 32)
- Latent dim: d = 8
- Optimizer: Adam, lr=1e-3
- Epochs: 50
- Batch size: 128
- Seed: fixed per (basis, family)
- 8 VAEs: 4 TFIM + 4 XXZ
- Training data: `vae_train` only (per exp02_locked.yaml conditions)

Design decisions (from methodological review):
- Snapshots loaded with metadata (config_id, basis, family), preserved
  after concatenation.
- One .pt file per (basis, family) containing encoder_state_dict and
  decoder_state_dict.
- Seed derived via SHA-256 from (master_seed, family, basis) — NOT hash().
- Training manifest saved alongside .pt files.

Methodological constraint (enforced):
- Only configurations in `vae_train` (from exp02_locked.yaml) are loaded.
- No snapshots from `vae_dev` or `heldout` enter training.
- Manifest records the actual number of snapshots per configuration.
- Order of files / concatenation does not affect seed or training results.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from exp02.src.vae_model import VAEConfig, VAE, train_vae

__all__ = [
    "VAE_TRAIN_TFIM",
    "VAE_TRAIN_XXZ",
    "MASTER_SEED",
    "N_SITES",
    "BASES",
    "derive_seed",
    "load_snapshots_for_configs",
    "train_vae_for_cell",
    "save_vae_weights",
    "update_training_manifest",
    "main",
]

# Frozen from exp02_locked.yaml
VAE_TRAIN_TFIM = (0.5, 0.9, 1.1)
VAE_TRAIN_XXZ = (0.0, 0.25, 0.5, 0.75, 1.25, 1.5, 1.75)

MASTER_SEED = 20261219
N_SITES = 12
BASES = ("Z", "X", "Y", "rot")

VAE_EPOCHS = 50
VAE_BATCH_SIZE = 128
VAE_LR = 1e-3
VAE_LATENT_DIM = 8
VAE_HIDDEN_SIZES = (64, 32)


def derive_seed(master: int, family: str, basis: str) -> int:
    """Derive a deterministic seed from (master, family, basis) using SHA-256.

    NOT using hash() — hash() of strings is not stable across sessions.
    """
    h = hashlib.sha256()
    h.update(str(master).encode("utf-8"))
    h.update(family.encode("utf-8"))
    h.update(basis.encode("utf-8"))
    return int(h.hexdigest()[:16], 16)


def config_id(family: str, param_value: float) -> str:
    return f"{family}_{param_value:.2f}"


def load_snapshots_for_configs(
    snapshots_dir: Path,
    basis: str,
    family: str,
    train_params: tuple,
) -> tuple[np.ndarray, list[dict]]:
    """Load snapshots for the specified configurations.

    Parameters
    ----------
    snapshots_dir : Path
        Base directory containing {basis}/{config_id}.npz.
    basis : str
        One of {"Z", "X", "Y", "rot"}.
    family : str
        "tfim" or "xxz".
    train_params : tuple
        Parameter values to include.

    Returns
    -------
    all_snapshots : np.ndarray
        Concatenated snapshots, shape (n_total, n_sites), int8.
    metadata : list[dict]
        Per-configuration metadata: config_id, n_shots, param_value.
    """
    basis_dir = Path(snapshots_dir) / basis
    if not basis_dir.is_dir():
        raise FileNotFoundError(f"Basis directory not found: {basis_dir}")

    # Sort params deterministically so that concatenation order is stable
    sorted_params = sorted(train_params)

    all_arrays = []
    metadata = []

    for pval in sorted_params:
        cid = config_id(family, pval)
        path = basis_dir / f"{cid}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing snapshot file: {path}")

        d = np.load(path, allow_pickle=True)
        shots = d["snapshots"]
        all_arrays.append(shots)
        metadata.append({
            "config_id": cid,
            "family": family,
            "param_value": float(pval),
            "basis": basis,
            "n_shots": int(shots.shape[0]),
            "N": int(shots.shape[1]),
            "path": str(path),
        })

    if not all_arrays:
        raise ValueError(f"No snapshots loaded for family={family}, basis={basis}")

    all_snapshots = np.concatenate(all_arrays, axis=0)
    return all_snapshots, metadata


def train_vae_for_cell(
    snapshots: np.ndarray,
    family: str,
    basis: str,
    master_seed: int = MASTER_SEED,
) -> tuple[VAE, int]:
    """Train a VAE for one (basis, family) cell.

    Returns (model, seed).
    """
    seed = derive_seed(master_seed, family, basis)
    config = VAEConfig(
        n_sites=N_SITES,
        latent_dim=VAE_LATENT_DIM,
        hidden_sizes=VAE_HIDDEN_SIZES,
        lr=VAE_LR,
        epochs=VAE_EPOCHS,
        batch_size=VAE_BATCH_SIZE,
        seed=seed,
    )
    model = train_vae(snapshots, config)
    return model, seed


def save_vae_weights(
    model: VAE,
    family: str,
    basis: str,
    seed: int,
    output_dir: Path,
) -> Path:
    """Save encoder + decoder state_dict to a single .pt file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{basis}_{family}.pt"

    torch.save(
        {
            "encoder_state_dict": model.encoder.state_dict(),
            "decoder_state_dict": model.decoder.state_dict(),
            "family": family,
            "basis": basis,
            "seed": seed,
            "n_sites": N_SITES,
            "latent_dim": VAE_LATENT_DIM,
            "hidden_sizes": list(VAE_HIDDEN_SIZES),
            "epochs": VAE_EPOCHS,
            "batch_size": VAE_BATCH_SIZE,
            "lr": VAE_LR,
        },
        path,
    )
    return path


def update_training_manifest(
    manifest_path: Path,
    training_entries: list[dict],
) -> None:
    """Write training_manifest.json."""
    manifest = {
        "experiment": "EXP-02",
        "master_seed": MASTER_SEED,
        "n_sites": N_SITES,
        "latent_dim": VAE_LATENT_DIM,
        "hidden_sizes": list(VAE_HIDDEN_SIZES),
        "epochs": VAE_EPOCHS,
        "batch_size": VAE_BATCH_SIZE,
        "lr": VAE_LR,
        "training_entries": training_entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def main(
    snapshots_dir: Path,
    output_dir: Path,
    manifest_path: Path,
) -> int:
    """Train all 8 VAEs (4 bases × 2 families)."""
    training_entries = []

    for family, train_params in [("tfim", VAE_TRAIN_TFIM), ("xxz", VAE_TRAIN_XXZ)]:
        for basis in BASES:
            print(f"\n=== Training VAE: {basis}_{family} ===")
            all_snapshots, metadata = load_snapshots_for_configs(
                snapshots_dir, basis, family, train_params
            )
            print(f"  Loaded {all_snapshots.shape[0]} snapshots "
                  f"from {len(metadata)} configs")

            model, seed = train_vae_for_cell(all_snapshots, family, basis)
            print(f"  Trained (seed={seed})")

            path = save_vae_weights(model, family, basis, seed, output_dir)
            print(f"  Saved to {path}")

            entry = {
                "family": family,
                "basis": basis,
                "seed": seed,
                "path": str(path),
                "n_configs": len(metadata),
                "n_snapshots": int(all_snapshots.shape[0]),
                "configs": metadata,
            }
            training_entries.append(entry)

    update_training_manifest(manifest_path, training_entries)
    print(f"\nTraining manifest written to {manifest_path}")
    return 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="EXP-02 run_02 — train 8 VAEs")
    parser.add_argument("--snapshots-dir", type=Path,
                        default=Path("exp02/data/snapshots"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("exp02/artifacts/vae_phi"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("exp02/artifacts/vae_phi/training_manifest.json"))
    args = parser.parse_args()
    raise SystemExit(main(args.snapshots_dir, args.output_dir, args.manifest))
