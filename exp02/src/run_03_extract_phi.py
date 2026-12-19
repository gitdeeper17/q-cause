"""EXP-02 run_03 — extract φ(s) for all (b_tr, family, config_id).

Frozen decisions:
- RUN-03 responsibility: extract φ ONLY (no Ridge, no MSE).
- Storage: exp02/artifacts/phi/{b_tr}/{family}/{config_id}.npz
  Contains 4 keys per file: phi_Z, phi_X, phi_Y, phi_rot (each (2000, 8)).
- No condition in the path — φ is reusable across conditions.
- y (maf2_ref) is loaded from raw_ref, not recomputed.

64 files total:
- TFIM: 4 bases × 5 configs = 20 files
- XXZ:  4 bases × 11 configs = 44 files
- Total: 64 files, each with 4 φ matrices (256 total).

Methodological constraint:
- No held-out configurations enter VAE training or Ridge development.
- VAE is NOT retrained.
- Encoder is used in eval() mode.
- Reuse across conditions is exact (same VAE, same config, same test basis).

NOTE: Ridge training and MSE are deferred to RUN-04.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from exp02.src.vae_model import VAEConfig, VAE

__all__ = [
    "BASES",
    "N_SITES",
    "SHOTS_PER_CONFIG_BASIS",
    "extract_phi_all_bases",
    "load_vae_for_cell",
    "load_maf2_ref",
    "config_id",
    "main",
]

# Frozen from exp02_locked.yaml
BASES = ("Z", "X", "Y", "rot")
N_SITES = 12
SHOTS_PER_CONFIG_BASIS = 2000

# All configurations per family (for φ extraction, regardless of condition)
ALL_TFIM_CONFIGS = (0.5, 0.9, 1.0, 1.1, 1.5)
ALL_XXZ_CONFIGS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5)


def config_id(family: str, param_value: float) -> str:
    return f"{family}_{param_value:.2f}"


def load_vae_for_cell(b_tr: str, family: str, vae_dir: Path) -> VAE:
    """Load a trained VAE from exp02/artifacts/vae_phi/{b_tr}_{family}.pt.

    Does NOT retrain. Uses encoder in eval() mode.
    """
    pt_path = Path(vae_dir) / f"{b_tr}_{family}.pt"
    if not pt_path.exists():
        raise FileNotFoundError(f"VAE file not found: {pt_path}")

    loaded = torch.load(pt_path, weights_only=False)
    config = VAEConfig(
        n_sites=loaded["n_sites"],
        latent_dim=loaded["latent_dim"],
        hidden_sizes=tuple(loaded["hidden_sizes"]),
    )
    model = VAE(config)
    model.encoder.load_state_dict(loaded["encoder_state_dict"])
    model.decoder.load_state_dict(loaded["decoder_state_dict"])
    model.eval()
    return model


def load_maf2_ref(raw_ref_dir: Path) -> dict:
    """Load maf2_ref for each config from exp01/data/raw_ref/.

    Returns dict: config_id -> {"maf2_ref": float, "family": str, "param_value": float}
    """
    refs = {}
    for path in sorted(Path(raw_ref_dir).glob("*.npz")):
        d = np.load(path, allow_pickle=True)
        family = str(d["model"])
        pval = float(d["param_value"])
        cid = config_id(family, pval)
        refs[cid] = {
            "maf2_ref": float(d["maf2_ref"]),
            "family": family,
            "param_value": pval,
            "N": int(d["N"]),
        }
    return refs


def _extract_phi_single(model: VAE, snapshots: np.ndarray) -> np.ndarray:
    """Extract φ(s) = encoder mu from a trained VAE (eval mode)."""
    model.eval()
    x = torch.tensor(snapshots, dtype=torch.float32)
    with torch.no_grad():
        mu, _ = model.encoder(x)
    return mu.cpu().numpy()


def extract_phi_all_bases(
    vae: VAE,
    snapshots_dir: Path,
    b_tr: str,
    family: str,
    cid: str,
) -> dict[str, np.ndarray]:
    """Extract φ(s) for all 4 test bases, using the VAE trained on b_tr.

    Parameters
    ----------
    vae : VAE
        Trained VAE for (b_tr, family).
    snapshots_dir : Path
        exp02/data/snapshots.
    b_tr : str
        Training basis.
    family : str
        "tfim" or "xxz".
    cid : str
        config_id like "tfim_0.50" or "xxz_1.25".

    Returns
    -------
    dict
        {b_te: φ matrix of shape (S, d)} for b_te in {Z, X, Y, rot}.
    """
    result = {}
    for b_te in BASES:
        path = Path(snapshots_dir) / b_te / f"{cid}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Snapshot file not found: {path}")
        d = np.load(path, allow_pickle=True)
        shots = d["snapshots"]
        result[b_te] = _extract_phi_single(vae, shots)
    return result


def save_phi_file(
    phi_dict: dict[str, np.ndarray],
    b_tr: str,
    family: str,
    cid: str,
    seed: int,
    output_path: Path,
) -> None:
    """Save φ matrices + metadata to a .npz file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"phi_{b_te}": phi_dict[b_te] for b_te in BASES
    }
    arrays.update({
        "b_tr": b_tr,
        "family": family,
        "config_id": cid,
        "seed": seed,
        "n_snapshots": int(phi_dict["Z"].shape[0]),
        "latent_dim": int(phi_dict["Z"].shape[1]),
        "source_vae": f"{b_tr}_{family}.pt",
    })
    np.savez_compressed(output_path, **arrays)


def update_phi_manifest(manifest_path: Path, entries: list[dict]) -> None:
    """Write phi_manifest.json."""
    manifest = {
        "experiment": "EXP-02",
        "n_sites": N_SITES,
        "latent_dim": 8,
        "bases": list(BASES),
        "n_entries": len(entries),
        "entries": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def main(
    snapshots_dir: Path,
    vae_dir: Path,
    raw_ref_dir: Path,
    output_dir: Path,
    manifest_path: Path,
) -> int:
    """Extract φ(s) for all (b_tr, family, config_id) combinations.

    Total files: 64 (20 TFIM + 44 XXZ).
    """
    refs = load_maf2_ref(raw_ref_dir)
    entries = []

    # For each family, extract φ for ALL configs in that family
    for family, all_configs in [
        ("tfim", ALL_TFIM_CONFIGS),
        ("xxz", ALL_XXZ_CONFIGS),
    ]:
        for b_tr in BASES:
            print(f"\n=== Extracting φ: b_tr={b_tr}, family={family} ===")
            vae = load_vae_for_cell(b_tr, family, vae_dir)
            print(f"  Loaded VAE from {vae_dir}/{b_tr}_{family}.pt")

            # Seed for φ extraction metadata — reuse the VAE seed
            loaded_meta = torch.load(
                Path(vae_dir) / f"{b_tr}_{family}.pt", weights_only=False
            )
            seed = int(loaded_meta["seed"])

            for pval in sorted(all_configs):
                cid = config_id(family, pval)
                phi_dict = extract_phi_all_bases(vae, snapshots_dir, b_tr, family, cid)

                output_path = Path(output_dir) / b_tr / family / f"{cid}.npz"
                save_phi_file(phi_dict, b_tr, family, cid, seed, output_path)

                entries.append({
                    "b_tr": b_tr,
                    "family": family,
                    "config_id": cid,
                    "seed": seed,
                    "path": str(output_path),
                    "n_snapshots": SHOTS_PER_CONFIG_BASIS,
                    "latent_dim": 8,
                    "source_vae": f"{b_tr}_{family}.pt",
                })
                print(f"    {cid}: saved")

    update_phi_manifest(manifest_path, entries)
    print(f"\nGenerated {len(entries)} φ files")
    print(f"Manifest written to {manifest_path}")
    return 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="EXP-02 run_03 — extract φ")
    parser.add_argument("--snapshots-dir", type=Path,
                        default=Path("exp02/data/snapshots"))
    parser.add_argument("--vae-dir", type=Path,
                        default=Path("exp02/artifacts/vae_phi"))
    parser.add_argument("--raw-ref-dir", type=Path,
                        default=Path("exp01/data/raw_ref"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("exp02/artifacts/phi"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("exp02/artifacts/phi/phi_manifest.json"))
    args = parser.parse_args()
    raise SystemExit(main(
        args.snapshots_dir, args.vae_dir, args.raw_ref_dir,
        args.output_dir, args.manifest,
    ))
