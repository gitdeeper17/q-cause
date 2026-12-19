"""EXP-02 run_01 — generate snapshots for all (config, basis).

For each of the 16 configurations (5 TFIM + 11 XXZ):
1. Recompute psi0 via independent ED solver (ed_solver.py).
2. Verify E0 matches the EXP-01 reference (sanity check, tolerance).
3. For each basis in {Z, X, Y, rot}:
   a. Apply rotation (Convention A) to psi0.
   b. Sample 2000 snapshots (Born distribution).
   c. Save to exp02/data/snapshots/{basis}/{config_id}.npz.
4. Update generation_manifest.json with entries + reuse_map.

This module uses the independent ed_solver (no import from exp01/src/).
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from exp02.src.ed_solver import (
    LANCZOS_N_ITER,
    LANCZOS_TOL,
    LANCZOS_SEED,
    lanczos_lowest,
    make_tfim_matvec,
    make_xxz_matvec,
)
from exp02.src.rotation import (
    rotation_angle_default,
    apply_local_rotation,
)

__all__ = [
    "SHOTS_PER_CONFIG_BASIS",
    "BASES",
    "N_SITES",
    "derive_seed",
    "config_id",
    "load_raw_ref",
    "sample_from_psi",
    "apply_basis_to_state",
    "generate_snapshots_for_basis",
    "save_snapshots",
    "build_reuse_map",
    "update_manifest",
    "main",
]

# Frozen from exp02_locked.yaml
SHOTS_PER_CONFIG_BASIS = 2000
BASES = ("Z", "X", "Y", "rot")
N_SITES = 12
SEED_MASTER = 20261219
SEED_DATA_GEN = 1002

# Energy sanity check tolerance (relative)
ENERGY_RTOL = 1e-6


def derive_seed(master: int, *parts) -> int:
    """Derive a deterministic seed from master + parts using sha256.

    NOT using Python's hash() — hash() of strings is not stable across
    sessions / versions (PYTHONHASHSEED).
    """
    h = hashlib.sha256()
    h.update(str(master).encode("utf-8"))
    for p in parts:
        h.update(str(p).encode("utf-8"))
    return int(h.hexdigest()[:16], 16)


def config_id(family: str, param_value: float) -> str:
    """Return a canonical config_id like 'tfim_0.50' or 'xxz_1.25'."""
    return f"{family}_{param_value:.2f}"


def load_raw_ref(raw_ref_dir: Path) -> dict:
    """Load all 16 reference files from exp01/data/raw_ref/.

    Returns
    -------
    dict
        {config_id: {model, N, param_name, param_value, energy, ...}}
    """
    refs = {}
    for path in sorted(Path(raw_ref_dir).glob("*.npz")):
        d = np.load(path, allow_pickle=True)
        family = str(d["model"])
        pval = float(d["param_value"])
        cid = config_id(family, pval)
        refs[cid] = {
            "model": family,
            "N": int(d["N"]),
            "param_name": str(d["param_name"]),
            "param_value": pval,
            "energy": float(d["energy"]),
            "maf2_ref": float(d["maf2_ref"]),
            "zz_nn_ref": float(d["zz_nn_ref"]),
            "magnetization": float(d["magnetization"]),
            "admitted_for_sampling": bool(d["admitted_for_sampling"]),
            "raw_path": str(path),
        }
    return refs


def sample_from_psi(
    psi: np.ndarray,
    n_shots: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample n_shots from Born distribution |ψ|².

    Returns int8 array of shape (n_shots, N), entries ±1.
    Bit 0 = site 0 (most significant).
    """
    probs = np.abs(psi) ** 2
    total = probs.sum()
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"psi not normalized: sum(|psi|^2) = {total}")

    n_states = psi.shape[0]
    n_sites = int(np.log2(n_states))
    if 2 ** n_sites != n_states:
        raise ValueError(f"psi length {n_states} is not a power of 2")

    indices = rng.choice(n_states, size=n_shots, p=probs)

    shots = np.empty((n_shots, n_sites), dtype=np.int8)
    for i in range(n_sites):
        bit = (indices >> (n_sites - 1 - i)) & 1
        shots[:, i] = np.where(bit == 0, 1, -1)

    return shots


def apply_basis_to_state(psi: np.ndarray, basis: str, n_sites: int) -> np.ndarray:
    """Apply the basis rotation to psi (Convention A for Y, X, rot; X-axis for Y)."""
    if basis == "Z":
        return psi.copy()

    if basis in ("X", "rot"):
        angle = np.pi / 2 if basis == "X" else rotation_angle_default
        rotated = psi.copy()
        for site in range(n_sites):
            rotated = apply_local_rotation(rotated, angle, n_sites, site)
        return rotated

    if basis == "Y":
        # Y basis: rotate around X by π/2
        angle = np.pi / 2
        c = np.cos(angle / 2)
        s = np.sin(angle / 2)
        U_single = np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
        rotated = psi.copy()
        for site in range(n_sites):
            reshaped = rotated.reshape((2,) * n_sites)
            moved = np.moveaxis(reshaped, site, 0)
            moved = np.tensordot(U_single, moved, axes=([1], [0]))
            moved = np.moveaxis(moved, 0, site)
            rotated = moved.reshape(psi.shape)
        return rotated

    raise ValueError(f"Unknown basis: {basis}")


def generate_snapshots_for_basis(
    psi: np.ndarray,
    basis: str,
    n_shots: int,
    n_sites: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    """Generate snapshots for a (config, basis).

    Returns (snapshots, used_seed).
    """
    rng = np.random.default_rng(seed)
    rotated = apply_basis_to_state(psi, basis, n_sites)
    shots = sample_from_psi(rotated, n_shots, rng)
    return shots, seed


def save_snapshots(
    snapshots: np.ndarray,
    config_id: str,
    family: str,
    param_name: str,
    param_value: float,
    basis: str,
    seed: int,
    energy_ref: float,
    output_path: Path,
) -> None:
    """Save snapshots + metadata to a .npz file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        snapshots=snapshots,
        config_id=config_id,
        family=family,
        param_name=param_name,
        param_value=param_value,
        basis=basis,
        seed=seed,
        n_shots=snapshots.shape[0],
        N=snapshots.shape[1],
        energy_ref=energy_ref,
    )


def build_reuse_map(config_ids: list[str], bases: tuple = BASES) -> dict:
    """Build reuse_map for Option B.

    For each (config, test_basis), list the training_basis cells that
    reuse that dataset.

    In EXP-02, all 4 training_bases reuse each (config, test_basis) dataset.
    """
    reuse_map = {}
    for cid in config_ids:
        reuse_map[cid] = {b: list(bases) for b in bases}
    return reuse_map


def update_manifest(
    manifest_path: Path,
    raw_refs: dict,
    snapshots_manifest: dict,
    reuse_map: dict,
) -> None:
    """Write generation_manifest.json with entries + reuse_map."""
    manifest = {
        "experiment": "EXP-02",
        "n_sites": N_SITES,
        "shots_per_config_basis": SHOTS_PER_CONFIG_BASIS,
        "bases": list(BASES),
        "configs": list(raw_refs.keys()),
        "entries": snapshots_manifest,
        "reuse_map": reuse_map,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def main(raw_ref_dir: Path, output_dir: Path, manifest_path: Path) -> int:
    raw_refs = load_raw_ref(raw_ref_dir)
    print(f"Loaded {len(raw_refs)} configs from {raw_ref_dir}")

    # Sort config ids for deterministic ordering
    config_ids = sorted(raw_refs.keys())
    snapshots_manifest = []

    for cid in config_ids:
        ref = raw_refs[cid]
        family = ref["model"]
        pval = ref["param_value"]
        pname = ref["param_name"]

        # Recompute psi0 via independent ED solver
        if family == "tfim":
            matvec = make_tfim_matvec(N_SITES, pval)
        elif family == "xxz":
            matvec = make_xxz_matvec(N_SITES, pval)
        else:
            raise ValueError(f"Unknown family: {family}")

        dim = 2 ** N_SITES
        # Use deterministic seed derived from (master, family, param)
        ed_seed = derive_seed(SEED_MASTER, "ed", family, f"{pval:.2f}")
        E0, psi0 = lanczos_lowest(
            matvec, dim, n_iter=LANCZOS_N_ITER, tol=LANCZOS_TOL, seed=ed_seed
        )

        # Sanity check: E0 matches reference within tolerance
        E_ref = ref["energy"]
        rel_err = abs(E0 - E_ref) / max(abs(E_ref), 1e-12)
        if rel_err > ENERGY_RTOL:
            raise RuntimeError(
                f"Energy mismatch for {cid}: ED={E0:.6f}, ref={E_ref:.6f}, "
                f"rel_err={rel_err:.2e}"
            )
        print(f"  {cid}: E0={E0:.6f} (matches ref within {rel_err:.2e})")

        # Generate snapshots for each basis
        for basis in BASES:
            seed = derive_seed(SEED_MASTER, SEED_DATA_GEN, cid, basis)
            shots, used_seed = generate_snapshots_for_basis(
                psi0, basis, SHOTS_PER_CONFIG_BASIS, N_SITES, seed
            )

            output_path = output_dir / basis / f"{cid}.npz"
            save_snapshots(
                snapshots=shots,
                config_id=cid,
                family=family,
                param_name=pname,
                param_value=pval,
                basis=basis,
                seed=used_seed,
                energy_ref=E_ref,
                output_path=output_path,
            )

            entry = {
                "config_id": cid,
                "family": family,
                "param_name": pname,
                "param_value": pval,
                "basis": basis,
                "seed": used_seed,
                "n_shots": int(shots.shape[0]),
                "N": int(shots.shape[1]),
                "energy_ref": E_ref,
                "path": str(output_path),
            }
            snapshots_manifest.append(entry)

    # Build reuse_map (Option B)
    reuse_map = build_reuse_map(config_ids, BASES)

    # Write manifest
    update_manifest(manifest_path, raw_refs, snapshots_manifest, reuse_map)

    print(f"\nGenerated {len(snapshots_manifest)} snapshot files")
    print(f"Manifest written to {manifest_path}")
    return 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="EXP-02 run_01 — generate all bases")
    parser.add_argument("--raw-ref", type=Path,
                        default=Path("exp01/data/raw_ref"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("exp02/data/snapshots"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("exp02/data/generation_manifest.json"))
    args = parser.parse_args()
    raise SystemExit(main(args.raw_ref, args.output_dir, args.manifest))
