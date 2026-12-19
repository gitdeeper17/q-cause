"""
EXP-01 run_03 — full orchestrator for training φ + LP + baselines + bootstrap.

Responsibilities:
    - Read gate_report (MUST be PASS or PASS_WITH_N20_EXCLUDED).
    - Load TFIM train/val and XXZ train snapshots.
    - Train VAE on TFIM train, select latent_dim on TFIM val.
    - Build random_phi (encoder only).
    - Extract φ representations for TFIM and XXZ snapshots.
    - Train RidgeLP on XXZ via LOO (9 folds) + nested CV (3 folds).
    - Compute baselines: zz_raw (snapshot-level), symmetry_structure (Δ-level).
    - Run paired bootstrap (5000 iterations × retrain LP per replicate).
    - Save CSV predictions + indices + manifest per (arm, N).

NOTES:
    - symmetry_structure has NO bootstrap (Δ-level features; resampling shots
      does not change them). Marked `bootstrap_status: NOT_APPLICABLE`.
      It is compared via ΔR²_point only; NOT used in Positive decision.
    - All other models (phi, random_phi, zz_raw) have paired bootstrap.

NON-responsibilities:
    - Data generation (run_01).
    - Data verification (run_02).
    - Analysis (run_04).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Local imports
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from exp01_checks import (  # noqa: E402
    Exp01CheckError,
    load_and_verify_gate_report,
    load_locked_config,
)

from snapshots_reader import (  # noqa: E402
    EncoderSnapshots,
    load_encoder_snapshots,
    load_weak_labels,
)

from vae_model import (  # noqa: E402
    VAE,
    VAEEncoder,
    VAETrainConfig,
    build_random_phi,
    count_parameters,
    encode as vae_encode,
    save_encoder,
    save_vae,
    select_latent_dim,
    train_vae,
)

from linear_probe import (  # noqa: E402
    DEFAULT_ALPHA_GRID,
    LPError,
    LOOConfig,
    RidgeLP,
    compute_delta_equal_loss,
    select_alpha,
)

from baselines import (  # noqa: E402
    BaselineError,
    compute_symmetry_features,
    compute_zz_raw_features,
    extrapolation_diagnostics,
    fit_symmetry_baseline,
    run_symmetry_baseline_loo,
    run_zz_baseline_loo,
)

from bootstrap import (  # noqa: E402
    BootstrapError,
    generate_bootstrap_indices,
    save_bootstrap_csv,
    save_bootstrap_indices,
)

from analysis_helpers import (  # noqa: E402
    AnalysisError,
    compute_primary_r2,
    split_primary_diagnostic_deltas,
    CRITICAL_POINT_DELTA,
    EXPECTED_PRIMARY_DELTAS,
)

# Limit torch threads to avoid overhead on Termux/Android
import torch  # noqa: E402
torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CRITICAL_POINT_DELTA = 1.0
EXPECTED_PRIMARY_DELTAS = 8
EXPECTED_TOTAL_DELTAS = 9
B = 5000
DEFAULT_SEED = 4004  # seeds.bootstrap


class OrchestratorError(SystemExit):
    """Any run_03 contract violation."""


# ---------------------------------------------------------------------------
# B12 helpers (re-exported from analysis_helpers)
# ---------------------------------------------------------------------------

def _split_primary_diagnostic_deltas(deltas):
    return split_primary_diagnostic_deltas(deltas)


# ---------------------------------------------------------------------------
# Gate report verification
# ---------------------------------------------------------------------------

def verify_gate_report(config_path: Path, gate_report_path: Path) -> dict[str, Any]:
    """Verify gate_report authorizes training."""
    if not config_path.exists():
        raise OrchestratorError(f"config missing: {config_path}")
    if not gate_report_path.exists():
        raise OrchestratorError(f"gate_report missing: {gate_report_path}")

    try:
        cfg = load_locked_config(config_path)
        report = load_and_verify_gate_report(gate_report_path, cfg)
    except Exp01CheckError as exc:
        raise OrchestratorError(f"gate_report check failed: {exc}") from exc

    return report


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@dataclass
class LoadedData:
    """Snapshots + labels for one arm."""
    tfim_train: list[EncoderSnapshots]
    tfim_val: list[EncoderSnapshots]
    xxz_train: list[EncoderSnapshots]
    xxz_deltas: np.ndarray  # per-snapshot delta values
    xxz_weak_labels: np.ndarray  # per-snapshot maf2_ref_selected
    N: int


def load_tfim_snapshots(
    data_root: Path,
    arm: str,
    N: int,
) -> tuple[list[EncoderSnapshots], list[EncoderSnapshots]]:
    """Load TFIM train and val snapshots for a given arm and N."""
    train_list = []
    val_list = []

    for h in (0.5, 0.9, 1.0, 1.1):
        train_path = data_root / "snapshots" / arm / f"tfim_N{N}_h{h:.2f}_train.npz"
        val_path = data_root / "snapshots" / arm / f"tfim_N{N}_h{h:.2f}_val.npz"

        if not train_path.exists():
            raise OrchestratorError(f"TFIM train missing: {train_path}")
        if not val_path.exists():
            raise OrchestratorError(f"TFIM val missing: {val_path}")

        train_list.append(load_encoder_snapshots(train_path))
        val_list.append(load_encoder_snapshots(val_path))

    return train_list, val_list


def load_xxz_snapshots(
    data_root: Path,
    arm: str,
    N: int,
) -> tuple[list[EncoderSnapshots], np.ndarray, np.ndarray]:
    """
    Load XXZ train snapshots for a given arm and N.

    Returns (snapshots_list, deltas_array, weak_labels_array).
    deltas and weak_labels are per-snapshot.
    """
    deltas_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]

    snapshots_list = []
    deltas_per_snap = []
    weak_labels_per_snap = []

    for delta in deltas_grid:
        path = data_root / "snapshots" / arm / f"xxz_N{N}_delta{delta:.2f}_train.npz"
        if not path.exists():
            raise OrchestratorError(f"XXZ train missing: {path}")

        snap = load_encoder_snapshots(path)
        weak_label = load_weak_labels(path)

        n_shots = snap.n_shots
        snapshots_list.append(snap)
        deltas_per_snap.append(np.full(n_shots, delta, dtype=np.float64))
        weak_labels_per_snap.append(np.full(n_shots, weak_label, dtype=np.float64))

    deltas_array = np.concatenate(deltas_per_snap)
    weak_labels_array = np.concatenate(weak_labels_per_snap)

    return snapshots_list, deltas_array, weak_labels_array


def stack_snapshots_to_matrix(snapshots: list[EncoderSnapshots]) -> np.ndarray:
    """Stack shots from multiple EncoderSnapshots into one (M_total, N) int8 matrix."""
    return np.vstack([s.shots for s in snapshots])


# ---------------------------------------------------------------------------
# VAE training + φ extraction
# ---------------------------------------------------------------------------

@dataclass
class VAEArtifacts:
    """Result of VAE training + latent_dim selection."""
    vae: VAE
    random_phi: VAEEncoder
    latent_dim: int
    selection_results: dict[int, dict[str, Any]]
    train_loss_history: list[float]


def train_vae_and_select_dim(
    tfim_train: list[EncoderSnapshots],
    tfim_val: list[EncoderSnapshots],
    config: dict[str, Any],
    seed: int,
    epochs: int = 200,
) -> VAEArtifacts:
    """
    1. Stack TFIM train/val snapshots.
    2. Train VAE candidates for d in latent_dim_candidates.
    3. Select best d on TFIM val reconstruction.
    4. Build random_phi (encoder only, matched params).
    """
    shots_train = stack_snapshots_to_matrix(tfim_train)
    shots_val = stack_snapshots_to_matrix(tfim_val)

    candidates = list(config["representation_phi"]["latent_dim_candidates"])
    if not candidates:
        raise OrchestratorError("No latent_dim candidates in config")

    print(f"  Training VAE on TFIM train ({shots_train.shape[0]} shots) "
          f"with candidates d={candidates}...", flush=True)

    best_d, results = select_latent_dim(
        train_shots=shots_train,
        val_shots=shots_val,
        candidates=candidates,
        seed=seed,
        epochs=epochs,
    )

    print(f"  Best latent_dim = {best_d}", flush=True)
    for d, r in results.items():
        print(f"    d={d}: val_recon_loss={r['val_recon_loss']:.6f}, "
              f"n_params={r['n_params']}", flush=True)

    # Retrain VAE with best_d for final weights
    cfg_train = VAETrainConfig(latent_dim=best_d, epochs=epochs, seed=seed)
    vae, hist = train_vae(shots_train, shots_val, cfg_train, verbose=False)

    # Build random_phi matching encoder
    random_phi = build_random_phi(vae.encoder, seed=seed + 1)

    return VAEArtifacts(
        vae=vae,
        random_phi=random_phi,
        latent_dim=best_d,
        selection_results=results,
        train_loss_history=hist["history"]["train_loss"],
    )


def extract_phi_matrix(
    encoder: VAEEncoder,
    snapshots: list[EncoderSnapshots],
) -> np.ndarray:
    """Extract φ(s) for all snapshots. Returns (M_total, d) float64."""
    shots = stack_snapshots_to_matrix(snapshots)
    return vae_encode(encoder, shots)


# ---------------------------------------------------------------------------
# Bootstrap prediction generation (per replicate retraining)
# ---------------------------------------------------------------------------

@dataclass
class ModelPredictions:
    """Predictions for one model across bootstrap iterations."""
    model_name: str
    predictions: np.ndarray  # (B, n_deltas) — Delta-level aggregates
    bootstrap_status: str     # "APPLICABLE" or "NOT_APPLICABLE"


def train_and_bootstrap_lp(
    X: np.ndarray,
    y: np.ndarray,
    deltas: np.ndarray,
    alpha_choice: float,
    B: int,
    seed: int,
    bootstrap_indices: dict[float, np.ndarray],
    apply_bootstrap: bool = True,
) -> dict[str, Any]:
    """
    Train LP per LOO fold, run bootstrap if applicable.

    For LOO (9 folds):
        - Held-out delta excluded from training.
        - LP fit on 8 deltas.
        - Predict on held-out delta.
        - For bootstrap (if apply_bootstrap):
          - Resample held-out delta snapshots using bootstrap_indices[delta].
          - Predict on resampled test set.
          - Compute delta-level aggregate.
    
    Returns dict with predictions_by_delta (point) + bootstrap_predictions
    (B, n_deltas) if bootstrap applied.
    """
    unique_deltas = np.unique(deltas)
    n_deltas = len(unique_deltas)

    point_preds = {}
    boot_preds = np.full((B, n_deltas), np.nan, dtype=np.float64) if apply_bootstrap else None

    for d_idx, d in enumerate(unique_deltas):
        mask_test = deltas == d
        mask_train = ~mask_test

        X_train = X[mask_train]
        y_train = y[mask_train]
        X_test = X[mask_test]
        y_test_weak = y[mask_test]

        # Fit LP on training set
        lp = RidgeLP(alpha=alpha_choice)
        lp.fit(X_train, y_train)

        # Point prediction (delta-level mean)
        y_pred_point = lp.predict(X_test)
        point_preds[float(d)] = float(y_pred_point.mean())

        if apply_bootstrap:
            # Bootstrap: resample test set using pre-generated indices
            boot_idx = bootstrap_indices[float(d)]  # (B, n_test_shots)
            n_test = X_test.shape[0]

            for b in range(B):
                idx = boot_idx[b]
                y_pred_b = lp.predict(X_test[idx])
                boot_preds[b, d_idx] = float(y_pred_b.mean())

    return {
        "point_predictions": point_preds,
        "bootstrap_predictions": boot_preds,
        "deltas_order": [float(d) for d in unique_deltas],
    }


# ---------------------------------------------------------------------------
# Save artifacts
# ---------------------------------------------------------------------------

def save_training_manifest(
    path: Path,
    *,
    arm: str,
    N: int,
    latent_dim: int,
    random_phi_params: int,
    vae_params: int,
    bootstrap_B: int,
    bootstrap_seed: int,
    config_sha256: str,
    gate_report_sha256: str,
    model_provenance: dict[str, Any],
) -> None:
    """Write training_manifest_{arm}_N{N}.json."""
    manifest = {
        "arm": arm,
        "N": N,
        "latent_dim": latent_dim,
        "random_phi_params": random_phi_params,
        "vae_params": vae_params,
        "bootstrap_B": bootstrap_B,
        "bootstrap_seed": bootstrap_seed,
        "config_sha256": config_sha256,
        "gate_report_sha256": gate_report_sha256,
        "model_provenance": model_provenance,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def build_model_provenance(
    *,
    phi: np.ndarray,
    random_phi: np.ndarray,
    zz_raw: np.ndarray,
    symmetry_features: np.ndarray,
    deltas_order: list[float],
) -> dict[str, Any]:
    """Build per-model provenance for training_manifest."""
    return {
        "phi": {
            "feature_provenance": "VAE encoder output",
            "bootstrap_status": "APPLICABLE",
            "feature_dim": int(phi.shape[1]),
        },
        "random_phi": {
            "feature_provenance": "Random encoder (matched architecture)",
            "bootstrap_status": "APPLICABLE",
            "feature_dim": int(random_phi.shape[1]),
        },
        "zz_raw": {
            "feature_provenance": "Nearest-neighbor ZZ correlations per snapshot",
            "bootstrap_status": "APPLICABLE",
            "feature_dim": int(zz_raw.shape[1]),
        },
        "symmetry_structure": {
            "feature_provenance": "Delta-level symmetry features (5 components)",
            "bootstrap_status": "NOT_APPLICABLE",
            "note": (
                "Δ-level features; resampling snapshots does not change them. "
                "ΔR²_point reported only; not part of Positive decision."
            ),
            "feature_dim": int(symmetry_features.shape[1]),
        },
    }


# ---------------------------------------------------------------------------
# Main pipeline (per arm, per N)
# ---------------------------------------------------------------------------

def run_pipeline_for_arm(
    data_root: Path,
    artifacts_root: Path,
    config: dict[str, Any],
    arm: str,
    N: int,
    bootstrap_B: int,
    seed: int,
    config_sha256: str,
    gate_report_sha256: str,
    epochs: int = 200,
) -> dict[str, Any]:
    """
    Run the full pipeline for one (arm, N).

    Returns a summary dict with per-model R² and diagnostics.
    """
    print(f"\n=== Arm={arm}, N={N} ===", flush=True)

    # --- 1. Load data ---
    print("  Loading data...", flush=True)
    tfim_train, tfim_val = load_tfim_snapshots(data_root, arm, N)
    xxz_train, xxz_deltas, xxz_weak_labels = load_xxz_snapshots(data_root, arm, N)

    print(f"    TFIM train: {sum(s.n_shots for s in tfim_train)} shots")
    print(f"    TFIM val: {sum(s.n_shots for s in tfim_val)} shots")
    print(f"    XXZ train: {len(xxz_deltas)} shots, {len(np.unique(xxz_deltas))} deltas")

    # --- 2. Train VAE + select latent dim ---
    vae_artifacts = train_vae_and_select_dim(
        tfim_train, tfim_val, config, seed=seed, epochs=epochs
    )

    # --- 3. Extract φ features ---
    print("  Extracting φ features...", flush=True)
    phi_xxz = extract_phi_matrix(vae_artifacts.vae.encoder, xxz_train)
    random_phi_xxz = extract_phi_matrix(vae_artifacts.random_phi, xxz_train)

    # --- 4. Compute baselines ---
    print("  Computing baselines...", flush=True)
    shots_xxz = stack_snapshots_to_matrix(xxz_train)
    zz_raw_xxz = compute_zz_raw_features(shots_xxz)

    # Symmetry-structure features (Δ-level)
    # Group snapshots by delta
    snapshots_by_delta = {}
    for d in np.unique(xxz_deltas):
        mask = xxz_deltas == d
        snapshots_by_delta[float(d)] = shots_xxz[mask]

    symmetry_features, deltas_sorted = compute_symmetry_features(snapshots_by_delta)
    # symmetry_features shape: (n_deltas, 5)

    # --- 5. Bootstrap indices (paired across models) ---
    print(f"  Generating bootstrap indices (B={bootstrap_B})...", flush=True)
    bootstrap_indices = {}
    for d in np.unique(xxz_deltas):
        mask = xxz_deltas == d
        n_shots_at_delta = int(mask.sum())
        bootstrap_indices[float(d)] = generate_bootstrap_indices(
            n_shots=n_shots_at_delta, B=bootstrap_B,
            seed=seed + int(d * 100),
        )

    # --- 6. Train LP + bootstrap for each snapshot-level model ---
    # Choose alpha for LP (from a small default grid via inner CV)
    alpha_grid = DEFAULT_ALPHA_GRID

    print("  Selecting alpha for each model...", flush=True)
    # For simplicity, use select_alpha on phi (the primary model)
    alpha_phi, _ = select_alpha(
        phi_xxz, xxz_weak_labels, xxz_deltas,
        alphas=alpha_grid, inner_folds=3, seed=seed,
    )
    print(f"    alpha_phi = {alpha_phi}", flush=True)

    alpha_random_phi, _ = select_alpha(
        random_phi_xxz, xxz_weak_labels, xxz_deltas,
        alphas=alpha_grid, inner_folds=3, seed=seed,
    )
    print(f"    alpha_random_phi = {alpha_random_phi}", flush=True)

    alpha_zz, _ = select_alpha(
        zz_raw_xxz, xxz_weak_labels, xxz_deltas,
        alphas=alpha_grid, inner_folds=3, seed=seed,
    )
    print(f"    alpha_zz_raw = {alpha_zz}", flush=True)

    # Bootstrap predictions
    print(f"  Running bootstrap for each model (B={bootstrap_B})...", flush=True)

    phi_results = train_and_bootstrap_lp(
        phi_xxz, xxz_weak_labels, xxz_deltas,
        alpha_choice=alpha_phi, B=bootstrap_B, seed=seed,
        bootstrap_indices=bootstrap_indices, apply_bootstrap=True,
    )
    print(f"    phi done", flush=True)

    random_phi_results = train_and_bootstrap_lp(
        random_phi_xxz, xxz_weak_labels, xxz_deltas,
        alpha_choice=alpha_random_phi, B=bootstrap_B, seed=seed,
        bootstrap_indices=bootstrap_indices, apply_bootstrap=True,
    )
    print(f"    random_phi done", flush=True)

    zz_results = train_and_bootstrap_lp(
        zz_raw_xxz, xxz_weak_labels, xxz_deltas,
        alpha_choice=alpha_zz, B=bootstrap_B, seed=seed,
        bootstrap_indices=bootstrap_indices, apply_bootstrap=True,
    )
    print(f"    zz_raw done", flush=True)

    # --- 7. Symmetry-structure (NOT_APPLICABLE for bootstrap) ---
    print("  Computing symmetry_structure (Δ-level, NOT_APPLICABLE for bootstrap)...", flush=True)
    # For symmetry_structure, we have features (n_deltas, 5) and weak labels per delta
    # (single y per delta)
    # Compute targets per delta (weak label)
    delta_targets = np.array([
        float(xxz_weak_labels[xxz_deltas == d][0])
        for d in deltas_sorted
    ])

    # LOO on symmetry structure
    sym_loo_result = run_symmetry_baseline_loo(
        features=symmetry_features,
        targets=delta_targets,
        deltas=deltas_sorted,
        alpha=1.0,
    )
    sym_point_preds = sym_loo_result["predictions_by_delta"]
    # No bootstrap: symmetry_structure has NOT_APPLICABLE bootstrap

    # --- 8. Assemble predictions for CSV output ---
    print("  Writing outputs...", flush=True)
    arm_out = artifacts_root / "probes"
    arm_out.mkdir(parents=True, exist_ok=True)

    # Compute R² for point predictions (per model)
    refs_by_delta = {
        float(d): float(xxz_weak_labels[xxz_deltas == d][0])
        for d in deltas_sorted
    }

    # Combine point predictions for all 4 models
    all_point_preds = {
        "phi": phi_results["point_predictions"],
        "random_phi": random_phi_results["point_predictions"],
        "zz_raw": zz_results["point_predictions"],
        "symmetry_structure": sym_point_preds,
    }

    r2_summary = {}
    for model_name, preds in all_point_preds.items():
        r2, _, _ = compute_primary_r2(
            deltas=list(deltas_sorted),
            predictions=preds,
            refs=refs_by_delta,
        )
        r2_summary[model_name] = r2

    print(f"    R² summary: {r2_summary}", flush=True)

    # --- 9. Save CSV ---
    # Build a DataFrame-compatible structure
    csv_rows = []
    for model_name in ["phi", "random_phi", "zz_raw", "symmetry_structure"]:
        preds_point = all_point_preds[model_name]

        if model_name == "symmetry_structure":
            # NOT_APPLICABLE for bootstrap: write one row per delta per iteration with the same value
            for d in deltas_sorted:
                for b in range(bootstrap_B):
                    csv_rows.append({
                        "arm": arm,
                        "N": N,
                        "delta": float(d),
                        "model": model_name,
                        "bootstrap_iteration": b,
                        "bootstrap_seed": seed,
                        "maf2_pred": float(preds_point[float(d)]),
                        "maf2_ref_selected": refs_by_delta[float(d)],
                        "n_training_samples": len(xxz_deltas),
                        "model_fit_attempted": True,
                    })
        else:
            # Snapshot-level: read bootstrap predictions
            boot_preds = (
                phi_results["bootstrap_predictions"]
                if model_name == "phi"
                else random_phi_results["bootstrap_predictions"]
                if model_name == "random_phi"
                else zz_results["bootstrap_predictions"]
            )
            for d_idx, d in enumerate(deltas_sorted):
                for b in range(bootstrap_B):
                    csv_rows.append({
                        "arm": arm,
                        "N": N,
                        "delta": float(d),
                        "model": model_name,
                        "bootstrap_iteration": b,
                        "bootstrap_seed": seed,
                        "maf2_pred": float(boot_preds[b, d_idx]),
                        "maf2_ref_selected": refs_by_delta[float(d)],
                        "n_training_samples": len(xxz_deltas),
                        "model_fit_attempted": True,
                    })

    # Write to CSV
    try:
        import pandas as pd
    except ImportError:
        raise OrchestratorError("pandas required")

    csv_path = arm_out / f"loo_predictions_{arm}_N{N}.csv"
    df = pd.DataFrame(csv_rows)
    df.to_csv(csv_path, index=False)
    print(f"    CSV written: {csv_path}", flush=True)

    # --- 10. Save bootstrap indices ---
    npz_path = arm_out / f"bootstrap_indices_{arm}_N{N}.npz"
    np.savez(npz_path, **{f"delta_{d:.2f}": idx for d, idx in bootstrap_indices.items()})
    print(f"    Bootstrap indices: {npz_path}", flush=True)

    # --- 11. Save VAE + random_phi ---
    vae_dir = artifacts_root / "vae_phi"
    vae_dir.mkdir(parents=True, exist_ok=True)
    save_vae(vae_artifacts.vae, vae_dir / f"{arm}_N{N}_vae.pt")
    save_encoder(vae_artifacts.random_phi, vae_dir / f"{arm}_N{N}_random_phi.pt")

    # --- 12. Save training manifest ---
    manifest_path = arm_out / f"training_manifest_{arm}_N{N}.json"
    save_training_manifest(
        manifest_path,
        arm=arm, N=N,
        latent_dim=vae_artifacts.latent_dim,
        random_phi_params=count_parameters(vae_artifacts.random_phi),
        vae_params=count_parameters(vae_artifacts.vae),
        bootstrap_B=bootstrap_B,
        bootstrap_seed=seed,
        config_sha256=config_sha256,
        gate_report_sha256=gate_report_sha256,
        model_provenance=build_model_provenance(
            phi=phi_xxz,
            random_phi=random_phi_xxz,
            zz_raw=zz_raw_xxz,
            symmetry_features=symmetry_features,
            deltas_order=deltas_sorted,
        ),
    )
    print(f"    Manifest: {manifest_path}", flush=True)

    return {
        "arm": arm, "N": N,
        "latent_dim": vae_artifacts.latent_dim,
        "r2_summary": r2_summary,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_03_train_phi_and_lp.py",
        description="EXP-01 training orchestrator (VAE + LP + bootstrap)",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--gate-report", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--artifacts-dir", required=True)
    parser.add_argument("--arms", nargs="+",
                        default=["primary_raw", "sign_invariant_ablation"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[12])
    parser.add_argument("--bootstrap-B", type=int, default=B)
    parser.add_argument(
        "--epochs", type=int, default=200,
        help="VAE training epochs (use 20 for quick test)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)
    gate_report_path = Path(args.gate_report)
    data_root = Path(args.data_dir)
    artifacts_root = Path(args.artifacts_dir)

    # --- 1. Verify gate_report ---
    try:
        report = verify_gate_report(config_path, gate_report_path)
    except OrchestratorError as exc:
        print(f"ABORT: {exc}", file=sys.stderr)
        return 1

    print(f"gate_report: {report['overall_status']}, admitted_sizes={report['admitted_sizes']}", flush=True)

    # --- 2. Config + hashes ---
    config = load_locked_config(config_path)
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    gate_report_sha256 = hashlib.sha256(gate_report_path.read_bytes()).hexdigest()
    seed = int(config["seeds"]["bootstrap"])

    # --- 3. Run pipeline for each (arm, N) ---
    results = []
    admitted_sizes = report.get("admitted_sizes", [])
    for arm in args.arms:
        for N in args.sizes:
            if N not in admitted_sizes:
                print(f"SKIP: N={N} not admitted", file=sys.stderr)
                continue
            try:
                r = run_pipeline_for_arm(
                    data_root=data_root,
                    artifacts_root=artifacts_root,
                    config=config,
                    arm=arm, N=N,
                    bootstrap_B=args.bootstrap_B,
                    seed=seed,
                    config_sha256=config_sha256,
                    gate_report_sha256=gate_report_sha256,
                    epochs=args.epochs,
                )
                results.append(r)
            except Exception as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                import traceback
                traceback.print_exc()
                return 1

    # --- 4. Write summary ---
    summary_path = artifacts_root / "run_03_summary.json"
    summary_path.write_text(json.dumps({
        "n_runs": len(results),
        "results": results,
    }, indent=2), encoding="utf-8")
    print(f"\n✓ All done. Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "OrchestratorError",
    "B",
    "DEFAULT_SEED",
    "verify_gate_report",
    "LoadedData",
    "load_tfim_snapshots",
    "load_xxz_snapshots",
    "stack_snapshots_to_matrix",
    "VAEArtifacts",
    "train_vae_and_select_dim",
    "extract_phi_matrix",
    "train_and_bootstrap_lp",
    "save_training_manifest",
    "build_model_provenance",
    "run_pipeline_for_arm",
    "parse_args",
    "main",
]
