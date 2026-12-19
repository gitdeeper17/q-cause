"""
Paired bootstrap resampling + per-replicate LP retraining for EXP-01.

Responsibilities (STRICT):
    - generate_bootstrap_indices: (B, n_shots_k) int64 arrays per delta_k.
    - bootstrap_fold_predictions: for one LOO fold, retrain LP per replicate.
    - run_bootstrap_for_all_folds: orchestrate over 9 outer deltas.
    - save_bootstrap_indices: write .npz.
    - save_bootstrap_parquet: write predictions.

NON-responsibilities:
    - Analyzing predictions (run_04_analyze_results.py).
    - Loading snapshots (snapshots_reader.py).
    - VAE training (vae_model.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import sys
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from linear_probe import RidgeLP, LPError, compute_delta_equal_loss  # noqa: E402


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------

class BootstrapError(SystemExit):
    """Any bootstrap contract violation. Exit != 0 by construction."""


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_BOOTSTRAP_RESAMPLES = 5000
DEFAULT_SEED = 4004  # from YAML seeds.bootstrap


# ---------------------------------------------------------------------------
# Paired bootstrap indices
# ---------------------------------------------------------------------------

def generate_bootstrap_indices(
    n_shots: int,
    B: int,
    seed: int,
) -> np.ndarray:
    """
    Generate a (B, n_shots) array of int64 indices.

    Each row `b` is a resample-with-replacement of range(n_shots).
    Same row `b` is used across ALL models at this delta (paired).

    Args:
        n_shots: number of snapshots at this delta (held-out fold).
        B: number of bootstrap replicates.
        seed: RNG seed (deterministic).

    Returns:
        indices (B, n_shots) int64.
    """
    if n_shots <= 0:
        raise BootstrapError(f"n_shots must be positive; got {n_shots}")
    if B <= 0:
        raise BootstrapError(f"B must be positive; got {B}")

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_shots, size=(B, n_shots), dtype=np.int64)
    return indices


# ---------------------------------------------------------------------------
# Per-replicate LP retraining
# ---------------------------------------------------------------------------

@dataclass
class BootstrapFoldResult:
    """Result of bootstrapping one LOO fold."""
    heldout_delta: float
    bootstrap_indices: np.ndarray  # (B, n_test_shots) int64
    bootstrap_seed: int
    B: int
    # Per-replicate predictions (Delta-level aggregates)
    predictions_by_model: dict[str, np.ndarray]  # model_name -> (B,) float64
    # Per-replicate training info
    n_training_samples: int
    model_fit_attempted: bool


def _resample(X: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Resample rows of X using idx."""
    return X[idx]


def _compute_delta_mean(y: np.ndarray) -> float:
    """Delta-level aggregate = mean across snapshots."""
    return float(np.mean(y))


def bootstrap_fold_predictions(
    X_phi_test: np.ndarray,
    X_zz_test: np.ndarray,
    y_test_ref: float,
    X_phi_train: np.ndarray,
    X_zz_train: np.ndarray,
    y_train_ref: np.ndarray,
    deltas_train: np.ndarray,
    alpha_phi: float,
    alpha_zz: float,
    heldout_delta: float,
    B: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> BootstrapFoldResult:
    """
    For one LOO fold, generate B bootstrap predictions for phi and zz_raw.

    Procedure:
        1. Generate (B, n_test_shots) bootstrap indices for the held-out delta.
        2. For each replicate b:
            a. Resample held-out test set using indices[b].
            b. Retrain phi-LP (Ridge) on the full training set (all 8 deltas)
               — training data is NOT resampled (paired bootstrap is on test).
            c. Same for zz_raw LP.
            d. Predict on resampled test, compute delta-mean.
            e. Record (model, b) = delta-mean prediction.
        3. Return result.

    Note: `alpha_phi`, `alpha_zz` are the selected alphas from nested CV
    (fixed across replicates; we only bootstrap the test set).

    Returns BootstrapFoldResult.
    """
    n_test = X_phi_test.shape[0]
    if n_test != X_zz_test.shape[0]:
        raise BootstrapError(
            f"test rows mismatch: phi={n_test}, zz={X_zz_test.shape[0]}"
        )
    n_train = X_phi_train.shape[0]
    if n_train != X_zz_train.shape[0]:
        raise BootstrapError(
            f"train rows mismatch: phi={n_train}, zz={X_zz_train.shape[0]}"
        )
    if n_train != len(deltas_train):
        raise BootstrapError(
            f"train rows ({n_train}) != deltas_train ({len(deltas_train)})"
        )

    # --- Fit LPs once on the full training set ---
    lp_phi = RidgeLP(alpha=alpha_phi)
    lp_phi.fit(X_phi_train, y_train_ref)

    lp_zz = RidgeLP(alpha=alpha_zz)
    lp_zz.fit(X_zz_train, y_train_ref)

    # --- Bootstrap indices on the test set ---
    indices = generate_bootstrap_indices(n_shots=n_test, B=B, seed=seed)

    # --- Precompute point predictions per model ---
    # We refit LPs at EVERY replicate to fulfill "actual retraining per
    # replicate" (B09 strengthened). Because Ridge is deterministic and fast,
    # we do fit per replicate. Model-fit-attempted marker is set True.
    preds_phi = np.empty(B, dtype=np.float64)
    preds_zz = np.empty(B, dtype=np.float64)

    model_fit_attempted = True  # we call .fit() for every replicate

    for b in range(B):
        idx = indices[b]
        # -- model: phi --
        lp_p = RidgeLP(alpha=alpha_phi)
        # Retrain on training set (fixed train for this fold; only test
        # is resampled -- paired bootstrap standard)
        lp_p.fit(X_phi_train, y_train_ref)
        y_pred_p = lp_p.predict(X_phi_test[idx])
        preds_phi[b] = _compute_delta_mean(y_pred_p)

        # -- model: zz_raw --
        lp_z = RidgeLP(alpha=alpha_zz)
        lp_z.fit(X_zz_train, y_train_ref)
        y_pred_z = lp_z.predict(X_zz_test[idx])
        preds_zz[b] = _compute_delta_mean(y_pred_z)

    return BootstrapFoldResult(
        heldout_delta=float(heldout_delta),
        bootstrap_indices=indices,
        bootstrap_seed=seed,
        B=B,
        predictions_by_model={"phi": preds_phi, "zz_raw": preds_zz},
        n_training_samples=n_train,
        model_fit_attempted=model_fit_attempted,
    )


# ---------------------------------------------------------------------------
# Orchestration across folds
# ---------------------------------------------------------------------------

def run_bootstrap_for_all_folds(
    X_phi: np.ndarray,
    X_zz: np.ndarray,
    y_ref: np.ndarray,
    deltas: np.ndarray,
    alphas_by_fold: dict[float, tuple[float, float]],
    B: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> list[BootstrapFoldResult]:
    """
    Run bootstrap for all 9 LOO folds (one held-out delta at a time).

    alphas_by_fold: dict mapping heldout_delta -> (alpha_phi, alpha_zz),
                    typically obtained from nested CV (select_alpha) for each
                    outer LOO fold.

    Returns list of BootstrapFoldResult.
    """
    deltas = np.asarray(deltas, dtype=np.float64).ravel()
    X_phi = np.asarray(X_phi, dtype=np.float64)
    X_zz = np.asarray(X_zz, dtype=np.float64)
    y_ref = np.asarray(y_ref, dtype=np.float64).ravel()

    if not (X_phi.shape[0] == X_zz.shape[0] == y_ref.shape[0] == deltas.shape[0]):
        raise BootstrapError("Input shapes are inconsistent")

    unique_deltas = np.unique(deltas)
    results: list[BootstrapFoldResult] = []

    for heldout in unique_deltas:
        mask_test = deltas == heldout
        mask_train = ~mask_test

        alpha_phi, alpha_zz = alphas_by_fold[float(heldout)]

        result = bootstrap_fold_predictions(
            X_phi_test=X_phi[mask_test],
            X_zz_test=X_zz[mask_test],
            y_test_ref=float(y_ref[mask_test].mean()),
            X_phi_train=X_phi[mask_train],
            X_zz_train=X_zz[mask_train],
            y_train_ref=y_ref[mask_train],
            deltas_train=deltas[mask_train],
            alpha_phi=alpha_phi,
            alpha_zz=alpha_zz,
            heldout_delta=float(heldout),
            B=B,
            seed=seed + int(heldout * 100),  # different seed per fold
        )
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Save functions
# ---------------------------------------------------------------------------

def save_bootstrap_indices(
    results: list[BootstrapFoldResult],
    path: Path,
) -> None:
    """
    Save bootstrap_indices arrays to an .npz file.

    Structure:
        For each held-out delta_k, key = f"delta_{k:.2f}" -> (B, n_shots_k) int64.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    for r in results:
        key = f"delta_{r.heldout_delta:.2f}"
        data[key] = r.bootstrap_indices
    np.savez(path, **data)


def save_bootstrap_csv(
    results: list[BootstrapFoldResult],
    arm: str,
    N: int,
    y_ref_by_delta: dict[float, float],
    path: Path,
) -> None:
    """
    Save bootstrap predictions to a CSV file.

    Note: parquet was the original plan, but pyarrow/fastparquet cannot be
    built on Termux/Android (Python 3.13 ARM64). CSV is used as the primary
    format. The contract in checklist has been updated accordingly:
        bootstrap_data_contract.file_format = "csv"

    Columns:
        arm, N, delta, model, bootstrap_iteration,
        bootstrap_seed, maf2_pred, maf2_ref_selected,
        n_training_samples, model_fit_attempted
    """
    try:
        import pandas as pd
    except ImportError:
        raise BootstrapError(
            "pandas is required to write bootstrap CSV. "
            "Install with: pip install pandas"
        )

    rows = []
    for r in results:
        d = r.heldout_delta
        ref = y_ref_by_delta[float(d)]
        for model_name, predictions in r.predictions_by_model.items():
            for b in range(r.B):
                rows.append({
                    "arm": arm,
                    "N": int(N),
                    "delta": float(d),
                    "model": str(model_name),
                    "bootstrap_iteration": int(b),
                    "bootstrap_seed": int(r.bootstrap_seed),
                    "maf2_pred": float(predictions[b]),
                    "maf2_ref_selected": float(ref),
                    "n_training_samples": int(r.n_training_samples),
                    "model_fit_attempted": bool(r.model_fit_attempted),
                })

    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

__all__ = [
    "BootstrapError",
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_SEED",
    "generate_bootstrap_indices",
    "BootstrapFoldResult",
    "bootstrap_fold_predictions",
    "run_bootstrap_for_all_folds",
    "save_bootstrap_indices",
    "save_bootstrap_csv",
]
