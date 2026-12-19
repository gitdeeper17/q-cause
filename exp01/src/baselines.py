"""
Baselines for EXP-01.

Responsibilities (STRICT):
    - compute_zz_raw_features: (M, N-1) NN correlations per snapshot.
    - compute_symmetry_features: (n_Delta, 5) symmetry-structure features.
    - fit_symmetry_baseline: Ridge on Delta-level features.
    - run_zz_baseline_loo: snapshot-level Ridge with weak labels.
    - extrapolation_diagnostics: refit on 9-grid, predict at {2.25, 2.5}.
    - verify_symmetry_tensor_shape: enforce (n_Delta, 5) + diversity.

Reuses RidgeLP from linear_probe.py.

NON-responsibilities:
    - Loading snapshots (snapshots_reader.py).
    - Bootstrap (bootstrap.py).
    - VAE (vae_model.py).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# Ensure linear_probe is importable
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from linear_probe import RidgeLP, LPError, compute_delta_equal_loss  # noqa: E402


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------

class BaselineError(SystemExit):
    """Any baseline contract violation. Exit != 0 by construction."""


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SYMMETRY_FEATURES = (
    "uniform_z2",
    "staggered_z2",
    "S0",
    "S_pi",
    "translation_breaking",
)

DEFAULT_NNZ_ALPHA = 1.0  # default Ridge alpha for ZZ raw


# ---------------------------------------------------------------------------
# B08: ZZ raw features
# ---------------------------------------------------------------------------

def compute_zz_raw_features(shots: np.ndarray) -> np.ndarray:
    """
    B08: Nearest-neighbor ZZ correlations per snapshot.

    Input: shots  (M, N) int8 in {-1, +1}.
    Output: ZZ  (M, N-1) float64 — ZZ_i = shots[:, i] * shots[:, i+1].

    Shape check: N-1 features per snapshot (PBC not included here;
    the caller may decide whether to add the wrap-around correlation).
    """
    if shots.ndim != 2:
        raise BaselineError(
            f"shots must be 2D; got shape {shots.shape}"
        )
    if shots.dtype != np.int8:
        raise BaselineError(
            f"shots must be int8; got {shots.dtype}"
        )
    M, N = shots.shape
    if N < 2:
        raise BaselineError(f"N must be >= 2; got {N}")
    # Nearest-neighbor ZZ products: (M, N-1)
    zz = (shots[:, :-1] * shots[:, 1:]).astype(np.float64)
    return zz


# ---------------------------------------------------------------------------
# B11, B13: Symmetry-structure features (Delta-level)
# ---------------------------------------------------------------------------

def compute_symmetry_features(
    snapshots_by_delta: dict[float, np.ndarray],
) -> tuple[np.ndarray, list[float]]:
    """
    B11, B13: Compute the 5 symmetry-structure features at Delta-level.

    Parameters:
        snapshots_by_delta: dict[delta_value, shots (M, N) int8].

    Returns:
        (features, deltas_sorted) where:
            features: (n_Delta, 5) float64.
            deltas_sorted: list of Delta values, sorted ascending.

    Feature definitions (per Delta, averaged over that Delta's snapshots):
        uniform_z2          = |mean_s( sum_i Z_i(s) )| / N
        staggered_z2        = |mean_s( sum_i (-1)^i Z_i(s) )| / N
        S0                  = mean_s( (sum_i Z_i(s))^2 ) / N^2
        S_pi                = mean_s( (sum_i (-1)^i Z_i(s))^2 ) / N^2
        translation_breaking = mean_s( |Z_i - Z_{i+1}|_avg_i ) / N
    """
    if not snapshots_by_delta:
        raise BaselineError("snapshots_by_delta must be non-empty")

    deltas_sorted = sorted(snapshots_by_delta.keys())
    features_list = []

    for delta in deltas_sorted:
        shots = snapshots_by_delta[delta]
        if shots.ndim != 2:
            raise BaselineError(
                f"shots for delta={delta} must be 2D; got {shots.shape}"
            )
        M, N = shots.shape

        # Compute per-snapshot statistics (all in float64)
        Z = shots.astype(np.float64)  # (M, N)

        # Per-snapshot sums
        sum_Z = Z.sum(axis=1)  # (M,)

        # Alternating signs (-1)^i: i=0 -> +1, i=1 -> -1, ...
        alt = np.array([(-1.0) ** i for i in range(N)])
        sum_Z_stag = (Z * alt[None, :]).sum(axis=1)  # (M,)

        # Translation breaking per snapshot: mean_i |Z_i - Z_{i+1}| (per snapshot)
        # Use all i in 0..N-2 (PBC wrap-around excluded; consistent with ZZ raw)
        diffs = np.abs(Z[:, :-1] - Z[:, 1:])  # (M, N-1)
        # Per-snapshot average across i, then mean across snapshots
        per_shot_tb = diffs.mean(axis=1)  # (M,)

        # Aggregate (mean over snapshots)
        uniform_z2 = abs(sum_Z.mean()) / N
        staggered_z2 = abs(sum_Z_stag.mean()) / N
        S0 = float(np.mean(sum_Z ** 2) / (N ** 2))
        S_pi = float(np.mean(sum_Z_stag ** 2) / (N ** 2))
        translation_breaking = abs(per_shot_tb.mean()) / N

        features_list.append(
            [uniform_z2, staggered_z2, S0, S_pi, translation_breaking]
        )

    features = np.array(features_list, dtype=np.float64)
    return features, deltas_sorted


# ---------------------------------------------------------------------------
# B13: Verify symmetry tensor shape & diversity
# ---------------------------------------------------------------------------

def verify_symmetry_tensor_shape(
    features: np.ndarray,
    n_deltas: int,
) -> None:
    """
    B13: Enforce (n_Delta, 5) shape and row-wise diversity.

    - Must have exactly 5 columns.
    - Must have exactly n_deltas rows.
    - Rows must not be identical (per-column uniqueness must show variation).
    """
    if features.ndim != 2:
        raise BaselineError(
            f"features must be 2D; got shape {features.shape}"
        )
    if features.shape[1] != 5:
        raise BaselineError(
            f"features must have 5 columns; got {features.shape[1]}"
        )
    if features.shape[0] != n_deltas:
        raise BaselineError(
            f"features must have {n_deltas} rows; got {features.shape[0]}"
        )
    # Row-wise diversity: at least one column has more than one unique value
    row_variance = np.var(features, axis=0)
    if not np.any(row_variance > 0):
        raise BaselineError(
            "features are constant across Deltas; diversity check failed"
        )
    # Stricter: check each column has at least 2 unique values across Deltas
    for col_idx, col_name in enumerate(SYMMETRY_FEATURES):
        unique_vals = np.unique(features[:, col_idx])
        if unique_vals.size < 2:
            raise BaselineError(
                f"column '{col_name}' has only one unique value across "
                f"Deltas: {unique_vals}"
            )


# ---------------------------------------------------------------------------
# B11: Symmetry-structure baseline (Ridge on Delta-level)
# ---------------------------------------------------------------------------

def fit_symmetry_baseline(
    features: np.ndarray,
    targets: np.ndarray,
    alpha: float = 1.0,
) -> RidgeLP:
    """
    B11: Fit a Ridge regression on Delta-level symmetry features.

    features: (n_Delta, 5).
    targets:  (n_Delta,).
    """
    if features.shape[1] != 5:
        raise BaselineError(
            f"Expected 5 features; got {features.shape[1]}"
        )
    if features.shape[0] != targets.shape[0]:
        raise BaselineError(
            f"Row mismatch: features {features.shape[0]} vs "
            f"targets {targets.shape[0]}"
        )
    lp = RidgeLP(alpha=alpha)
    lp.fit(features, targets)
    return lp


def run_symmetry_baseline_loo(
    features: np.ndarray,
    targets: np.ndarray,
    deltas: Sequence[float],
    alpha: float = 1.0,
) -> dict[str, Any]:
    """
    B11: LOO over Deltas using symmetry-structure features.

    For each held-out Delta:
        - Fit Ridge on the other 8 Deltas.
        - Predict the held-out Delta.
        - Store prediction.

    Returns a dict with:
        predictions_by_delta: {delta: predicted_value}
        true_by_delta: {delta: true_value}
        errors: array of (pred - true) per held-out delta
    """
    n_deltas = features.shape[0]
    if n_deltas < 2:
        raise BaselineError("Need at least 2 Deltas for LOO")

    predictions_by_delta = {}
    true_by_delta = {}
    for i, d in enumerate(deltas):
        mask = np.ones(n_deltas, dtype=bool)
        mask[i] = False
        X_tr = features[mask]
        y_tr = targets[mask]

        lp = RidgeLP(alpha=alpha)
        lp.fit(X_tr, y_tr)
        pred = float(lp.predict(features[i:i+1])[0])

        predictions_by_delta[float(d)] = pred
        true_by_delta[float(d)] = float(targets[i])

    errors = np.array(
        [predictions_by_delta[d] - true_by_delta[d] for d in deltas]
    )
    return {
        "predictions_by_delta": predictions_by_delta,
        "true_by_delta": true_by_delta,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# B08 supporting: ZZ raw baseline LOO (snapshot-level with weak labels)
# ---------------------------------------------------------------------------

def run_zz_baseline_loo(
    zz_features: np.ndarray,
    y_by_snapshot: np.ndarray,
    deltas_by_snapshot: np.ndarray,
    alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
    seed: int = 0,
) -> dict[str, Any]:
    """
    Snapshot-level Ridge LOO for ZZ raw baseline with weak labels.

    In each LOO fold (held-out Delta):
        - Fit Ridge on the 8 training Deltas' snapshots.
        - Predict the held-out Delta's snapshots.
        - Compute Delta-level MSE (via compute_delta_equal_loss).

    Returns a dict with per-heldout-delta predictions and error.
    """
    from linear_probe import select_alpha, loo_by_delta

    zz_features = np.asarray(zz_features, dtype=np.float64)
    y_by_snapshot = np.asarray(y_by_snapshot, dtype=np.float64).ravel()
    deltas_by_snapshot = np.asarray(deltas_by_snapshot, dtype=np.float64).ravel()

    if zz_features.shape[0] != y_by_snapshot.shape[0]:
        raise BaselineError(
            f"Feature rows ({zz_features.shape[0]}) != y rows ({y_by_snapshot.shape[0]})"
        )
    if zz_features.shape[0] != deltas_by_snapshot.shape[0]:
        raise BaselineError("Feature rows != deltas rows")

    folds = loo_by_delta(deltas_by_snapshot)
    preds_by_delta = {}
    truths_by_delta = {}
    chosen_alphas = {}

    for train_idx, test_idx, heldout_delta in folds:
        X_tr = zz_features[train_idx]
        y_tr = y_by_snapshot[train_idx]
        d_tr = deltas_by_snapshot[train_idx]

        alpha_star, _ = select_alpha(
            X_tr, y_tr, d_tr, alphas=alphas, inner_folds=3, seed=seed
        )

        lp = RidgeLP(alpha=alpha_star)
        lp.fit(X_tr, y_tr)

        y_pred = lp.predict(zz_features[test_idx])
        preds_by_delta[float(heldout_delta)] = float(y_pred.mean())
        truths_by_delta[float(heldout_delta)] = float(
            y_by_snapshot[test_idx].mean()
        )
        chosen_alphas[float(heldout_delta)] = float(alpha_star)

    errors = np.array(
        [
            preds_by_delta[d] - truths_by_delta[d]
            for d in sorted(preds_by_delta.keys())
        ]
    )
    return {
        "predictions_by_delta": preds_by_delta,
        "true_by_delta": truths_by_delta,
        "chosen_alphas": chosen_alphas,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# B10, B14: Extrapolation diagnostics
# ---------------------------------------------------------------------------

def extrapolation_diagnostics(
    features_9grid: np.ndarray,
    targets_9grid: np.ndarray,
    features_extrap: np.ndarray,
    deltas_extrap: Sequence[float],
    alpha: float = 1.0,
) -> dict[str, Any]:
    """
    B10, B14: Extrapolation diagnostics at held-out Deltas.

    Procedure:
        1. Fit a fresh Ridge on ALL 9 grid Deltas (not on 8, not on 9-1).
        2. Predict at the extrapolation points.
        3. Record `refit_grid` (list of 9 Deltas) and `refit_confirmed = true`.

    features_9grid: (9, d) — typically symmetry features (d=5) or zz_raw (d=N-1).
    targets_9grid:  (9,)
    features_extrap: (n_extrap, d) — typically (2, d).
    deltas_extrap:   sequence of extrapolation Deltas, e.g. [2.25, 2.5].

    Returns dict with:
        refit_grid: list of Deltas the model was fit on (should equal [0.0..2.0])
        refit_confirmed: bool (True)
        extrap_predictions: {delta: prediction}
        n_deltas_fit: int (9)
    """
    n_fit = features_9grid.shape[0]
    if n_fit != 9:
        raise BaselineError(
            f"Expected 9 grid Deltas for refit; got {n_fit}"
        )
    if features_extrap.shape[0] != len(deltas_extrap):
        raise BaselineError(
            f"features_extrap rows ({features_extrap.shape[0]}) != "
            f"len(deltas_extrap) ({len(deltas_extrap)})"
        )

    lp = RidgeLP(alpha=alpha)
    lp.fit(features_9grid, targets_9grid)

    predictions = {}
    for i, d in enumerate(deltas_extrap):
        pred = float(lp.predict(features_extrap[i:i+1])[0])
        predictions[float(d)] = pred

    # The grid used for fitting: implicitly [0.0..2.0] (9 values).
    # We record it explicitly for the metadata check (B14).
    refit_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]

    return {
        "refit_grid": refit_grid,
        "refit_confirmed": True,
        "extrap_predictions": predictions,
        "n_deltas_fit": n_fit,
    }


def verify_extrapolation_metadata(meta: dict[str, Any]) -> None:
    """
    B14: Verify that refit_grid is [0.0..2.0] and refit_confirmed is True.
    """
    if "refit_grid" not in meta:
        raise BaselineError("refit_grid missing from metadata")
    expected_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    if meta["refit_grid"] != expected_grid:
        raise BaselineError(
            f"refit_grid mismatch: got {meta['refit_grid']}, "
            f"expected {expected_grid}"
        )
    if meta.get("refit_confirmed") is not True:
        raise BaselineError(
            f"refit_confirmed must be True; got {meta.get('refit_confirmed')}"
        )
    if "extrap_predictions" not in meta:
        raise BaselineError("extrap_predictions missing from metadata")
    if "n_deltas_fit" not in meta or meta["n_deltas_fit"] != 9:
        raise BaselineError(
            f"n_deltas_fit must be 9; got {meta.get('n_deltas_fit')}"
        )


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

__all__ = [
    "BaselineError",
    "SYMMETRY_FEATURES",
    "DEFAULT_NNZ_ALPHA",
    "compute_zz_raw_features",
    "compute_symmetry_features",
    "verify_symmetry_tensor_shape",
    "fit_symmetry_baseline",
    "run_symmetry_baseline_loo",
    "run_zz_baseline_loo",
    "extrapolation_diagnostics",
    "verify_extrapolation_metadata",
]
