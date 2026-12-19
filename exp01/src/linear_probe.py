"""
Ridge Linear Probe for EXP-01.

Responsibilities (STRICT):
    - RidgeLP: numpy-based Ridge regression with sample weights.
    - verify_lp_features: reject forbidden features (delta, y_Delta, etc).
    - compute_delta_equal_loss: loss with equal Delta weights.
    - loo_nested_cv: outer LOO (9 folds) + inner CV (3 folds), grouped by Delta.
    - select_alpha: choose alpha using inner CV only.
    - LP fits ONLY on phi(s) features; never on delta or target.
    - max_trainable_params ceiling is enforced at construction.

NON-responsibilities:
    - Loading snapshots (snapshots_reader.py).
    - Training VAE (vae_model.py).
    - Bootstrap (bootstrap.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------

class LPError(SystemExit):
    """Any linear probe contract violation. Exit != 0 by construction."""


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FORBIDDEN_FEATURE_NAMES = frozenset(
    {
        "delta",
        "group_param",
        "y_Delta",
        "y_delta",
        "y",
        "target",
        "maf2_ref_selected",
        "maf2_shot_est",
    }
)

DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0)

MAX_TRAINABLE_PARAMS = 256  # from YAML linear_probe.max_trainable_params


# ---------------------------------------------------------------------------
# Feature validation
# ---------------------------------------------------------------------------

def verify_lp_features(
    X: Any, expected_dim: int | None = None
) -> None:
    """
    B02: Reject LP features that contain forbidden columns/names.

    Accepts:
        - numpy.ndarray (2D). No column names available; only `expected_dim`
          can be checked.
        - pandas.DataFrame (has `columns` attribute). Forbidden names are
          detected and rejected.
        - dict[str, array] (keys as feature names). Forbidden keys rejected.

    Raises LPError on any violation.
    """
    # --- dict case ---
    if isinstance(X, dict):
        forbidden = set(X.keys()) & FORBIDDEN_FEATURE_NAMES
        if forbidden:
            raise LPError(
                f"Forbidden features in LP input: {sorted(forbidden)}"
            )
        if expected_dim is not None and len(X) != expected_dim:
            raise LPError(
                f"Expected {expected_dim} features, got {len(X)}"
            )
        return

    # --- DataFrame case ---
    if hasattr(X, "columns"):
        cols = list(X.columns)
        forbidden = set(cols) & FORBIDDEN_FEATURE_NAMES
        if forbidden:
            raise LPError(
                f"Forbidden features in LP input: {sorted(forbidden)}"
            )
        if expected_dim is not None and X.shape[1] != expected_dim:
            raise LPError(
                f"Expected {expected_dim} features, got {X.shape[1]}"
            )
        return

    # --- NumPy / array-like case ---
    if not hasattr(X, "shape"):
        raise LPError(f"Unsupported X type: {type(X).__name__}")
    if len(X.shape) != 2:
        raise LPError(f"X must be 2D; got shape {X.shape}")
    if expected_dim is not None and X.shape[1] != expected_dim:
        raise LPError(
            f"Expected {expected_dim} features, got {X.shape[1]}"
        )


# ---------------------------------------------------------------------------
# Ridge LP
# ---------------------------------------------------------------------------

class RidgeLP:
    """
    Ridge linear probe implemented in NumPy.

    Model: y_hat = X @ coef_ + intercept_
    Objective: minimize ||W (y - X coef - b)||^2 + alpha * ||coef||^2

    Supports:
        - sample_weight in fit() (used for equal-Delta weighting).
        - predict() for point predictions.
        - n_trainable_params property (d + 1).

    Not:
        - Nonlinear (no hidden layers).
        - Multi-output (y must be 1D).
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise LPError(f"alpha must be positive; got {alpha}")
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self._n_features: int | None = None

    @property
    def n_trainable_params(self) -> int:
        if self.coef_ is None:
            raise LPError("Model not fitted; cannot count params")
        return int(self.coef_.size) + 1  # coef + intercept

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "RidgeLP":
        """
        Fit the Ridge model.

        X: (n, d) float array.
        y: (n,) float array.
        sample_weight: optional (n,) array of positive weights.

        Solution: closed-form via centered least squares with diagonal penalty.

        With weights W = diag(w):
            θ = (X^T W X + α I)^{-1} X^T W y_centered
            b = y_bar - X_bar @ θ
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.ndim != 2:
            raise LPError(f"X must be 2D; got {X.shape}")
        if y.ndim != 1:
            raise LPError(f"y must be 1D; got {y.shape}")
        if X.shape[0] != y.shape[0]:
            raise LPError(
                f"X rows ({X.shape[0]}) != y length ({y.shape[0]})"
            )
        n, d = X.shape
        if d + 1 > MAX_TRAINABLE_PARAMS:
            raise LPError(
                f"n_trainable_params={d+1} exceeds "
                f"MAX_TRAINABLE_PARAMS={MAX_TRAINABLE_PARAMS}"
            )

        if sample_weight is None:
            w = np.ones(n, dtype=np.float64)
        else:
            w = np.asarray(sample_weight, dtype=np.float64).ravel()
            if w.shape != (n,):
                raise LPError(
                    f"sample_weight shape mismatch: {w.shape} vs ({n},)"
                )
            if np.any(w <= 0):
                raise LPError("sample_weight must be strictly positive")

        # Weighted means for centering
        w_sum = w.sum()
        X_mean = (w[:, None] * X).sum(axis=0) / w_sum
        y_mean = (w * y).sum() / w_sum

        Xc = X - X_mean[None, :]
        yc = y - y_mean

        # Weighted normal equations
        Xw = Xc * w[:, None]
        A = Xc.T @ Xw + self.alpha * np.eye(d)
        b_vec = Xc.T @ (w * yc)

        try:
            coef = np.linalg.solve(A, b_vec)
        except np.linalg.LinAlgError:
            # Fallback: use least-squares (should not happen with α > 0)
            coef, *_ = np.linalg.lstsq(A, b_vec, rcond=None)

        self.coef_ = coef
        self.intercept_ = float(y_mean - X_mean @ coef)
        self._n_features = d
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise LPError("Model not fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise LPError(f"X must be 2D; got {X.shape}")
        if X.shape[1] != self.coef_.size:
            raise LPError(
                f"X has {X.shape[1]} features; model expects {self.coef_.size}"
            )
        return X @ self.coef_ + self.intercept_


# ---------------------------------------------------------------------------
# B04: Equal-Delta loss
# ---------------------------------------------------------------------------

def compute_delta_equal_loss(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    deltas: np.ndarray,
) -> float:
    """
    B04: Compute loss as the unweighted mean of per-Delta MSEs.

    L = (1/|D|) * Σ_{δ in D} MSE( predictions for δ vs truth for δ )

    Each distinct Delta contributes one equal term, regardless of how many
    snapshots it has.

    NOT the weighted mean (which would favor larger Delta groups).
    """
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    deltas = np.asarray(deltas, dtype=np.float64).ravel()
    if not (y_pred.shape == y_true.shape == deltas.shape):
        raise LPError(
            f"Shape mismatch: y_pred={y_pred.shape}, "
            f"y_true={y_true.shape}, deltas={deltas.shape}"
        )

    unique_deltas = np.unique(deltas)
    if unique_deltas.size == 0:
        raise LPError("No deltas present")

    per_delta_mse = []
    for d in unique_deltas:
        mask = deltas == d
        mse = float(np.mean((y_pred[mask] - y_true[mask]) ** 2))
        per_delta_mse.append(mse)

    return float(np.mean(per_delta_mse))


# ---------------------------------------------------------------------------
# Grouped k-fold splitter
# ---------------------------------------------------------------------------

def grouped_kfold_indices(
    deltas: np.ndarray, k: int, seed: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Produce k-fold splits GROUPED BY DELTA.

    Each fold holds out ALL indices of a subset of deltas.
    No snapshot from a held-out delta appears in the training set of the same
    fold.

    Returns list of (train_idx, test_idx) tuples of int arrays.
    """
    deltas = np.asarray(deltas).ravel()
    unique = np.unique(deltas)
    n_groups = unique.size
    if k > n_groups:
        raise LPError(
            f"k={k} > number of unique deltas={n_groups}"
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(unique)

    # Split groups as evenly as possible
    folds_groups = np.array_split(order, k)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for heldout_groups in folds_groups:
        heldout_set = set(heldout_groups.tolist())
        test_mask = np.isin(deltas, list(heldout_set))
        train_mask = ~test_mask
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]
        folds.append((train_idx, test_idx))
    return folds


def loo_by_delta(deltas: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """
    Outer LOO over unique deltas.

    Returns list of (train_idx, test_idx, heldout_delta) tuples.
    """
    deltas = np.asarray(deltas).ravel()
    unique = np.unique(deltas)
    folds = []
    for d in unique:
        test_mask = deltas == d
        train_idx = np.where(~test_mask)[0]
        test_idx = np.where(test_mask)[0]
        folds.append((train_idx, test_idx, float(d)))
    return folds


# ---------------------------------------------------------------------------
# B05/B06: LOO + nested CV
# ---------------------------------------------------------------------------

@dataclass
class LOOConfig:
    alphas: tuple[float, ...] = DEFAULT_ALPHA_GRID
    inner_folds: int = 3
    seed: int = 0


@dataclass
class LOOResult:
    """Result of one outer LOO fold."""
    heldout_delta: float
    chosen_alpha: float
    inner_cv_scores: dict[float, float]
    train_idx: np.ndarray
    test_idx: np.ndarray
    y_pred_test: np.ndarray
    y_true_test: np.ndarray


def select_alpha(
    X: np.ndarray,
    y: np.ndarray,
    deltas: np.ndarray,
    alphas: Sequence[float],
    inner_folds: int = 3,
    seed: int = 0,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, dict[float, float]]:
    """
    B06: Select alpha using ONLY inner CV on the given data.

    The caller is responsible for ensuring that the outer held-out delta is
    NOT in the data passed here.

    Returns (best_alpha, scores_by_alpha).
    """
    alphas = list(alphas)
    if not alphas:
        raise LPError("alphas grid must be non-empty")

    folds = grouped_kfold_indices(deltas, k=inner_folds, seed=seed)

    scores: dict[float, float] = {}
    for alpha in alphas:
        fold_losses = []
        for train_idx, test_idx in folds:
            lp = RidgeLP(alpha=alpha)
            sw = sample_weight[train_idx] if sample_weight is not None else None
            lp.fit(X[train_idx], y[train_idx], sample_weight=sw)
            y_pred = lp.predict(X[test_idx])
            loss = compute_delta_equal_loss(
                y_pred, y[test_idx], deltas[test_idx]
            )
            fold_losses.append(loss)
        scores[alpha] = float(np.mean(fold_losses))

    # Pick lowest score; tie-break by smaller alpha (simpler model)
    best_alpha = min(alphas, key=lambda a: (scores[a], a))
    return float(best_alpha), scores


def run_loo_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    deltas: np.ndarray,
    config: LOOConfig,
) -> list[LOOResult]:
    """
    B05: Outer LOO over unique deltas, with nested inner CV for alpha selection.

    In each outer fold:
        - Held-out delta_k is excluded from train.
        - inner CV runs on the remaining 8 deltas to select alpha*.
        - The final RidgeLP is fit on all 8 deltas with alpha*.
        - Predictions are produced on delta_k.

    Returns list of LOOResult, one per outer delta.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    deltas = np.asarray(deltas, dtype=np.float64).ravel()
    if X.shape[0] != y.shape[0] or X.shape[0] != deltas.shape[0]:
        raise LPError(
            f"Shape mismatch: X={X.shape}, y={y.shape}, deltas={deltas.shape}"
        )

    folds = loo_by_delta(deltas)
    results: list[LOOResult] = []

    for train_idx, test_idx, heldout_delta in folds:
        X_tr = X[train_idx]
        y_tr = y[train_idx]
        d_tr = deltas[train_idx]

        # Nested CV inside the training fold only
        alpha_star, inner_scores = select_alpha(
            X_tr,
            y_tr,
            d_tr,
            alphas=config.alphas,
            inner_folds=config.inner_folds,
            seed=config.seed,
        )

        # Final fit on all 8 deltas with alpha*
        lp = RidgeLP(alpha=alpha_star)
        lp.fit(X_tr, y_tr)

        y_pred_test = lp.predict(X[test_idx])
        y_true_test = y[test_idx]

        results.append(
            LOOResult(
                heldout_delta=heldout_delta,
                chosen_alpha=alpha_star,
                inner_cv_scores=inner_scores,
                train_idx=train_idx,
                test_idx=test_idx,
                y_pred_test=y_pred_test,
                y_true_test=y_true_test,
            )
        )

    return results


def verify_loo_grouping(results: list[LOOResult], deltas: np.ndarray) -> None:
    """
    B05: Verify that no fold's train_idx contains the held-out delta.
    """
    deltas = np.asarray(deltas).ravel()
    for r in results:
        if r.heldout_delta in deltas[r.train_idx]:
            raise LPError(
                f"Held-out delta {r.heldout_delta} found in train_idx"
            )
        if not np.any(deltas[r.test_idx] == r.heldout_delta):
            raise LPError(
                f"Held-out delta {r.heldout_delta} not all in test_idx"
            )


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

__all__ = [
    "LPError",
    "FORBIDDEN_FEATURE_NAMES",
    "DEFAULT_ALPHA_GRID",
    "MAX_TRAINABLE_PARAMS",
    "verify_lp_features",
    "RidgeLP",
    "compute_delta_equal_loss",
    "grouped_kfold_indices",
    "loo_by_delta",
    "LOOConfig",
    "LOOResult",
    "select_alpha",
    "run_loo_nested_cv",
    "verify_loo_grouping",
]
