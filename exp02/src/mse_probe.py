"""Ridge MSE probe for EXP-02.

Frozen decisions (from exp02_locked.yaml):
- Target: y = M_AF² (scalar per configuration, from ED)
- Metric: MSE per configuration
  MSE_m = (1/S) Σ_i (y_m - ŷ_{m,i})²
- alpha_grid: [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
- α selection: LOO-CV on ridge_development_pool (configurations),
  using MSE as criterion. Held-out configurations are excluded.
- LOO folds are at the CONFIGURATION level, not snapshot level.

Design decisions:
- `evaluate_mse_by_config()` accepts TWO separate sets:
  (phi_train, y_train, config_ids_train) and (phi_eval, y_eval, config_ids_eval).
- It trains Ridge on the training set only and evaluates MSE per
  configuration in the eval set only.
- It raises ValueError if any configuration appears in both sets.
- It does NOT create new splits — it respects the EXP-02 splits
  (from exp02_locked.yaml / splits_table_v0.4.md).
"""

import numpy as np

__all__ = [
    "DEFAULT_ALPHA_GRID",
    "RidgeMSEProbe",
    "compute_mse",
    "select_alpha_loo",
    "evaluate_mse_by_config",
]

DEFAULT_ALPHA_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def compute_mse(y_true: float, y_pred: np.ndarray) -> float:
    """Compute MSE for a single configuration.

    Parameters
    ----------
    y_true : float
        Reference target value y_m (scalar).
    y_pred : np.ndarray
        Predictions for each snapshot in the configuration, shape (S,).

    Returns
    -------
    float
        MSE_m = (1/S) Σ_i (y_m - ŷ_{m,i})².
    """
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_pred.ndim != 1:
        raise ValueError(f"y_pred must be 1D, got shape {y_pred.shape}")
    if y_pred.size == 0:
        raise ValueError("y_pred must be non-empty")
    residuals = y_true - y_pred
    return float(np.mean(residuals ** 2))


class RidgeMSEProbe:
    """Ridge regression probe for MSE-based evaluation.

    Closed-form Ridge (no scikit-learn dependency).
    """

    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeMSEProbe":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError(
                f"y must be 1D with shape ({X.shape[0]},), got {y.shape}"
            )

        x_mean = X.mean(axis=0)
        y_mean = y.mean()
        Xc = X - x_mean
        yc = y - y_mean

        n_features = X.shape[1]
        A = Xc.T @ Xc + self.alpha * np.eye(n_features)
        b = Xc.T @ yc
        self.coef_ = np.linalg.solve(A, b)
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Probe not fitted yet")
        X = np.asarray(X, dtype=np.float64)
        return X @ self.coef_ + self.intercept_


def select_alpha_loo(
    phi: np.ndarray,
    y_per_snapshot: np.ndarray,
    config_ids: np.ndarray,
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
) -> tuple[float, dict[float, float]]:
    """Select Ridge α via LOO-CV at the CONFIGURATION level.

    The LOO folds are at the configuration level, not snapshot level.
    """
    phi = np.asarray(phi, dtype=np.float64)
    y_per_snapshot = np.asarray(y_per_snapshot, dtype=np.float64)
    config_ids = np.asarray(config_ids)

    unique_configs = np.unique(config_ids)
    if unique_configs.size < 2:
        raise ValueError(
            f"Need at least 2 configurations for LOO-CV, got {unique_configs.size}"
        )

    scores: dict[float, float] = {}

    for alpha in alpha_grid:
        fold_mses = []
        for held in unique_configs:
            train_mask = config_ids != held
            test_mask = config_ids == held

            X_tr = phi[train_mask]
            y_tr = y_per_snapshot[train_mask]
            X_te = phi[test_mask]
            y_te = y_per_snapshot[test_mask]

            probe = RidgeMSEProbe(alpha=alpha).fit(X_tr, y_tr)
            preds = probe.predict(X_te)

            y_scalar = float(y_te[0])
            mse = compute_mse(y_scalar, preds)
            fold_mses.append(mse)

        scores[alpha] = float(np.mean(fold_mses))

    best_alpha = min(scores, key=lambda a: scores[a])
    return best_alpha, scores


def evaluate_mse_by_config(
    phi_train: np.ndarray,
    y_train: np.ndarray,
    config_ids_train: np.ndarray,
    phi_eval: np.ndarray,
    y_eval: np.ndarray,
    config_ids_eval: np.ndarray,
    alpha: float,
) -> dict[int, float]:
    """Evaluate MSE per configuration on a separate evaluation set.

    Parameters
    ----------
    phi_train : np.ndarray
        Features for training, shape (n_train, d).
    y_train : np.ndarray
        Target values for training, shape (n_train,).
    config_ids_train : np.ndarray
        Configuration ids for training snapshots, shape (n_train,).
    phi_eval : np.ndarray
        Features for evaluation, shape (n_eval, d).
    y_eval : np.ndarray
        Target values for evaluation, shape (n_eval,).
    config_ids_eval : np.ndarray
        Configuration ids for evaluation snapshots, shape (n_eval,).
    alpha : float
        Ridge regularization strength.

    Returns
    -------
    dict[int, float]
        MSE per configuration in the evaluation set.

    Raises
    ------
    ValueError
        If any configuration appears in both training and evaluation sets.
    """
    phi_train = np.asarray(phi_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    config_ids_train = np.asarray(config_ids_train)

    phi_eval = np.asarray(phi_eval, dtype=np.float64)
    y_eval = np.asarray(y_eval, dtype=np.float64)
    config_ids_eval = np.asarray(config_ids_eval)

    # 1. Check no configuration overlap between train and eval sets
    train_configs = set(np.unique(config_ids_train).tolist())
    eval_configs = set(np.unique(config_ids_eval).tolist())
    overlap = train_configs & eval_configs
    if overlap:
        raise ValueError(
            f"Configuration(s) appear in both train and eval sets: {sorted(overlap)}. "
            f"Training and evaluation configurations must be disjoint."
        )

    # 2. Fit Ridge on training set only
    probe = RidgeMSEProbe(alpha=alpha).fit(phi_train, y_train)

    # 3. Predict on eval set only
    preds_eval = probe.predict(phi_eval)

    # 4. Compute MSE per configuration in eval set
    results: dict[int, float] = {}
    for cid in sorted(eval_configs):
        mask = config_ids_eval == cid
        y_scalar = float(y_eval[mask][0])
        results[int(cid)] = compute_mse(y_scalar, preds_eval[mask])

    return results
