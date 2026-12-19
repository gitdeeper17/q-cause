"""
Gate B tests — linear_probe.py (B02, B04, B05, B06) + supporting tests.

Run with:
    python3 -m pytest exp01/tests/test_gate_b_linear_probe.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from linear_probe import (  # noqa: E402
    DEFAULT_ALPHA_GRID,
    FORBIDDEN_FEATURE_NAMES,
    LPError,
    LOOConfig,
    MAX_TRAINABLE_PARAMS,
    RidgeLP,
    compute_delta_equal_loss,
    grouped_kfold_indices,
    loo_by_delta,
    run_loo_nested_cv,
    select_alpha,
    verify_loo_grouping,
    verify_lp_features,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_data(
    n_deltas: int = 9,
    n_shots_per_delta: int = 50,
    n_features: int = 4,
    noise: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic data: X (features), y (target), deltas (group)."""
    rng = np.random.default_rng(seed)
    deltas_unique = np.linspace(0.0, 2.0, n_deltas)

    X_list = []
    y_list = []
    d_list = []
    for d in deltas_unique:
        X_d = rng.normal(size=(n_shots_per_delta, n_features))
        # y is a linear function of X + delta-dependent scalar
        y_d = X_d @ np.array([1.0, 0.5, -0.3, 0.2][:n_features]) + d
        y_d += rng.normal(scale=noise, size=n_shots_per_delta)
        X_list.append(X_d)
        y_list.append(y_d)
        d_list.append(np.full(n_shots_per_delta, d))
    return (
        np.vstack(X_list),
        np.concatenate(y_list),
        np.concatenate(d_list),
    )


# ============================================================================
# B02 — LP rejects non-phi features
# ============================================================================

def test_b02_verify_lp_features_rejects_forbidden_names() -> None:
    """B02: any forbidden column name raises LPError."""
    for name in ("delta", "group_param", "maf2_ref_selected",
                 "maf2_shot_est", "y_Delta"):
        X = {name: np.zeros(10), "phi_0": np.ones(10), "phi_1": np.ones(10)}
        with pytest.raises(LPError, match="Forbidden"):
            verify_lp_features(X)


def test_b02_verify_lp_features_accepts_valid_dict() -> None:
    """B02: valid dict of phi features passes."""
    X = {"phi_0": np.zeros(10), "phi_1": np.ones(10)}
    verify_lp_features(X, expected_dim=2)  # no raise


def test_b02_verify_lp_features_expected_dim_check() -> None:
    """B02: expected_dim mismatch raises."""
    X = np.zeros((10, 3))
    with pytest.raises(LPError, match="Expected 4"):
        verify_lp_features(X, expected_dim=4)


def test_b02_verify_lp_features_dataframe_like() -> None:
    """B02: DataFrame-like object (has .columns) is checked by name."""
    class FakeDF:
        def __init__(self):
            self.columns = ["phi_0", "delta"]
            self.shape = (10, 2)
    with pytest.raises(LPError, match="Forbidden"):
        verify_lp_features(FakeDF())


def test_b02_verify_lp_features_rejects_nonshape() -> None:
    """B02: X without .shape is rejected."""
    with pytest.raises(LPError, match="Unsupported"):
        verify_lp_features([1, 2, 3])  # list has no .shape


# ============================================================================
# B04 — Equal-Delta loss
# ============================================================================

def test_b04_equal_delta_loss_unweighted() -> None:
    """
    B04: Loss is unweighted mean of per-Delta MSEs.

    Construct data where Delta A has small MSE and Delta B has large MSE.
    Weighted mean (by shot count) would be dominated by A (if A has more shots).
    Unweighted mean gives equal weight to A and B.
    """
    # Delta A: 100 shots, perfect predictions (MSE = 0)
    # Delta B: 10 shots, all predictions off by 1 (MSE = 1)
    y_pred = np.array([0.0] * 100 + [1.0] * 10)
    y_true = np.array([0.0] * 100 + [0.0] * 10)
    deltas = np.array([0.5] * 100 + [1.5] * 10)

    loss = compute_delta_equal_loss(y_pred, y_true, deltas)
    # Unweighted per-Delta mean: (0 + 1)/2 = 0.5
    # Weighted (by count): (100*0 + 10*1)/110 ≈ 0.0909
    assert loss == pytest.approx(0.5, abs=1e-12)
    assert loss != pytest.approx(0.0909, abs=1e-3)


def test_b04_loss_independent_of_shot_counts() -> None:
    """
    B04: Doubling the shots of one Delta (with same MSE) does NOT change loss.
    """
    y_pred = np.array([0.5, 0.5, 0.5, 0.5,  1.0, 1.0])
    y_true = np.array([0.0, 0.0, 0.0, 0.0,  0.0, 0.0])
    deltas = np.array([0.0, 0.0, 0.0, 0.0,  1.0, 1.0])
    loss1 = compute_delta_equal_loss(y_pred, y_true, deltas)

    # Now duplicate Delta 0: same MSE, more shots
    y_pred2 = np.array([0.5] * 8 + [1.0, 1.0])
    y_true2 = np.array([0.0] * 8 + [0.0, 0.0])
    deltas2 = np.array([0.0] * 8 + [1.0, 1.0])
    loss2 = compute_delta_equal_loss(y_pred2, y_true2, deltas2)

    assert loss1 == pytest.approx(loss2, abs=1e-12)


def test_b04_sample_weight_in_fit() -> None:
    """B04: sample_weight can make two Deltas equal regardless of shot count."""
    # Delta A: 100 shots, residual 0
    # Delta B: 10 shots, residual 1
    # We want fit() to weight Deltas equally, so each Delta contributes
    # proportionally: weight = 1/n_per_delta
    X = np.zeros((110, 1))
    y = np.array([0.0] * 100 + [1.0] * 10)
    deltas = np.array([0.5] * 100 + [1.5] * 10)

    # Per-shot weight: 1/count for each Delta
    w = np.zeros(110)
    w[deltas == 0.5] = 1.0 / 100
    w[deltas == 1.5] = 1.0 / 10

    # With equal weights per Delta, intercept = (0 + 1) / 2 = 0.5
    lp = RidgeLP(alpha=1e-6)  # tiny alpha so coef ~ 0
    lp.fit(X, y, sample_weight=w)
    assert lp.predict(np.zeros((1, 1)))[0] == pytest.approx(0.5, abs=1e-3)


# ============================================================================
# B05 — LOO + nested CV grouping
# ============================================================================

def test_b05_loo_returns_9_folds() -> None:
    """B05: LOO over 9 deltas yields 9 folds."""
    X, y, deltas = _make_data(n_deltas=9, n_shots_per_delta=10)
    folds = loo_by_delta(deltas)
    assert len(folds) == 9
    for train_idx, test_idx, heldout in folds:
        # Heldout delta only in test, never in train
        assert heldout not in deltas[train_idx]
        assert np.all(deltas[test_idx] == heldout)


def test_b05_grouped_kfold_no_leakage() -> None:
    """B05: grouped k-fold ensures no delta overlaps train/test."""
    deltas = np.array([0.0] * 10 + [0.5] * 10 + [1.0] * 10 + [1.5] * 10)
    folds = grouped_kfold_indices(deltas, k=3, seed=0)
    assert len(folds) == 3
    for train_idx, test_idx in folds:
        train_deltas = set(deltas[train_idx].tolist())
        test_deltas = set(deltas[test_idx].tolist())
        assert train_deltas.isdisjoint(test_deltas), (
            f"Delta overlap: {train_deltas & test_deltas}"
        )


def test_b05_verify_loo_grouping_passes() -> None:
    """B05: verify_loo_grouping passes on valid LOO results."""
    X, y, deltas = _make_data(n_deltas=9, n_shots_per_delta=20, seed=1)
    cfg = LOOConfig(alphas=(0.1, 1.0), inner_folds=3, seed=0)
    results = run_loo_nested_cv(X, y, deltas, cfg)
    verify_loo_grouping(results, deltas)  # should not raise


def test_b05_verify_loo_grouping_detects_leakage() -> None:
    """B05: verify_loo_grouping raises if heldout delta appears in train."""
    deltas = np.array([0.0, 0.0, 1.0, 1.0])
    # Manually craft a result where heldout=1.0 is in train_idx
    from linear_probe import LOOResult
    bad_result = LOOResult(
        heldout_delta=1.0,
        chosen_alpha=1.0,
        inner_cv_scores={1.0: 0.0},
        train_idx=np.array([0, 1, 2, 3]),  # includes delta 1.0 (leak)
        test_idx=np.array([2, 3]),
        y_pred_test=np.zeros(2),
        y_true_test=np.zeros(2),
    )
    with pytest.raises(LPError, match="Held-out delta"):
        verify_loo_grouping([bad_result], deltas)


# ============================================================================
# B06 — Hyperparameter selection inside training folds only
# ============================================================================

def test_b06_select_alpha_uses_only_given_data() -> None:
    """
    B06: select_alpha only sees the X/y/deltas passed to it.
    Held-out delta is NOT in the data; choosing alpha on this subset
    is the correct isolation.
    """
    X, y, deltas = _make_data(n_deltas=9, n_shots_per_delta=30, seed=1)
    # Exclude delta = 2.0 (the last)
    train_mask = deltas != 2.0
    X_train = X[train_mask]
    y_train = y[train_mask]
    deltas_train = deltas[train_mask]

    alpha_star, scores = select_alpha(
        X_train, y_train, deltas_train,
        alphas=(0.01, 0.1, 1.0),
        inner_folds=3,
        seed=0,
    )
    assert alpha_star in (0.01, 0.1, 1.0)
    assert set(scores.keys()) == {0.01, 0.1, 1.0}


def test_b06_alpha_choice_invariant_to_heldout() -> None:
    """
    B06 (critical): alpha choice does NOT depend on the held-out delta's values.

    Procedure:
        1. Run select_alpha on 8 deltas (excluding 2.0).
        2. Corrupt the data for delta 2.0 (add huge noise).
        3. Run select_alpha again on the same 8 deltas (2.0 still excluded).
        4. alpha_star must be identical.
    """
    X, y, deltas = _make_data(n_deltas=9, n_shots_per_delta=30, seed=1)
    train_mask = deltas != 2.0

    X1, y1, d1 = X[train_mask], y[train_mask], deltas[train_mask]
    alpha1, _ = select_alpha(X1, y1, d1, alphas=(0.1, 1.0, 10.0))

    # Corrupt delta=2.0 data
    X2 = X.copy()
    y2 = y.copy()
    y2[~train_mask] += 1e6

    # select_alpha still gets only the training data
    X2_train, y2_train, d2_train = (
        X2[train_mask], y2[train_mask], d1
    )
    alpha2, _ = select_alpha(
        X2_train, y2_train, d2_train, alphas=(0.1, 1.0, 10.0)
    )

    assert alpha1 == alpha2


def test_b06_loo_pipeline_uses_nested_cv() -> None:
    """B06: run_loo_nested_cv produces one result per outer delta."""
    X, y, deltas = _make_data(n_deltas=9, n_shots_per_delta=20, seed=2)
    cfg = LOOConfig(alphas=(0.1, 1.0), inner_folds=3, seed=0)
    results = run_loo_nested_cv(X, y, deltas, cfg)
    assert len(results) == 9
    for r in results:
        assert r.chosen_alpha in (0.1, 1.0)
        assert r.inner_cv_scores.keys() == {0.1, 1.0}


# ============================================================================
# Supporting: RidgeLP core
# ============================================================================

def test_ridge_lp_fit_predict_shapes() -> None:
    X, y, _ = _make_data(n_deltas=3, n_shots_per_delta=20, n_features=4)
    lp = RidgeLP(alpha=1.0)
    lp.fit(X, y)
    assert lp.coef_.shape == (4,)
    y_pred = lp.predict(X[:5])
    assert y_pred.shape == (5,)


def test_ridge_lp_max_trainable_params_enforced() -> None:
    """LP cannot exceed MAX_TRAINABLE_PARAMS."""
    X = np.zeros((10, MAX_TRAINABLE_PARAMS))  # exactly at limit + 1 -> fail
    y = np.zeros(10)
    lp = RidgeLP(alpha=1.0)
    with pytest.raises(LPError, match="MAX_TRAINABLE_PARAMS"):
        lp.fit(X, y)


def test_ridge_lp_alpha_positive() -> None:
    with pytest.raises(LPError, match="positive"):
        RidgeLP(alpha=0.0)
    with pytest.raises(LPError, match="positive"):
        RidgeLP(alpha=-1.0)


def test_ridge_lp_rejects_bad_weights() -> None:
    X = np.ones((10, 2))
    y = np.ones(10)
    w = np.zeros(10)  # invalid: must be strictly positive
    lp = RidgeLP(alpha=1.0)
    with pytest.raises(LPError, match="strictly positive"):
        lp.fit(X, y, sample_weight=w)


def test_ridge_lp_unfitted_predict_raises() -> None:
    lp = RidgeLP(alpha=1.0)
    with pytest.raises(LPError, match="not fitted"):
        lp.predict(np.zeros((1, 4)))


def test_ridge_lp_small_alpha_approaches_ols() -> None:
    """As alpha → 0, Ridge approaches OLS (on centered data)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = X @ np.array([1.5, -0.5, 0.8]) + 0.3  # known linear relation
    lp = RidgeLP(alpha=1e-8)
    lp.fit(X, y)
    assert lp.intercept_ == pytest.approx(0.3, abs=1e-6)
    assert np.allclose(lp.coef_, [1.5, -0.5, 0.8], atol=1e-6)
