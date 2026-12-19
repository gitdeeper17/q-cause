"""Tests for MSE Ridge probe (EXP-02)."""

import numpy as np
import pytest

from exp02.src.mse_probe import (
    DEFAULT_ALPHA_GRID,
    RidgeMSEProbe,
    compute_mse,
    select_alpha_loo,
    evaluate_mse_by_config,
)


def test_compute_mse_basic():
    y = 1.0
    preds = np.array([1.0, 1.0, 1.0])
    assert compute_mse(y, preds) == 0.0


def test_compute_mse_with_residuals():
    y = 1.0
    preds = np.array([0.0, 1.0, 2.0])
    assert np.isclose(compute_mse(y, preds), 2.0 / 3.0)


def test_compute_mse_rejects_empty():
    with pytest.raises(ValueError):
        compute_mse(1.0, np.array([]))


def test_compute_mse_rejects_2d():
    with pytest.raises(ValueError):
        compute_mse(1.0, np.zeros((2, 2)))


def test_ridge_fit_predict_basic():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = X @ np.array([1.0, 2.0, -1.0]) + 0.5
    probe = RidgeMSEProbe(alpha=1e-6).fit(X, y)
    preds = probe.predict(X)
    assert np.allclose(preds, y, atol=1e-3)


def test_ridge_alpha_regularization_effect():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = X @ np.array([1.0, 0.5, 0.0, -0.5, -1.0]) + rng.normal(scale=0.1, size=200)
    p1 = RidgeMSEProbe(alpha=0.001).fit(X, y)
    p2 = RidgeMSEProbe(alpha=100.0).fit(X, y)
    assert np.linalg.norm(p1.coef_) > np.linalg.norm(p2.coef_)


def test_ridge_requires_fit():
    probe = RidgeMSEProbe(alpha=1.0)
    with pytest.raises(RuntimeError):
        probe.predict(np.zeros((1, 2)))


def test_select_alpha_loo_picks_best():
    rng = np.random.default_rng(1)
    n_configs = 4
    n_snapshots_per_config = 50
    d = 5

    phi = rng.normal(size=(n_configs * n_snapshots_per_config, d))
    config_ids = np.repeat(np.arange(n_configs), n_snapshots_per_config)
    y_per_snapshot = phi @ rng.normal(size=d) + rng.normal(
        scale=0.01, size=len(phi)
    )

    best_alpha, scores = select_alpha_loo(phi, y_per_snapshot, config_ids)
    assert best_alpha in DEFAULT_ALPHA_GRID
    assert all(s >= 0 for s in scores.values())
    assert scores[best_alpha] == min(scores.values())


def test_select_alpha_loo_config_level():
    rng = np.random.default_rng(2)
    n_configs = 3
    n_snapshots = 20
    d = 4

    phi = rng.normal(size=(n_configs * n_snapshots, d))
    config_ids = np.repeat(np.arange(n_configs), n_snapshots)
    y_per_snapshot = phi @ np.ones(d) + rng.normal(scale=0.01, size=len(phi))

    best_alpha, scores = select_alpha_loo(phi, y_per_snapshot, config_ids)
    assert best_alpha in DEFAULT_ALPHA_GRID


def test_select_alpha_loo_needs_two_configs():
    rng = np.random.default_rng(3)
    phi = rng.normal(size=(20, 4))
    y_per_snapshot = rng.normal(size=20)
    config_ids = np.zeros(20, dtype=int)
    with pytest.raises(ValueError):
        select_alpha_loo(phi, y_per_snapshot, config_ids)


def test_evaluate_mse_by_config_basic():
    """evaluate_mse_by_config with disjoint train/eval sets."""
    rng = np.random.default_rng(4)
    n_train_configs = 3
    n_eval_configs = 2
    n_snapshots = 50
    d = 4

    # Train set
    phi_train = rng.normal(size=(n_train_configs * n_snapshots, d))
    config_ids_train = np.repeat(np.arange(n_train_configs), n_snapshots)
    y_per_config_train = np.array([0.5, 1.0, 1.5])
    for cid in range(n_train_configs):
        mask = config_ids_train == cid
        phi_train[mask, 0] += y_per_config_train[cid] * 10.0
    phi_train[:, 1:] = 0.0
    y_train = np.repeat(y_per_config_train, n_snapshots)

    # Eval set (disjoint configs: 100, 101)
    phi_eval = rng.normal(size=(n_eval_configs * n_snapshots, d))
    config_ids_eval = np.repeat([100, 101], n_snapshots)
    y_per_config_eval = np.array([0.7, 1.3])
    for i, cid in enumerate([100, 101]):
        mask = config_ids_eval == cid
        phi_eval[mask, 0] += y_per_config_eval[i] * 10.0
    phi_eval[:, 1:] = 0.0
    y_eval = np.repeat(y_per_config_eval, n_snapshots)

    results = evaluate_mse_by_config(
        phi_train, y_train, config_ids_train,
        phi_eval, y_eval, config_ids_eval,
        alpha=0.01,
    )

    assert len(results) == n_eval_configs
    for cid in [100, 101]:
        assert cid in results
        assert results[cid] >= 0
        # Since train and eval follow the same relationship (y = phi[:,0]/10),
        # Ridge should recover it and MSE should be small.
        assert results[cid] < 0.01


def test_evaluate_mse_by_config_disjoint_required():
    """Overlap between train and eval configurations must raise ValueError."""
    rng = np.random.default_rng(5)
    phi = rng.normal(size=(100, 4))
    config_ids = np.repeat([0, 1], 50)
    y = rng.normal(size=100)

    with pytest.raises(ValueError, match="overlap|both"):
        evaluate_mse_by_config(
            phi, y, config_ids,
            phi, y, config_ids,
            alpha=0.01,
        )


def test_evaluate_mse_by_config_partial_overlap_raises():
    """Even partial overlap must raise ValueError."""
    rng = np.random.default_rng(6)
    phi_train = rng.normal(size=(100, 4))
    config_ids_train = np.repeat([0, 1], 50)
    y_train = rng.normal(size=100)

    phi_eval = rng.normal(size=(100, 4))
    config_ids_eval = np.repeat([1, 2], 50)  # config 1 is shared
    y_eval = rng.normal(size=100)

    with pytest.raises(ValueError, match="overlap|both"):
        evaluate_mse_by_config(
            phi_train, y_train, config_ids_train,
            phi_eval, y_eval, config_ids_eval,
            alpha=0.01,
        )


def test_evaluate_mse_by_config_no_leakage():
    """Ridge must be trained on train set only, evaluated on eval set only."""
    rng = np.random.default_rng(7)
    n_snapshots = 30

    # Train: y = phi[:, 0] * 10
    phi_train = rng.normal(size=(3 * n_snapshots, 4))
    config_ids_train = np.repeat([0, 1, 2], n_snapshots)
    y_train = np.zeros(3 * n_snapshots)
    for cid in range(3):
        mask = config_ids_train == cid
        y_val = 1.0 + cid  # 1, 2, 3
        phi_train[mask, 0] = y_val / 10.0
        y_train[mask] = y_val
    phi_train[:, 1:] = 0.0

    # Eval: same relationship (y = phi[:, 0] * 10), new configs
    phi_eval = rng.normal(size=(2 * n_snapshots, 4))
    config_ids_eval = np.repeat([10, 11], n_snapshots)
    y_eval = np.zeros(2 * n_snapshots)
    for i, cid in enumerate([10, 11]):
        mask = config_ids_eval == cid
        y_val = 4.0 + i  # 4, 5
        phi_eval[mask, 0] = y_val / 10.0
        y_eval[mask] = y_val
    phi_eval[:, 1:] = 0.0

    results = evaluate_mse_by_config(
        phi_train, y_train, config_ids_train,
        phi_eval, y_eval, config_ids_eval,
        alpha=0.01,
    )

    # If no leakage: Ridge fitted on train relationship (y = 10 * phi[:, 0])
    # should predict eval correctly (y = 10 * phi[:, 0])
    assert len(results) == 2
    for cid in [10, 11]:
        assert results[cid] < 0.01


def test_evaluate_mse_by_config_returns_dict():
    rng = np.random.default_rng(8)
    phi_train = rng.normal(size=(60, 4))
    config_ids_train = np.repeat([0, 1, 2], 20)
    y_per_config_train = np.array([0.3, 0.7, 1.1])
    y_train = np.repeat(y_per_config_train, 20)

    phi_eval = rng.normal(size=(40, 4))
    config_ids_eval = np.repeat([10, 11], 20)
    y_per_config_eval = np.array([0.5, 0.9])
    y_eval = np.repeat(y_per_config_eval, 20)

    results = evaluate_mse_by_config(
        phi_train, y_train, config_ids_train,
        phi_eval, y_eval, config_ids_eval,
        alpha=1.0,
    )
    assert isinstance(results, dict)
    assert all(isinstance(k, int) for k in results)
    assert set(results.keys()) == {10, 11}


def test_default_alpha_grid():
    expected = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
    assert DEFAULT_ALPHA_GRID == expected
