"""
Gate B tests — baselines.py (B08, B10, B11, B13, B14) + supporting tests.

Run with:
    python3 -m pytest exp01/tests/test_gate_b_baselines.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from baselines import (  # noqa: E402
    BaselineError,
    DEFAULT_NNZ_ALPHA,
    SYMMETRY_FEATURES,
    compute_symmetry_features,
    compute_zz_raw_features,
    extrapolation_diagnostics,
    fit_symmetry_baseline,
    run_symmetry_baseline_loo,
    run_zz_baseline_loo,
    verify_extrapolation_metadata,
    verify_symmetry_tensor_shape,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_shots(M: int, N: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=(M, N))


def _make_snapshots_by_delta(
    deltas: list[float],
    M: int = 50,
    N: int = 12,
    seed: int = 0,
) -> dict[float, np.ndarray]:
    return {
        d: _make_shots(M, N, seed=seed + int(d * 100))
        for d in deltas
    }


# ============================================================================
# B08 — ZZ raw features
# ============================================================================

def test_b08_zz_raw_shape() -> None:
    """B08: output shape is (M, N-1)."""
    shots = _make_shots(M=50, N=12)
    zz = compute_zz_raw_features(shots)
    assert zz.shape == (50, 11)
    assert zz.dtype == np.float64


def test_b08_zz_raw_values_correct() -> None:
    """B08: zz[i, j] = shots[i, j] * shots[i, j+1]."""
    shots = np.array([[-1, 1, -1, 1, 1]], dtype=np.int8)
    zz = compute_zz_raw_features(shots)
    expected = np.array([[-1, -1, -1, 1]], dtype=np.float64)
    assert np.allclose(zz, expected)


def test_b08_zz_raw_sizes_12_16_20() -> None:
    """B08: for admitted N values, output is (M, N-1)."""
    for N in (12, 16, 20):
        shots = _make_shots(M=30, N=N)
        zz = compute_zz_raw_features(shots)
        assert zz.shape == (30, N - 1)


def test_b08_zz_raw_wrong_dtype_raises() -> None:
    shots = np.zeros((10, 12), dtype=np.float32)
    with pytest.raises(BaselineError, match="int8"):
        compute_zz_raw_features(shots)


def test_b08_zz_raw_wrong_ndim_raises() -> None:
    shots = np.zeros(12, dtype=np.int8)
    with pytest.raises(BaselineError, match="2D"):
        compute_zz_raw_features(shots)


# ============================================================================
# B11 — Symmetry-structure baseline at Delta-level
# ============================================================================

def test_b11_symmetry_features_shape() -> None:
    """B11: features are (n_Delta, 5)."""
    deltas = [0.0, 0.5, 1.0, 1.5, 2.0]
    sb_d = _make_snapshots_by_delta(deltas, M=30, N=12)
    features, deltas_sorted = compute_symmetry_features(sb_d)
    assert features.shape == (5, 5)
    assert deltas_sorted == deltas


def test_b11_symmetry_features_schema() -> None:
    """B11: features order matches SYMMETRY_FEATURES."""
    assert SYMMETRY_FEATURES == (
        "uniform_z2",
        "staggered_z2",
        "S0",
        "S_pi",
        "translation_breaking",
    )


def test_b11_symmetry_features_ideal_ferromagnetic() -> None:
    """B11: all-up state → uniform_z2 ≈ 1, staggered_z2 ≈ 0."""
    shots = np.ones((20, 12), dtype=np.int8)  # all +1
    sb_d = {0.5: shots}
    features, _ = compute_symmetry_features(sb_d)
    uniform_z2, staggered_z2, S0, S_pi, tb = features[0]
    assert uniform_z2 == pytest.approx(1.0, abs=1e-12)
    assert staggered_z2 == pytest.approx(0.0, abs=1e-12)
    assert S0 == pytest.approx(1.0, abs=1e-12)
    assert S_pi == pytest.approx(0.0, abs=1e-12)
    assert tb == pytest.approx(0.0, abs=1e-12)


def test_b11_symmetry_features_ideal_neel() -> None:
    """B11: alternating Z → staggered_z2 ≈ 1, uniform_z2 ≈ 0."""
    row = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int8)
    shots = np.tile(row, (20, 1))
    sb_d = {2.0: shots}
    features, _ = compute_symmetry_features(sb_d)
    uniform_z2, staggered_z2, S0, S_pi, tb = features[0]
    assert uniform_z2 == pytest.approx(0.0, abs=1e-12)
    assert staggered_z2 == pytest.approx(1.0, abs=1e-12)
    assert S_pi == pytest.approx(1.0, abs=1e-12)


def test_b11_symmetry_baseline_fit_predict() -> None:
    """B11: fit_symmetry_baseline returns RidgeLP that predicts."""
    deltas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    sb_d = _make_snapshots_by_delta(deltas, M=30, N=12, seed=3)
    features, _ = compute_symmetry_features(sb_d)
    targets = np.array([d * 0.1 for d in deltas])
    lp = fit_symmetry_baseline(features, targets, alpha=1.0)
    assert lp.coef_.shape == (5,)
    pred = lp.predict(features[:3])
    assert pred.shape == (3,)


def test_b11_symmetry_baseline_loo() -> None:
    """B11: LOO produces one prediction per held-out Delta."""
    deltas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    sb_d = _make_snapshots_by_delta(deltas, M=30, N=12, seed=4)
    features, _ = compute_symmetry_features(sb_d)
    targets = np.array([0.5 + d * 0.1 for d in deltas])

    result = run_symmetry_baseline_loo(features, targets, deltas, alpha=1.0)
    assert len(result["predictions_by_delta"]) == 9
    assert len(result["errors"]) == 9
    for d in deltas:
        assert float(d) in result["predictions_by_delta"]


# ============================================================================
# B13 — Symmetry tensor shape & diversity
# ============================================================================

def test_b13_verify_symmetry_tensor_shape_passes() -> None:
    """B13: correct shape and diversity passes."""
    deltas = [0.0, 0.5, 1.0, 1.5, 2.0]
    sb_d = _make_snapshots_by_delta(deltas, M=30, N=12, seed=5)
    features, _ = compute_symmetry_features(sb_d)
    verify_symmetry_tensor_shape(features, n_deltas=5)  # no raise


def test_b13_verify_symmetry_tensor_shape_wrong_columns() -> None:
    """B13: 4 columns → raises."""
    features = np.random.default_rng(0).normal(size=(5, 4))
    with pytest.raises(BaselineError, match="5 columns"):
        verify_symmetry_tensor_shape(features, n_deltas=5)


def test_b13_verify_symmetry_tensor_shape_wrong_rows() -> None:
    """B13: wrong row count → raises."""
    features = np.random.default_rng(0).normal(size=(7, 5))
    with pytest.raises(BaselineError, match="5 rows"):
        verify_symmetry_tensor_shape(features, n_deltas=5)


def test_b13_verify_symmetry_tensor_shape_constant_rows() -> None:
    """B13: constant features across Deltas → diversity fails."""
    features = np.ones((5, 5))
    with pytest.raises(BaselineError, match="constant across Deltas"):
        verify_symmetry_tensor_shape(features, n_deltas=5)


# ============================================================================
# B10 — Extrapolation baselines refit on 9 grid
# ============================================================================

def test_b10_extrapolation_diagnostics_refits_on_9() -> None:
    """B10: extrapolation refits on 9 grid and predicts at {2.25, 2.5}."""
    rng = np.random.default_rng(6)
    X_9 = rng.normal(size=(9, 5))
    y_9 = 0.5 + 0.1 * np.arange(9)
    X_extrap = rng.normal(size=(2, 5))
    meta = extrapolation_diagnostics(
        X_9, y_9, X_extrap, deltas_extrap=[2.25, 2.5], alpha=1.0
    )
    assert meta["refit_confirmed"] is True
    assert meta["n_deltas_fit"] == 9
    assert 2.25 in meta["extrap_predictions"]
    assert 2.5 in meta["extrap_predictions"]
    assert meta["refit_grid"] == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]


def test_b10_extrapolation_diagnostics_wrong_grid_raises() -> None:
    """B10: 8-row grid raises."""
    X_8 = np.zeros((8, 5))
    y_8 = np.zeros(8)
    X_extrap = np.zeros((2, 5))
    with pytest.raises(BaselineError, match="9 grid"):
        extrapolation_diagnostics(X_8, y_8, X_extrap, [2.25, 2.5])


# ============================================================================
# B14 — Extrapolation metadata
# ============================================================================

def test_b14_verify_metadata_passes() -> None:
    """B14: complete metadata passes."""
    meta = {
        "refit_grid": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
        "refit_confirmed": True,
        "extrap_predictions": {2.25: 0.7, 2.5: 0.75},
        "n_deltas_fit": 9,
    }
    verify_extrapolation_metadata(meta)  # no raise


def test_b14_verify_metadata_missing_grid_raises() -> None:
    meta = {
        "refit_confirmed": True,
        "extrap_predictions": {},
        "n_deltas_fit": 9,
    }
    with pytest.raises(BaselineError, match="refit_grid missing"):
        verify_extrapolation_metadata(meta)


def test_b14_verify_metadata_wrong_grid_raises() -> None:
    meta = {
        "refit_grid": [0.0, 0.5, 1.0],  # wrong: only 3 values
        "refit_confirmed": True,
        "extrap_predictions": {},
        "n_deltas_fit": 9,
    }
    with pytest.raises(BaselineError, match="refit_grid mismatch"):
        verify_extrapolation_metadata(meta)


def test_b14_verify_metadata_not_confirmed_raises() -> None:
    meta = {
        "refit_grid": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
        "refit_confirmed": False,
        "extrap_predictions": {},
        "n_deltas_fit": 9,
    }
    with pytest.raises(BaselineError, match="refit_confirmed"):
        verify_extrapolation_metadata(meta)


# ============================================================================
# Supporting: ZZ raw baseline LOO
# ============================================================================

def test_zz_baseline_loo_smoke() -> None:
    """ZZ raw LOO runs and returns per-delta predictions."""
    M_per_d = 10
    N = 12
    deltas = [0.0, 0.5, 1.0, 1.5, 2.0]
    shots_list = [_make_shots(M_per_d, N, seed=i) for i in range(len(deltas))]
    shots_all = np.vstack(shots_list)
    zz = compute_zz_raw_features(shots_all)
    deltas_by_snap = np.concatenate([
        np.full(M_per_d, d) for d in deltas
    ])
    y_by_snap = np.concatenate([
        np.full(M_per_d, d * 0.1 + 0.2) for d in deltas
    ])

    result = run_zz_baseline_loo(
        zz, y_by_snap, deltas_by_snap,
        alphas=(0.1, 1.0), seed=0,
    )
    assert len(result["predictions_by_delta"]) == 5
    assert len(result["errors"]) == 5
