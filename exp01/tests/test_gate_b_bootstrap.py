"""
Gate B tests — bootstrap.py (B09) + supporting tests.

Run with:
    python3 -m pytest exp01/tests/test_gate_b_bootstrap.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bootstrap import (  # noqa: E402
    BootstrapError,
    BootstrapFoldResult,
    DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_fold_predictions,
    generate_bootstrap_indices,
    run_bootstrap_for_all_folds,
    save_bootstrap_indices,
    save_bootstrap_csv,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_data(n_deltas=9, shots_per_delta=20, n_features=4, seed=0):
    rng = np.random.default_rng(seed)
    deltas_unique = np.linspace(0.0, 2.0, n_deltas)
    X = []
    y = []
    d = []
    for delta in deltas_unique:
        X_d = rng.normal(size=(shots_per_delta, n_features))
        y_d = X_d @ np.array([0.5, -0.3, 0.2, 0.1][:n_features]) + delta
        X.append(X_d)
        y.append(y_d)
        d.append(np.full(shots_per_delta, delta))
    return (
        np.vstack(X),
        np.concatenate(y),
        np.concatenate(d),
    )


def _make_X_zz(n_shots: int, N: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_shots, N - 1))


# ============================================================================
# B09 — Bootstrap predictions produced with required metadata
# ============================================================================

def test_b09_bootstrap_indices_dtype_int64() -> None:
    """B09: bootstrap_idx must be int64."""
    indices = generate_bootstrap_indices(n_shots=20, B=100, seed=0)
    assert indices.dtype == np.int64
    assert indices.shape == (100, 20)


def test_b09_bootstrap_indices_deterministic() -> None:
    """B09: same seed produces identical indices."""
    idx1 = generate_bootstrap_indices(n_shots=20, B=50, seed=42)
    idx2 = generate_bootstrap_indices(n_shots=20, B=50, seed=42)
    assert np.array_equal(idx1, idx2)


def test_b09_bootstrap_indices_indices_in_range() -> None:
    """B09: all indices within [0, n_shots-1]."""
    indices = generate_bootstrap_indices(n_shots=30, B=100, seed=1)
    assert indices.min() >= 0
    assert indices.max() < 30


def test_b09_bootstrap_fold_returns_required_fields() -> None:
    """B09: BootstrapFoldResult has all fields required by contract."""
    X_phi, y_ref, deltas = _make_data(n_deltas=9, shots_per_delta=15, seed=2)
    X_zz = _make_X_zz(X_phi.shape[0], N=12, seed=2)

    # Held out one delta (2.0)
    mask_test = deltas == 2.0
    mask_train = ~mask_test

    result = bootstrap_fold_predictions(
        X_phi_test=X_phi[mask_test],
        X_zz_test=X_zz[mask_test],
        y_test_ref=float(y_ref[mask_test].mean()),
        X_phi_train=X_phi[mask_train],
        X_zz_train=X_zz[mask_train],
        y_train_ref=y_ref[mask_train],
        deltas_train=deltas[mask_train],
        alpha_phi=1.0,
        alpha_zz=1.0,
        heldout_delta=2.0,
        B=50,
        seed=0,
    )
    assert isinstance(result, BootstrapFoldResult)
    assert result.B == 50
    assert result.heldout_delta == 2.0
    assert result.bootstrap_indices.shape == (50, 15)
    assert result.bootstrap_indices.dtype == np.int64
    assert "phi" in result.predictions_by_model
    assert "zz_raw" in result.predictions_by_model
    assert result.predictions_by_model["phi"].shape == (50,)
    assert result.model_fit_attempted is True
    assert result.n_training_samples > 0


def test_b09_model_fit_attempted_marker() -> None:
    """B09 strengthened: producer sets model_fit_attempted=True (actual retrain)."""
    X_phi, y_ref, deltas = _make_data(n_deltas=5, shots_per_delta=10, seed=3)
    X_zz = _make_X_zz(X_phi.shape[0], N=12, seed=3)

    mask_test = deltas == 1.5
    mask_train = ~mask_test

    result = bootstrap_fold_predictions(
        X_phi_test=X_phi[mask_test],
        X_zz_test=X_zz[mask_test],
        y_test_ref=float(y_ref[mask_test].mean()),
        X_phi_train=X_phi[mask_train],
        X_zz_train=X_zz[mask_train],
        y_train_ref=y_ref[mask_train],
        deltas_train=deltas[mask_train],
        alpha_phi=1.0,
        alpha_zz=1.0,
        heldout_delta=1.5,
        B=20,
        seed=0,
    )
    assert result.model_fit_attempted is True


def test_b09_run_bootstrap_for_all_folds() -> None:
    """B09: orchestrator produces one result per outer delta."""
    X_phi, y_ref, deltas = _make_data(n_deltas=5, shots_per_delta=10, seed=4)
    X_zz = _make_X_zz(X_phi.shape[0], N=12, seed=4)

    unique_deltas = np.unique(deltas)
    alphas_by_fold = {float(d): (1.0, 1.0) for d in unique_deltas}

    results = run_bootstrap_for_all_folds(
        X_phi, X_zz, y_ref, deltas,
        alphas_by_fold=alphas_by_fold,
        B=30,
        seed=0,
    )
    assert len(results) == 5
    for r in results:
        assert r.B == 30
        assert r.model_fit_attempted is True
        assert len(r.predictions_by_model["phi"]) == 30


def test_b09_save_indices_roundtrip(tmp_path: Path) -> None:
    """B09: save_bootstrap_indices writes a valid .npz."""
    X_phi, y_ref, deltas = _make_data(n_deltas=3, shots_per_delta=10, seed=5)
    X_zz = _make_X_zz(X_phi.shape[0], N=12, seed=5)

    mask_test = deltas == 1.0
    mask_train = ~mask_test

    result = bootstrap_fold_predictions(
        X_phi_test=X_phi[mask_test],
        X_zz_test=X_zz[mask_test],
        y_test_ref=float(y_ref[mask_test].mean()),
        X_phi_train=X_phi[mask_train],
        X_zz_train=X_zz[mask_train],
        y_train_ref=y_ref[mask_train],
        deltas_train=deltas[mask_train],
        alpha_phi=1.0,
        alpha_zz=1.0,
        heldout_delta=1.0,
        B=20,
        seed=0,
    )

    npz_path = tmp_path / "indices.npz"
    save_bootstrap_indices([result], npz_path)
    assert npz_path.exists()

    loaded = np.load(npz_path)
    assert "delta_1.00" in loaded.files
    assert np.array_equal(loaded["delta_1.00"], result.bootstrap_indices)


def test_b09_save_csv_schema(tmp_path: Path) -> None:
    """B09: save_bootstrap_csv writes required columns.

    Note: parquet was the original plan; CSV is used because
    pyarrow/fastparquet cannot be built on Termux/Android.
    """
    pytest.importorskip("pandas")

    X_phi, y_ref, deltas = _make_data(n_deltas=3, shots_per_delta=10, seed=6)
    X_zz = _make_X_zz(X_phi.shape[0], N=12, seed=6)

    mask_test = deltas == 1.0
    mask_train = ~mask_test

    result = bootstrap_fold_predictions(
        X_phi_test=X_phi[mask_test],
        X_zz_test=X_zz[mask_test],
        y_test_ref=float(y_ref[mask_test].mean()),
        X_phi_train=X_phi[mask_train],
        X_zz_train=X_zz[mask_train],
        y_train_ref=y_ref[mask_train],
        deltas_train=deltas[mask_train],
        alpha_phi=1.0,
        alpha_zz=1.0,
        heldout_delta=1.0,
        B=10,
        seed=0,
    )

    csv_path = tmp_path / "preds.csv"
    save_bootstrap_csv(
        [result], arm="primary_raw", N=12,
        y_ref_by_delta={1.0: float(y_ref[mask_test].mean())},
        path=csv_path,
    )
    assert csv_path.exists()

    import pandas as pd
    df = pd.read_csv(csv_path)
    required_cols = {
        "arm", "N", "delta", "model", "bootstrap_iteration",
        "bootstrap_seed", "maf2_pred", "maf2_ref_selected",
        "n_training_samples", "model_fit_attempted",
    }
    assert required_cols.issubset(set(df.columns))
    assert len(df) == 2 * 10  # 2 models × 10 reps
    assert df["model_fit_attempted"].all()
    assert df["bootstrap_iteration"].nunique() == 10


# ============================================================================
# Supporting: paired nature
# ============================================================================

def test_paired_indices_same_across_models() -> None:
    """B09 supporting: same bootstrap_idx applied to phi and zz_raw."""
    X_phi, y_ref, deltas = _make_data(n_deltas=3, shots_per_delta=10, seed=7)
    X_zz = _make_X_zz(X_phi.shape[0], N=12, seed=7)

    mask_test = deltas == 1.0
    mask_train = ~mask_test

    result = bootstrap_fold_predictions(
        X_phi_test=X_phi[mask_test],
        X_zz_test=X_zz[mask_test],
        y_test_ref=float(y_ref[mask_test].mean()),
        X_phi_train=X_phi[mask_train],
        X_zz_train=X_zz[mask_train],
        y_train_ref=y_ref[mask_train],
        deltas_train=deltas[mask_train],
        alpha_phi=1.0,
        alpha_zz=1.0,
        heldout_delta=1.0,
        B=15,
        seed=0,
    )
    # bootstrap_indices is one array, shared across models
    assert result.bootstrap_indices.shape == (15, 10)
    assert result.bootstrap_indices.dtype == np.int64


def test_generate_indices_invalid_n_shots_raises() -> None:
    with pytest.raises(BootstrapError, match="positive"):
        generate_bootstrap_indices(n_shots=0, B=10, seed=0)


def test_generate_indices_invalid_B_raises() -> None:
    with pytest.raises(BootstrapError, match="positive"):
        generate_bootstrap_indices(n_shots=10, B=0, seed=0)
