"""
Gate C tests — analysis_helpers.py (C03, C06, C09, C10, C11, C13, C14, C15).

Run with:
    python3 -m pytest exp01/tests/test_gate_c_helpers.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from analysis_helpers import (  # noqa: E402
    AnalysisError,
    COMPARISON_FAMILY,
    CRITICAL_POINT_DELTA,
    EXPECTED_PRIMARY_DELTAS,
    LOWER_QUANTILE,
    R2_FLOOR,
    REQUIRED_PREDICTION_COLUMNS,
    STRONG_NEGATIVE_R2_CEILING,
    UPPER_QUANTILE,
    classify_outcome,
    classify_positive,
    classify_strong_negative_abs,
    classify_strong_negative_and,
    compute_primary_r2,
    compute_quantiles,
    compute_summary_metrics,
    overall_verdict,
    split_primary_diagnostic_deltas,
    verify_admitted_sizes,
    verify_bootstrap_idx_paired,
    verify_prediction_tuple_uniqueness,
)


# ============================================================================
# C03, C13 — Paired bootstrap index validation
# ============================================================================

def test_c03_paired_indices_valid() -> None:
    """C03: identical indices across models pass."""
    arr = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    df_idx = {
        "phi": arr,
        "random_phi": arr,
        "zz_raw": arr,
        "symmetry_structure": arr,
    }
    verify_bootstrap_idx_paired(df_idx)


def test_c13_value_mismatch_raises() -> None:
    """C13: value mismatch raises."""
    df_idx = {
        "phi": np.array([0, 1, 2, 3], dtype=np.int64),
        "random_phi": np.array([0, 1, 2, 4], dtype=np.int64),
    }
    with pytest.raises(AnalysisError, match="bootstrap_idx mismatch"):
        verify_bootstrap_idx_paired(df_idx)


def test_c13_length_mismatch_raises() -> None:
    """C13: length mismatch raises."""
    df_idx = {
        "phi": np.array([0, 1, 2, 3], dtype=np.int64),
        "random_phi": np.array([0, 1, 2], dtype=np.int64),
    }
    with pytest.raises(AnalysisError, match="length"):
        verify_bootstrap_idx_paired(df_idx)


# ============================================================================
# C06 — Summary metrics
# ============================================================================

def test_c06_summary_metrics_fields() -> None:
    """C06: all required metrics present and finite."""
    y_true = np.array([0.1, 0.2, 0.3, 0.4])
    y_pred = np.array([0.12, 0.18, 0.33, 0.38])
    metrics = compute_summary_metrics(y_true, y_pred)
    for k in ("sst", "mae", "rmse", "maf2_ref_range", "maf2_ref_std"):
        assert k in metrics
    for k, v in metrics.items():
        if k != "maf2_ref_range":
            assert np.isfinite(v)


def test_c06_metrics_values_correct() -> None:
    """C06: MAE/RMSE computed correctly."""
    y_true = np.array([0.0, 1.0, 2.0, 3.0])
    y_pred = np.array([0.0, 1.0, 2.0, 3.0])
    metrics = compute_summary_metrics(y_true, y_pred)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["maf2_ref_range"] == [0.0, 3.0]


# ============================================================================
# C09 — Percentile quantiles
# ============================================================================

def test_c09_compute_quantiles() -> None:
    """C09: compute_quantiles returns correct L and U."""
    arr = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    L, U = compute_quantiles(arr)
    assert L == pytest.approx(np.quantile(arr, LOWER_QUANTILE))
    assert U == pytest.approx(np.quantile(arr, UPPER_QUANTILE))


def test_c09_classify_positive_all_true() -> None:
    """C09: L_m > 0 for all + R² ≥ 0.5 → Positive."""
    L = {"random_phi": 0.1, "zz_raw": 0.1, "symmetry_structure": 0.1}
    assert classify_positive(L, r2_primary=0.6) is True


def test_c09_classify_positive_r2_too_low() -> None:
    """C09: R² below 0.5 → not Positive."""
    L = {"random_phi": 0.1, "zz_raw": 0.1, "symmetry_structure": 0.1}
    assert classify_positive(L, r2_primary=0.4) is False


def test_c09_classify_positive_one_L_negative() -> None:
    """C09: any L_m ≤ 0 → not Positive."""
    L = {"random_phi": 0.1, "zz_raw": -0.05, "symmetry_structure": 0.1}
    assert classify_positive(L, r2_primary=0.6) is False


# ============================================================================
# C10 — Strong negative AND vs absolute-R²
# ============================================================================

def test_c10_strong_negative_and_all_upper_negative() -> None:
    U = {"random_phi": -0.1, "zz_raw": -0.1, "symmetry_structure": -0.1}
    assert classify_strong_negative_and(U) is True


def test_c10_strong_negative_and_one_upper_positive() -> None:
    U = {"random_phi": -0.1, "zz_raw": 0.05, "symmetry_structure": -0.1}
    assert classify_strong_negative_and(U) is False


def test_c10_strong_negative_abs() -> None:
    assert classify_strong_negative_abs(0.20) is True
    assert classify_strong_negative_abs(0.25) is False
    assert classify_strong_negative_abs(0.30) is False


def test_c10_classify_outcome_positive() -> None:
    L = {"random_phi": 0.1, "zz_raw": 0.1, "symmetry_structure": 0.1}
    U = {"random_phi": 0.3, "zz_raw": 0.3, "symmetry_structure": 0.3}
    outcome = classify_outcome(L, U, r2_primary=0.6, r2_phi_upper_quantile=0.7)
    assert outcome == "Positive"


def test_c10_classify_outcome_strong_negative_and() -> None:
    L = {"random_phi": -0.1, "zz_raw": -0.1, "symmetry_structure": -0.1}
    U = {"random_phi": -0.05, "zz_raw": -0.05, "symmetry_structure": -0.05}
    outcome = classify_outcome(L, U, r2_primary=0.3, r2_phi_upper_quantile=0.4)
    assert outcome == "Strong negative"


def test_c10_classify_outcome_strong_negative_abs() -> None:
    L = {"random_phi": 0.1, "zz_raw": 0.1, "symmetry_structure": 0.1}
    U = {"random_phi": 0.3, "zz_raw": 0.3, "symmetry_structure": 0.3}
    outcome = classify_outcome(L, U, r2_primary=0.4, r2_phi_upper_quantile=0.2)
    assert outcome == "Strong negative"


def test_c10_classify_outcome_inconclusive() -> None:
    L = {"random_phi": -0.05, "zz_raw": -0.05, "symmetry_structure": 0.05}
    U = {"random_phi": 0.05, "zz_raw": 0.05, "symmetry_structure": 0.15}
    outcome = classify_outcome(L, U, r2_primary=0.4, r2_phi_upper_quantile=0.35)
    assert outcome == "Inconclusive"


# ============================================================================
# C11, C15 — Overall verdict
# ============================================================================

def test_c11_overall_verdict_3_sizes_2_positive() -> None:
    per_size = {12: "Positive", 16: "Positive", 20: "Strong negative"}
    verdict = overall_verdict(per_size, admitted_sizes=[12, 16, 20])
    assert verdict == "Positive"


def test_c11_overall_verdict_3_sizes_1_positive() -> None:
    per_size = {12: "Positive", 16: "Inconclusive", 20: "Strong negative"}
    verdict = overall_verdict(per_size, admitted_sizes=[12, 16, 20])
    assert verdict == "Not Positive"


def test_c15_overall_verdict_2_sizes_both_positive() -> None:
    per_size = {12: "Positive", 16: "Positive"}
    verdict = overall_verdict(per_size, admitted_sizes=[12, 16])
    assert verdict == "Positive"


def test_c15_overall_verdict_2_sizes_one_positive() -> None:
    per_size = {12: "Positive", 16: "Inconclusive"}
    verdict = overall_verdict(per_size, admitted_sizes=[12, 16])
    assert verdict == "Not Positive"


def test_c15_overall_verdict_1_size() -> None:
    per_size = {12: "Positive"}
    verdict = overall_verdict(per_size, admitted_sizes=[12])
    assert verdict == "Insufficient admitted sizes"


def test_c15_overall_verdict_0_sizes() -> None:
    verdict = overall_verdict({}, admitted_sizes=[])
    assert verdict == "Invalid experiment"


# ============================================================================
# C14 — Prediction tuple uniqueness
# ============================================================================

def test_c14_prediction_tuple_uniqueness_valid() -> None:
    pandas = pytest.importorskip("pandas")
    df = pandas.DataFrame({
        "arm": ["primary_raw"] * 4,
        "N": [12] * 4,
        "delta": [0.0, 0.0, 1.0, 1.0],
        "model": ["phi", "phi", "phi", "phi"],
        "bootstrap_iteration": [0, 1, 0, 1],
    })
    verify_prediction_tuple_uniqueness(df)


def test_c14_prediction_tuple_duplicate_raises() -> None:
    pandas = pytest.importorskip("pandas")
    df = pandas.DataFrame({
        "arm": ["primary_raw"] * 3,
        "N": [12] * 3,
        "delta": [0.0, 0.0, 0.0],
        "model": ["phi", "phi", "phi"],
        "bootstrap_iteration": [0, 0, 1],
    })
    with pytest.raises(AnalysisError, match="Duplicate tuples"):
        verify_prediction_tuple_uniqueness(df)


def test_c14_prediction_tuple_missing_column_raises() -> None:
    pandas = pytest.importorskip("pandas")
    df = pandas.DataFrame({
        "arm": ["primary_raw"] * 2,
        "N": [12] * 2,
        "model": ["phi", "phi"],
        "bootstrap_iteration": [0, 1],
    })
    with pytest.raises(AnalysisError, match="Missing required column"):
        verify_prediction_tuple_uniqueness(df)


def test_c14_prediction_tuple_nan_raises() -> None:
    pandas = pytest.importorskip("pandas")
    import numpy as np
    df = pandas.DataFrame({
        "arm": ["primary_raw"] * 2,
        "N": [12] * 2,
        "delta": [0.0, np.nan],
        "model": ["phi", "phi"],
        "bootstrap_iteration": [0, 1],
    })
    with pytest.raises(AnalysisError, match="NaN"):
        verify_prediction_tuple_uniqueness(df)


# ============================================================================
# Supporting: verify_admitted_sizes
# ============================================================================

def test_verify_admitted_sizes_valid() -> None:
    verify_admitted_sizes([12, 16])
    verify_admitted_sizes([12, 16, 20])
    verify_admitted_sizes([12])


def test_verify_admitted_sizes_duplicate_raises() -> None:
    with pytest.raises(AnalysisError, match="Duplicate"):
        verify_admitted_sizes([12, 12, 16])


def test_verify_admitted_sizes_invalid_value_raises() -> None:
    with pytest.raises(AnalysisError, match="outside"):
        verify_admitted_sizes([12, 99])
