"""
Tests for Amendment 001: symmetry_structure NOT_APPLICABLE for bootstrap.

Run with:
    python3 -m pytest exp01/tests/test_amendment_001_symmetry_structure.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from analysis_helpers import (  # noqa: E402
    AnalysisError,
    classify_outcome_v2,
    classify_positive_v2,
    classify_strong_negative_and_v2,
    get_applicable_comparisons,
)


# ============================================================================
# get_applicable_comparisons
# ============================================================================

def test_applicable_comparisons_all_applicable() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "APPLICABLE",
    }
    assert get_applicable_comparisons(bs) == [
        "random_phi", "zz_raw", "symmetry_structure"
    ]


def test_applicable_comparisons_symmetry_not_applicable() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    assert get_applicable_comparisons(bs) == ["random_phi", "zz_raw"]


def test_applicable_comparisons_missing_model_raises() -> None:
    bs = {"random_phi": "APPLICABLE", "zz_raw": "APPLICABLE"}
    with pytest.raises(AnalysisError, match="missing for comparison"):
        get_applicable_comparisons(bs)


# ============================================================================
# classify_positive_v2
# ============================================================================

def test_positive_v2_requires_applicable_L_positive() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    L = {"random_phi": 0.1, "zz_raw": 0.1, "symmetry_structure": -999.0}
    assert classify_positive_v2(L, r2_primary=0.6, bootstrap_status_by_model=bs) is True


def test_positive_v2_symmetry_L_negative_ignored() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    L = {"random_phi": 0.1, "zz_raw": 0.1, "symmetry_structure": -100.0}
    assert classify_positive_v2(L, r2_primary=0.6, bootstrap_status_by_model=bs) is True


def test_positive_v2_r2_too_low() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    L = {"random_phi": 0.1, "zz_raw": 0.1, "symmetry_structure": 0.1}
    assert classify_positive_v2(L, r2_primary=0.4, bootstrap_status_by_model=bs) is False


def test_positive_v2_one_applicable_L_negative() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    L = {"random_phi": 0.1, "zz_raw": -0.05, "symmetry_structure": 0.1}
    assert classify_positive_v2(L, r2_primary=0.6, bootstrap_status_by_model=bs) is False


def test_positive_v2_missing_applicable_L_raises() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    L = {"random_phi": 0.1, "symmetry_structure": 0.1}
    with pytest.raises(AnalysisError, match="Missing L_m"):
        classify_positive_v2(L, r2_primary=0.6, bootstrap_status_by_model=bs)


# ============================================================================
# classify_strong_negative_and_v2
# ============================================================================

def test_strong_negative_and_v2_all_applicable_negative() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    U = {"random_phi": -0.1, "zz_raw": -0.1, "symmetry_structure": 999.0}
    assert classify_strong_negative_and_v2(U, bootstrap_status_by_model=bs) is True


def test_strong_negative_and_v2_symmetry_U_positive_ignored() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    U = {"random_phi": -0.1, "zz_raw": -0.1, "symmetry_structure": 100.0}
    assert classify_strong_negative_and_v2(U, bootstrap_status_by_model=bs) is True


def test_strong_negative_and_v2_one_applicable_positive() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    U = {"random_phi": -0.1, "zz_raw": 0.05, "symmetry_structure": -0.1}
    assert classify_strong_negative_and_v2(U, bootstrap_status_by_model=bs) is False


# ============================================================================
# classify_outcome_v2 — end-to-end
# ============================================================================

def test_outcome_v2_positive() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    L = {"random_phi": 0.1, "zz_raw": 0.1, "symmetry_structure": 0.1}
    U = {"random_phi": 0.3, "zz_raw": 0.3, "symmetry_structure": 0.3}
    outcome = classify_outcome_v2(
        L, U, r2_primary=0.6, r2_phi_upper_quantile=0.7,
        bootstrap_status_by_model=bs,
    )
    assert outcome == "Positive"


def test_outcome_v2_strong_negative_and() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    L = {"random_phi": -0.1, "zz_raw": -0.1, "symmetry_structure": -0.1}
    U = {"random_phi": -0.05, "zz_raw": -0.05, "symmetry_structure": -0.05}
    outcome = classify_outcome_v2(
        L, U, r2_primary=0.3, r2_phi_upper_quantile=0.4,
        bootstrap_status_by_model=bs,
    )
    assert outcome == "Strong negative"


def test_outcome_v2_strong_negative_abs() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    L = {"random_phi": 0.1, "zz_raw": 0.1, "symmetry_structure": 0.1}
    U = {"random_phi": 0.3, "zz_raw": 0.3, "symmetry_structure": 0.3}
    outcome = classify_outcome_v2(
        L, U, r2_primary=0.4, r2_phi_upper_quantile=0.2,
        bootstrap_status_by_model=bs,
    )
    assert outcome == "Strong negative"


def test_outcome_v2_inconclusive() -> None:
    bs = {
        "random_phi": "APPLICABLE",
        "zz_raw": "APPLICABLE",
        "symmetry_structure": "NOT_APPLICABLE",
    }
    L = {"random_phi": -0.05, "zz_raw": -0.05, "symmetry_structure": 0.05}
    U = {"random_phi": 0.05, "zz_raw": 0.05, "symmetry_structure": 0.15}
    outcome = classify_outcome_v2(
        L, U, r2_primary=0.4, r2_phi_upper_quantile=0.35,
        bootstrap_status_by_model=bs,
    )
    assert outcome == "Inconclusive"


# ============================================================================
# Regression — v1 still works
# ============================================================================

def test_v1_functions_still_present() -> None:
    from analysis_helpers import (
        classify_positive,
        classify_strong_negative_and,
    )
    L = {"random_phi": 0.1, "zz_raw": 0.1, "symmetry_structure": 0.1}
    assert classify_positive(L, r2_primary=0.6) is True

    U = {"random_phi": -0.1, "zz_raw": -0.1, "symmetry_structure": -0.1}
    assert classify_strong_negative_and(U) is True
