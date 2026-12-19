"""
Gate B test — run_03_train_phi_and_lp.py (B12) + supporting tests.

B12: Δ=1.0 excluded from primary R² (computed on 8 Δ).

Run with:
    python3 -m pytest exp01/tests/test_gate_b_run03_b12.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from run_03_train_phi_and_lp import (  # noqa: E402
    CRITICAL_POINT_DELTA,
    EXPECTED_PRIMARY_DELTAS,
    OrchestratorError,
    compute_primary_r2,
    split_primary_diagnostic_deltas,
)
from analysis_helpers import AnalysisError  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DELTAS_9 = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]


def _make_perfect_predictions(deltas):
    """predictions = refs (perfect prediction, R² = 1)."""
    refs = {d: 0.1 + 0.2 * d for d in deltas}
    preds = dict(refs)  # copy
    return preds, refs


def _make_constant_predictions(deltas):
    """predictions = mean of refs (constant, R² = 0)."""
    refs = {d: 0.1 + 0.2 * d for d in deltas}
    mean_ref = sum(refs.values()) / len(refs)
    preds = {d: mean_ref for d in deltas}
    return preds, refs


# ============================================================================
# B12 — Δ=1.0 excluded from primary R²
# ============================================================================

def test_b12_split_9_deltas() -> None:
    """B12: 9 deltas → 8 primary + 1 diagnostic (Δ=1.0)."""
    primary, diagnostic = split_primary_diagnostic_deltas(DELTAS_9)
    assert len(primary) == 8
    assert diagnostic == [1.0]
    assert 1.0 not in primary
    assert primary == [0.0, 0.25, 0.5, 0.75, 1.25, 1.5, 1.75, 2.0]


def test_b12_split_preserves_order() -> None:
    """B12: primary deltas preserve original relative order (excluding 1.0)."""
    primary, _ = split_primary_diagnostic_deltas(DELTAS_9)
    assert primary == sorted(primary)


def test_b12_split_without_critical() -> None:
    """B12: if Δ=1.0 absent, diagnostic=[] and primary unchanged."""
    deltas = [0.0, 0.5, 1.5, 2.0]  # no 1.0
    primary, diagnostic = split_primary_diagnostic_deltas(deltas)
    assert primary == deltas
    assert diagnostic == []


def test_b12_compute_primary_r2_perfect_predictions() -> None:
    """B12: perfect predictions → R² = 1 on 8 primary deltas."""
    preds, refs = _make_perfect_predictions(DELTAS_9)
    r2, primary, diagnostic = compute_primary_r2(DELTAS_9, preds, refs)
    assert r2 == pytest.approx(1.0, abs=1e-12)
    assert len(primary) == 8
    assert diagnostic == [1.0]


def test_b12_compute_primary_r2_constant_predictions() -> None:
    """B12: constant (mean) predictions → R² = 0 on 8 primary deltas."""
    preds, refs = _make_constant_predictions(DELTAS_9)
    r2, _, _ = compute_primary_r2(DELTAS_9, preds, refs)
    assert r2 == pytest.approx(0.0, abs=1e-12)


def test_b12_primary_r2_ignores_delta_1() -> None:
    """
    B12 (critical): predictions for Δ=1.0 do NOT affect primary R².

    Two scenarios:
        A) predictions for Δ=1.0 are perfect.
        B) predictions for Δ=1.0 are catastrophically wrong.
    Primary R² must be identical in both.
    """
    preds_A, refs = _make_perfect_predictions(DELTAS_9)

    preds_B = dict(preds_A)
    preds_B[1.0] = 999999.0  # catastrophic at Δ=1.0

    r2_A, _, _ = compute_primary_r2(DELTAS_9, preds_A, refs)
    r2_B, _, _ = compute_primary_r2(DELTAS_9, preds_B, refs)

    assert r2_A == pytest.approx(r2_B, abs=1e-12)
    assert r2_A == pytest.approx(1.0, abs=1e-12)


def test_b12_wrong_number_of_primary_deltas_raises() -> None:
    """B12: 7 primary deltas (should be 8) raises."""
    deltas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]  # only 8 total → 7 primary
    refs = {d: 0.1 for d in deltas}
    preds = dict(refs)
    with pytest.raises((OrchestratorError, AnalysisError), match="expected 8 primary"):
        compute_primary_r2(deltas, preds, refs)


def test_b12_missing_prediction_raises() -> None:
    """B12: missing prediction for a primary delta raises."""
    preds, refs = _make_perfect_predictions(DELTAS_9)
    del preds[0.5]  # remove one primary
    with pytest.raises((OrchestratorError, AnalysisError), match="missing predictions"):
        compute_primary_r2(DELTAS_9, preds, refs)


def test_b12_missing_ref_raises() -> None:
    """B12: missing ref for a primary delta raises."""
    preds, refs = _make_perfect_predictions(DELTAS_9)
    del refs[0.5]
    with pytest.raises((OrchestratorError, AnalysisError), match="missing refs"):
        compute_primary_r2(DELTAS_9, preds, refs)


def test_b12_degenerate_refs_raises() -> None:
    """B12: all refs equal → SS_tot=0 → raises."""
    deltas = DELTAS_9
    refs = {d: 0.5 for d in deltas}  # all constant
    preds = {d: 0.5 for d in deltas}
    with pytest.raises((OrchestratorError, AnalysisError), match="SS_tot = 0"):
        compute_primary_r2(deltas, preds, refs)


# ============================================================================
# Supporting: constants
# ============================================================================

def test_critical_point_delta_constant() -> None:
    """B12: CRITICAL_POINT_DELTA = 1.0 (matches YAML)."""
    assert CRITICAL_POINT_DELTA == 1.0


def test_expected_primary_deltas_constant() -> None:
    """B12: EXPECTED_PRIMARY_DELTAS = 8."""
    assert EXPECTED_PRIMARY_DELTAS == 8
