"""Tests for τ estimator (EXP-02)."""

import numpy as np
import pytest

from exp02.src.tau_estimator import (
    tau_test,
    tau_train,
    tau_aligned,
    tau_interaction,
    tau_summary,
    PRIMARY_ESTIMAND,
    SECONDARY_ESTIMANDS,
    EXPLORATORY_ESTIMANDS,
)


def test_tau_test_positive():
    """τ > 0 when intervention is better (lower MSE)."""
    assert tau_test(mse_ref=1.0, mse_intervention=0.5) == 0.5


def test_tau_test_negative():
    """τ < 0 when intervention is worse (higher MSE)."""
    assert tau_test(mse_ref=0.5, mse_intervention=1.0) == -0.5


def test_tau_test_zero():
    assert tau_test(mse_ref=0.7, mse_intervention=0.7) == 0.0


def test_tau_train_sign():
    assert tau_train(mse_ref=1.0, mse_train=0.3) == 0.7
    assert tau_train(mse_ref=0.3, mse_train=1.0) == -0.7


def test_tau_aligned_sign():
    assert tau_aligned(mse_ref=1.0, mse_aligned=0.2) == 0.8
    assert tau_aligned(mse_ref=0.2, mse_aligned=1.0) == -0.8


def test_tau_interaction_zero_when_no_interaction():
    """If (b,Z) and (Z,b) act additively, interaction should be 0.

    Suppose MSE(Z,Z) = 1.0, MSE(b,Z) = 0.8, MSE(Z,b) = 0.7,
    and additive effect: MSE(b,b) = 0.5.
    τ_int = 1.0 - 0.8 - 0.7 + 0.5 = 0.0.
    """
    assert np.isclose(
        tau_interaction(
            mse_ref=1.0,
            mse_train_intervention=0.8,
            mse_test_intervention=0.7,
            mse_aligned=0.5,
        ),
        0.0,
    )


def test_tau_interaction_positive():
    """Positive interaction: aligned is better than additive expectation.

    Suppose MSE(Z,Z) = 1.0, MSE(b,Z) = 0.8, MSE(Z,b) = 0.7.
    Additive expectation: MSE(b,b) = 0.5.
    If aligned actually = 0.3 (better than 0.5), τ_int = 0.2 > 0.
    """
    assert np.isclose(
        tau_interaction(
            mse_ref=1.0,
            mse_train_intervention=0.8,
            mse_test_intervention=0.7,
            mse_aligned=0.3,
        ),
        0.2,
    )


def test_tau_interaction_negative():
    """Negative interaction: aligned is worse than additive expectation."""
    assert np.isclose(
        tau_interaction(
            mse_ref=1.0,
            mse_train_intervention=0.8,
            mse_test_intervention=0.7,
            mse_aligned=0.7,  # worse than additive 0.5
        ),
        -0.2,
    )


def test_tau_summary_structure():
    """tau_summary returns nested dict with expected keys."""
    # Build a synthetic MSE grid for 1 held-out config
    cid = 2.25
    mse_grid = {
        cid: {
            ("Z", "Z"): 1.0,
            ("Z", "X"): 0.8,
            ("Z", "Y"): 0.7,
            ("Z", "rot"): 0.6,
            ("X", "Z"): 0.9,
            ("Y", "Z"): 0.85,
            ("rot", "Z"): 0.95,
            ("X", "X"): 0.5,
            ("Y", "Y"): 0.4,
            ("rot", "rot"): 0.3,
        }
    }
    summary = tau_summary(mse_grid, heldout_configs=[cid])

    assert cid in summary
    s = summary[cid]
    assert "tau_test_S_to_T" in s
    assert "tau_train_S_to_T" in s
    assert "tau_aligned" in s
    assert "tau_interaction" in s

    # Check values for b = X
    assert s["tau_test_S_to_T"]["X"] == 1.0 - 0.8   # 0.2
    assert s["tau_train_S_to_T"]["X"] == 1.0 - 0.9  # 0.1
    assert s["tau_aligned"]["X"] == 1.0 - 0.5       # 0.5
    assert np.isclose(s["tau_interaction"]["X"], 0.2)  # +0.2 (positive interaction)


def test_tau_summary_multiple_configs():
    """tau_summary handles multiple held-out configs."""
    cids = [2.25, 2.5]
    mse_grid = {}
    for i, cid in enumerate(cids):
        base = 1.0 + i * 0.5
        mse_grid[cid] = {
            ("Z", "Z"): base,
            ("Z", "X"): base * 0.8,
            ("Z", "Y"): base * 0.7,
            ("Z", "rot"): base * 0.6,
            ("X", "Z"): base * 0.9,
            ("Y", "Z"): base * 0.85,
            ("rot", "Z"): base * 0.95,
            ("X", "X"): base * 0.5,
            ("Y", "Y"): base * 0.4,
            ("rot", "rot"): base * 0.3,
        }
    summary = tau_summary(mse_grid, heldout_configs=cids)
    assert len(summary) == 2
    assert 2.25 in summary
    assert 2.5 in summary


def test_tau_summary_excludes_reference_basis():
    """tau_summary only reports τ for b ∈ {X, Y, rot}, not Z."""
    mse_grid = {
        2.25: {
            ("Z", "Z"): 1.0,
            ("Z", "X"): 0.8,
            ("Z", "Y"): 0.7,
            ("Z", "rot"): 0.6,
            ("X", "Z"): 0.9,
            ("Y", "Z"): 0.85,
            ("rot", "Z"): 0.95,
            ("X", "X"): 0.5,
            ("Y", "Y"): 0.4,
            ("rot", "rot"): 0.3,
        }
    }
    summary = tau_summary(mse_grid, heldout_configs=[2.25])
    s = summary[2.25]
    for estimand in s:
        assert set(s[estimand].keys()) == {"X", "Y", "rot"}
        assert "Z" not in s[estimand]


def test_primary_secondary_exploratory_classification():
    """Frozen classification must be respected."""
    assert PRIMARY_ESTIMAND == "tau_test_S_to_T"
    assert "tau_train_S_to_T" in SECONDARY_ESTIMANDS
    assert "tau_test_S_to_S" in SECONDARY_ESTIMANDS
    assert "tau_test_T_to_T" in SECONDARY_ESTIMANDS
    assert "tau_aligned" in SECONDARY_ESTIMANDS
    assert "tau_interaction" in SECONDARY_ESTIMANDS
    assert "tau_aligned" not in EXPLORATORY_ESTIMANDS
    assert "tau_interaction" not in EXPLORATORY_ESTIMANDS
    # Primary not in secondary
    assert PRIMARY_ESTIMAND not in SECONDARY_ESTIMANDS
    assert PRIMARY_ESTIMAND not in EXPLORATORY_ESTIMANDS


def test_tau_type_is_float():
    """All tau functions must return Python float."""
    t1 = tau_test(1.0, 0.5)
    t2 = tau_train(1.0, 0.5)
    t3 = tau_aligned(1.0, 0.5)
    t4 = tau_interaction(1.0, 0.9, 0.8, 0.5)
    assert isinstance(t1, float)
    assert isinstance(t2, float)
    assert isinstance(t3, float)
    assert isinstance(t4, float)
