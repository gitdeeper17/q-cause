"""Tests for analysis helpers (EXP-02)."""

import numpy as np
import pytest

from exp02.src.analysis_helpers import (
    ALPHA_DEFAULT,
    BONFERRONI_FAMILY_SIZE,
    BONFERRONI_ALPHA,
    classify_tau,
    bonferroni_alpha,
    apply_bonferroni_ci,
    delta_source_bootstrap,
    format_summary,
    check_overlap,
)


def test_classify_tau_positive():
    assert classify_tau(0.1, 0.5) == "Positive"


def test_classify_tau_negative():
    assert classify_tau(-0.5, -0.1) == "Negative"


def test_classify_tau_inconclusive():
    assert classify_tau(-0.1, 0.1) == "Inconclusive"
    assert classify_tau(0.0, 0.5) == "Inconclusive"
    assert classify_tau(-0.5, 0.0) == "Inconclusive"


def test_bonferroni_alpha_default():
    assert BONFERRONI_FAMILY_SIZE == 3
    assert abs(BONFERRONI_ALPHA - 0.05 / 3) < 1e-12


def test_bonferroni_alpha_custom():
    assert bonferroni_alpha(0.05, 3) == 0.05 / 3
    assert bonferroni_alpha(0.10, 5) == 0.02


def test_bonferroni_alpha_rejects_invalid_family():
    with pytest.raises(ValueError):
        bonferroni_alpha(0.05, 0)
    with pytest.raises(ValueError):
        bonferroni_alpha(0.05, -1)


def test_apply_bonferroni_ci():
    """Bonferroni CI uses alpha_adj = 0.05/3 → 98.33% CI."""
    rng = np.random.default_rng(0)
    dist = rng.normal(size=1000)
    lo, hi = apply_bonferroni_ci(dist, alpha=0.05, family_size=3)
    # CI should be wider than a 95% CI
    lo_95, hi_95 = apply_bonferroni_ci(dist, alpha=0.05, family_size=1)
    assert lo <= lo_95
    assert hi >= hi_95


def test_apply_bonferroni_ci_values():
    """Compare with explicit percentile calculation."""
    rng = np.random.default_rng(0)
    dist = rng.normal(size=1000)
    lo, hi = apply_bonferroni_ci(dist, alpha=0.05, family_size=3)
    alpha_adj = 0.05 / 3
    lo_expected = np.percentile(dist, alpha_adj / 2 * 100)
    hi_expected = np.percentile(dist, (1 - alpha_adj / 2) * 100)
    assert np.isclose(lo, lo_expected)
    assert np.isclose(hi, hi_expected)


def test_delta_source_bootstrap_basic():
    """Δ = τ_S2T - τ_T2T element-wise."""
    d_s2t = np.array([0.1, 0.2, 0.3])
    d_t2t = np.array([0.05, 0.15, 0.25])
    delta = delta_source_bootstrap(d_s2t, d_t2t)
    assert np.allclose(delta, [0.05, 0.05, 0.05])


def test_delta_source_bootstrap_rejects_mismatched():
    with pytest.raises(ValueError):
        delta_source_bootstrap(np.zeros(10), np.zeros(20))


def test_delta_source_bootstrap_rejects_2d():
    with pytest.raises(ValueError):
        delta_source_bootstrap(np.zeros((10, 2)), np.zeros((10, 2)))


def test_format_summary_positive():
    s = format_summary(2.25, "X", tau=0.2, ci_low=0.05, ci_high=0.35)
    assert s["config_id"] == 2.25
    assert s["basis"] == "X"
    assert s["tau"] == 0.2
    assert s["ci_low"] == 0.05
    assert s["ci_high"] == 0.35
    assert s["classification"] == "Positive"


def test_format_summary_negative():
    s = format_summary(2.25, "X", tau=-0.2, ci_low=-0.35, ci_high=-0.05)
    assert s["classification"] == "Negative"


def test_format_summary_inconclusive():
    s = format_summary(2.25, "X", tau=0.05, ci_low=-0.1, ci_high=0.2)
    assert s["classification"] == "Inconclusive"


def test_format_summary_custom_estimand():
    s = format_summary(2.25, "X", 0.1, 0.05, 0.15, estimand="tau_train_S_to_T")
    assert s["estimand"] == "tau_train_S_to_T"


def test_check_overlap_empty():
    assert check_overlap([1, 2, 3], [4, 5, 6]) == set()


def test_check_overlap_full():
    assert check_overlap([1, 2, 3], [1, 2, 3]) == {1, 2, 3}


def test_check_overlap_partial():
    assert check_overlap([1, 2, 3], [3, 4, 5]) == {3}
