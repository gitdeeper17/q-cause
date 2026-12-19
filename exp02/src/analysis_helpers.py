"""Analysis helpers for EXP-02.

Frozen decisions (from splits_table_v0.4.md):
- τ classification: CI-based.
    - ci_low > 0  →  Positive
    - ci_high < 0 →  Negative
    - CI contains 0 → Inconclusive
- Bonferroni: alpha_adj = 0.05 / 3 = 0.0166667
    (CI at 1 - alpha_adj = 98.33% per contrast)
- H3: bootstrap directly on Δ = τ_S2T - τ_T2T
    (compute difference within each bootstrap replicate,
     not by subtracting CI bounds).
    Shared indices between S→T and T→T must be preserved.
"""

import numpy as np

from exp02.src.bootstrap import (
    ALPHA_DEFAULT,
    percentile_ci,
)

__all__ = [
    "ALPHA_DEFAULT",
    "BONFERRONI_FAMILY_SIZE",
    "BONFERRONI_ALPHA",
    "classify_tau",
    "bonferroni_alpha",
    "apply_bonferroni_ci",
    "delta_source_bootstrap",
    "format_summary",
    "check_overlap",
]

BONFERRONI_FAMILY_SIZE = 3
BONFERRONI_ALPHA = ALPHA_DEFAULT / BONFERRONI_FAMILY_SIZE  # 0.0166667


def classify_tau(ci_low: float, ci_high: float) -> str:
    """Classify τ based on its CI.

    Parameters
    ----------
    ci_low : float
        Lower bound of the (adjusted) CI.
    ci_high : float
        Upper bound of the (adjusted) CI.

    Returns
    -------
    str
        One of "Positive", "Negative", "Inconclusive".
    """
    if ci_low > 0:
        return "Positive"
    if ci_high < 0:
        return "Negative"
    return "Inconclusive"


def bonferroni_alpha(
    alpha: float = ALPHA_DEFAULT,
    family_size: int = BONFERRONI_FAMILY_SIZE,
) -> float:
    """Return the Bonferroni-adjusted alpha.

    Parameters
    ----------
    alpha : float
        Original significance level (default 0.05).
    family_size : int
        Number of contrasts in the family (default 3).

    Returns
    -------
    float
        alpha_adj = alpha / family_size.
    """
    if family_size < 1:
        raise ValueError(f"family_size must be >= 1, got {family_size}")
    return alpha / family_size


def apply_bonferroni_ci(
    distribution: np.ndarray,
    alpha: float = ALPHA_DEFAULT,
    family_size: int = BONFERRONI_FAMILY_SIZE,
) -> tuple[float, float]:
    """Return Bonferroni-adjusted percentile CI for a distribution.

    Parameters
    ----------
    distribution : np.ndarray
        Bootstrap distribution (B,).
    alpha : float
        Original significance level (default 0.05).
    family_size : int
        Number of contrasts in the family (default 3).

    Returns
    -------
    (ci_low, ci_high) : tuple[float, float]
        Percentile CI at alpha_adj/2 and 1-alpha_adj/2.
    """
    alpha_adj = bonferroni_alpha(alpha, family_size)
    return percentile_ci(distribution, alpha=alpha_adj)


def delta_source_bootstrap(
    dist_s2t: np.ndarray,
    dist_t2t: np.ndarray,
) -> np.ndarray:
    """Compute bootstrap distribution of Δ_source = τ_S2T - τ_T2T.

    IMPORTANT: the two distributions must have been produced using the
    same bootstrap indices for the shared (config, test_basis) datasets.
    Otherwise the difference is not a valid paired bootstrap.

    Parameters
    ----------
    dist_s2t : np.ndarray
        Bootstrap distribution for τ_test(S→T, b; m), shape (B,).
    dist_t2t : np.ndarray
        Bootstrap distribution for τ_test(T→T, b; m), shape (B,).

    Returns
    -------
    np.ndarray
        Bootstrap distribution of Δ_source, shape (B,).

    Notes
    -----
    - The caller is responsible for producing dist_s2t and dist_t2t
      with the SAME bootstrap indices on the shared (config, test_basis)
      datasets.
    - This function only computes the difference element-wise.
    - Do NOT compute Δ by subtracting CI bounds — that loses the
      pairing structure.
    """
    d1 = np.asarray(dist_s2t, dtype=np.float64)
    d2 = np.asarray(dist_t2t, dtype=np.float64)
    if d1.shape != d2.shape:
        raise ValueError(
            f"distributions must have the same shape, got {d1.shape} and {d2.shape}"
        )
    if d1.ndim != 1:
        raise ValueError(f"distributions must be 1D, got {d1.ndim}D")
    return d1 - d2


def format_summary(
    config_id,
    basis: str,
    tau: float,
    ci_low: float,
    ci_high: float,
    estimand: str = "tau_test_S_to_T",
) -> dict:
    """Format a summary entry for one (config, basis, estimand).

    Parameters
    ----------
    config_id
        Configuration id (e.g., 2.25).
    basis : str
        Basis name (e.g., "X").
    tau : float
        Point estimate.
    ci_low : float
        Lower CI bound.
    ci_high : float
        Upper CI bound.
    estimand : str
        Estimand name (e.g., "tau_test_S_to_T").

    Returns
    -------
    dict
        Formatted summary with classification.
    """
    classification = classify_tau(ci_low, ci_high)
    return {
        "config_id": config_id,
        "basis": basis,
        "estimand": estimand,
        "tau": float(tau),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "classification": classification,
    }


def check_overlap(configs_a, configs_b) -> set:
    """Return the set of overlapping configuration ids (empty if disjoint)."""
    set_a = set(configs_a)
    set_b = set(configs_b)
    return set_a & set_b
