"""
Analysis helpers for EXP-01 — Gate C.

Responsibilities:
    - percentile CI quantiles (L_m = Q_0.003333, U_m = Q_0.996667).
    - Classification logic (Positive, Strong negative, Inconclusive).
    - Overall verdict rules for 3/2/1/0 admitted sizes.
    - Bootstrap data validation (paired indices, tuple uniqueness).
    - Primary R² computation (from run_03 B12 — re-exported for compatibility).

NON-responsibilities:
    - CLI parsing (that is run_04).
    - Reading/writing files (except for the validation functions).
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Re-export primary R² helpers (moved from run_03 for architectural clarity;
# run_03 still imports and re-exports them from there).
CRITICAL_POINT_DELTA = 1.0
EXPECTED_PRIMARY_DELTAS = 8
EXPECTED_TOTAL_DELTAS = 9

# Family of pre-registered comparisons
COMPARISON_FAMILY = ("random_phi", "zz_raw", "symmetry_structure")

# Percentile quantiles (Bonferroni-adjusted one-sided 99.6667%)
LOWER_QUANTILE = 0.003333
UPPER_QUANTILE = 0.996667

# Thresholds from YAML
R2_FLOOR = 0.50
STRONG_NEGATIVE_R2_CEILING = 0.25
CI_LEVEL_PER_COMPARISON = 0.996667


class AnalysisError(SystemExit):
    """Any analysis contract violation. Exit != 0 by construction."""


# ---------------------------------------------------------------------------
# Primary R² helpers (B12) — also used by run_04
# ---------------------------------------------------------------------------

def split_primary_diagnostic_deltas(
    deltas: list[float] | np.ndarray,
) -> tuple[list[float], list[float]]:
    """B12: split deltas into primary (8) and diagnostic (Δ=1.0 only)."""
    deltas_list = [float(d) for d in deltas]
    if CRITICAL_POINT_DELTA in deltas_list:
        primary = [d for d in deltas_list if d != CRITICAL_POINT_DELTA]
        diagnostic = [CRITICAL_POINT_DELTA]
    else:
        primary = deltas_list
        diagnostic = []
    return primary, diagnostic


def compute_primary_r2(
    deltas: list[float] | np.ndarray,
    predictions: dict[float, float],
    refs: dict[float, float],
) -> tuple[float, list[float], list[float]]:
    """B12: R² over primary deltas only (excluding Δ=1.0)."""
    primary, diagnostic = split_primary_diagnostic_deltas(deltas)

    if len(primary) != EXPECTED_PRIMARY_DELTAS:
        raise AnalysisError(
            f"B12: expected {EXPECTED_PRIMARY_DELTAS} primary deltas; "
            f"got {len(primary)}"
        )

    missing_pred = [d for d in primary if d not in predictions]
    missing_ref = [d for d in primary if d not in refs]
    if missing_pred:
        raise AnalysisError(f"B12: missing predictions: {missing_pred}")
    if missing_ref:
        raise AnalysisError(f"B12: missing refs: {missing_ref}")

    refs_arr = np.array([refs[d] for d in primary], dtype=np.float64)
    preds_arr = np.array([predictions[d] for d in primary], dtype=np.float64)

    ss_res = float(np.sum((refs_arr - preds_arr) ** 2))
    mean_ref = float(np.mean(refs_arr))
    ss_tot = float(np.sum((refs_arr - mean_ref) ** 2))

    if ss_tot == 0.0:
        raise AnalysisError("B12: SS_tot = 0 (degenerate refs)")

    r2 = 1.0 - ss_res / ss_tot
    return r2, primary, diagnostic


# ---------------------------------------------------------------------------
# C09: Percentile quantiles + classification
# ---------------------------------------------------------------------------

def compute_quantiles(
    values: np.ndarray,
) -> tuple[float, float]:
    """
    Compute L = Q_0.003333 and U = Q_0.996667 for the given bootstrap
    distribution.

    Args:
        values: array of bootstrap ΔR² values (or R²_φ values).

    Returns:
        (L, U) as floats.
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        raise AnalysisError("Empty bootstrap distribution")
    if np.any(np.isnan(values)):
        raise AnalysisError("NaN in bootstrap distribution")

    L = float(np.quantile(values, LOWER_QUANTILE))
    U = float(np.quantile(values, UPPER_QUANTILE))
    return L, U


def classify_positive(
    L_values: dict[str, float],
    r2_primary: float,
) -> bool:
    """
    C09: Positive requires all three comparisons L_m > 0 AND R²_φ ≥ 0.50.
    """
    if r2_primary < R2_FLOOR:
        return False
    for m in COMPARISON_FAMILY:
        if m not in L_values:
            raise AnalysisError(f"Missing comparison: {m}")
        if not (L_values[m] > 0.0):
            return False
    return True


def classify_strong_negative_and(
    U_values: dict[str, float],
) -> bool:
    """
    C09/C10: Strong negative AND: U_m < 0 for ALL three comparisons.
    """
    for m in COMPARISON_FAMILY:
        if m not in U_values:
            raise AnalysisError(f"Missing comparison: {m}")
        if not (U_values[m] < 0.0):
            return False
    return True


def classify_strong_negative_abs(
    r2_phi_upper_quantile: float,
) -> bool:
    """
    C10: Strong negative absolute: Q_0.996667(R²_φ) < 0.25.
    """
    return bool(r2_phi_upper_quantile < STRONG_NEGATIVE_R2_CEILING)


def classify_outcome(
    L_values: dict[str, float],
    U_values: dict[str, float],
    r2_primary: float,
    r2_phi_upper_quantile: float,
) -> str:
    """
    C09/C10: Full classification.

    Returns one of: "Positive", "Strong negative", "Inconclusive".
    (Invalid cases are handled by callers before reaching this function.)
    """
    if classify_positive(L_values, r2_primary):
        return "Positive"
    if classify_strong_negative_and(U_values):
        return "Strong negative"
    if classify_strong_negative_abs(r2_phi_upper_quantile):
        return "Strong negative"
    return "Inconclusive"


# ---------------------------------------------------------------------------
# C11, C15: Overall verdict
# ---------------------------------------------------------------------------

def overall_verdict(
    per_size_verdicts: dict[int, str],
    admitted_sizes: list[int],
) -> str:
    """
    C11/C15: Overall verdict rule.

    Three admitted sizes: Positive if at least 2 of 3 are Positive.
    Two admitted sizes: Positive only if both are Positive.
    One admitted size: "Insufficient admitted sizes".
    Zero admitted sizes: "Invalid experiment".
    """
    n = len(admitted_sizes)
    if n == 0:
        return "Invalid experiment"
    if n == 1:
        return "Insufficient admitted sizes"

    # Filter to admitted sizes only
    relevant = [per_size_verdicts[s] for s in admitted_sizes]

    n_positive = sum(1 for v in relevant if v == "Positive")

    if n == 2:
        return "Positive" if n_positive == 2 else "Not Positive"
    if n == 3:
        return "Positive" if n_positive >= 2 else "Not Positive"
    raise AnalysisError(f"Unsupported number of admitted sizes: {n}")


# ---------------------------------------------------------------------------
# C03, C13: Bootstrap index pairing validation
# ---------------------------------------------------------------------------

def verify_bootstrap_idx_paired(
    df_idx_by_model: dict[str, np.ndarray],
) -> None:
    """
    C03, C13: Verify that bootstrap_idx arrays are identical across models.

    df_idx_by_model: dict[model_name, bootstrap_idx_array].

    Raises AnalysisError with descriptive message on mismatch.
    """
    if not df_idx_by_model:
        raise AnalysisError("Empty model dict for bootstrap_idx validation")

    models = list(df_idx_by_model.keys())
    first = df_idx_by_model[models[0]]
    first = np.asarray(first)

    for model in models[1:]:
        arr = np.asarray(df_idx_by_model[model])

        # Length mismatch
        if arr.shape != first.shape:
            raise AnalysisError(
                f"bootstrap_idx mismatch: length {arr.shape} != {first.shape} "
                f"(model {model} vs {models[0]})"
            )

        # Value/order mismatch (exact, no tolerance)
        if not np.array_equal(arr, first):
            raise AnalysisError(
                f"bootstrap_idx mismatch: values differ "
                f"(model {model} vs {models[0]})"
            )


# ---------------------------------------------------------------------------
# C14: Prediction tuple uniqueness
# ---------------------------------------------------------------------------

REQUIRED_PREDICTION_COLUMNS = (
    "arm",
    "N",
    "delta",
    "model",
    "bootstrap_iteration",
)


def verify_prediction_tuple_uniqueness(df: Any) -> None:
    """
    C14: Verify that (arm, N, delta, model, bootstrap_iteration) tuples are unique.

    Also verifies:
        - All five columns present.
        - No NaN in the five key columns.

    df: pandas.DataFrame.
    """
    if not hasattr(df, "columns"):
        raise AnalysisError("verify_prediction_tuple_uniqueness requires a DataFrame")

    cols = set(df.columns)
    for c in REQUIRED_PREDICTION_COLUMNS:
        if c not in cols:
            raise AnalysisError(f"Missing required column: '{c}'")

    # Check NaN in key columns
    for c in REQUIRED_PREDICTION_COLUMNS:
        if df[c].isna().any():
            raise AnalysisError(f"NaN in key column '{c}'")

    # Check tuple uniqueness
    key = list(REQUIRED_PREDICTION_COLUMNS)
    if df.duplicated(subset=key).any():
        n_dup = df.duplicated(subset=key).sum()
        raise AnalysisError(
            f"Duplicate tuples in prediction table: {n_dup} duplicate rows"
        )


# ---------------------------------------------------------------------------
# C15: Admitted sizes validation
# ---------------------------------------------------------------------------

def verify_admitted_sizes(admitted_sizes: list[int]) -> None:
    """C15: Verify admitted_sizes is valid (non-empty unique subset of {12,16,20})."""
    if not admitted_sizes:
        # Empty is valid (Invalid experiment) but caller must handle
        return
    if len(admitted_sizes) != len(set(admitted_sizes)):
        raise AnalysisError(f"Duplicate admitted_sizes: {admitted_sizes}")
    allowed = {12, 16, 20}
    if not set(admitted_sizes).issubset(allowed):
        raise AnalysisError(
            f"admitted_sizes outside {{12,16,20}}: {admitted_sizes}"
        )


# ---------------------------------------------------------------------------
# C06: Dispersion metrics
# ---------------------------------------------------------------------------

def compute_summary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """
    C06: Compute SST, MAE, RMSE, maf2_ref_range, maf2_ref_std.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    if y_true.shape != y_pred.shape:
        raise AnalysisError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )

    mean_true = float(np.mean(y_true))
    sst = float(np.sum((y_true - mean_true) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    range_min = float(np.min(y_true))
    range_max = float(np.max(y_true))
    std = float(np.std(y_true))

    return {
        "sst": sst,
        "mae": mae,
        "rmse": rmse,
        "maf2_ref_range": [range_min, range_max],
        "maf2_ref_std": std,
    }


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Bootstrap applicability (Amendment 001, 2026-12-18)
# ---------------------------------------------------------------------------

# Models with bootstrap_status = NOT_APPLICABLE are excluded from
# classification. They remain in output as diagnostic metrics.
_BOOTSTRAP_NOT_APPLICABLE_HINT = "NOT_APPLICABLE"


def get_applicable_comparisons(
    bootstrap_status_by_model: dict[str, str],
) -> list[str]:
    """
    Return the list of comparison models that have bootstrap_status == APPLICABLE.

    Models with NOT_APPLICABLE are excluded (e.g. symmetry_structure, whose
    features are Δ-level and do not vary under snapshot resampling).

    Raises AnalysisError if a mandatory comparison is missing from the dict.
    """
    for m in COMPARISON_FAMILY:
        if m not in bootstrap_status_by_model:
            raise AnalysisError(
                f"bootstrap_status missing for comparison '{m}'"
            )
    return [
        m for m in COMPARISON_FAMILY
        if bootstrap_status_by_model[m] == "APPLICABLE"
    ]


def classify_positive_v2(
    L_values: dict[str, float],
    r2_primary: float,
    bootstrap_status_by_model: dict[str, str],
) -> bool:
    """
    Amendment 001 — Positive requires:
        - R²_φ ≥ 0.50
        - L_m > 0 for all APPLICABLE comparisons
    """
    if r2_primary < R2_FLOOR:
        return False
    applicable = get_applicable_comparisons(bootstrap_status_by_model)
    if not applicable:
        raise AnalysisError("No applicable comparisons for Positive")
    for m in applicable:
        if m not in L_values:
            raise AnalysisError(f"Missing L_m for '{m}'")
        if not (L_values[m] > 0.0):
            return False
    return True


def classify_strong_negative_and_v2(
    U_values: dict[str, float],
    bootstrap_status_by_model: dict[str, str],
) -> bool:
    """
    Amendment 001 — Strong Negative AND requires:
        - U_m < 0 for all APPLICABLE comparisons
    """
    applicable = get_applicable_comparisons(bootstrap_status_by_model)
    if not applicable:
        raise AnalysisError("No applicable comparisons for Strong Negative AND")
    for m in applicable:
        if m not in U_values:
            raise AnalysisError(f"Missing U_m for '{m}'")
        if not (U_values[m] < 0.0):
            return False
    return True


def classify_outcome_v2(
    L_values: dict[str, float],
    U_values: dict[str, float],
    r2_primary: float,
    r2_phi_upper_quantile: float,
    bootstrap_status_by_model: dict[str, str],
) -> str:
    """
    Amendment 001 — full classification.

    Order:
        1. Positive (requires R²_φ ≥ 0.50 AND L_m > 0 for all APPLICABLE).
        2. Strong Negative AND (requires U_m < 0 for all APPLICABLE).
        3. Strong Negative ABS (Q_0.996667(R²_φ) < 0.25, independent).
        4. Inconclusive.
    """
    if classify_positive_v2(
        L_values, r2_primary, bootstrap_status_by_model
    ):
        return "Positive"
    if classify_strong_negative_and_v2(
        U_values, bootstrap_status_by_model
    ):
        return "Strong negative"
    if classify_strong_negative_abs(r2_phi_upper_quantile):
        return "Strong negative"
    return "Inconclusive"





def classify_outcome_detailed(
    L_values,
    U_values,
    r2_primary,
    r2_phi_upper_quantile,
    bootstrap_status_by_model,
):
    """Return detailed classification flags (non-collapsed)."""
    return {
        "positive": classify_positive_v2(
            L_values, r2_primary, bootstrap_status_by_model
        ),
        "strong_negative_abs": classify_strong_negative_abs(
            r2_phi_upper_quantile
        ),
        "strong_negative_and": classify_strong_negative_and_v2(
            U_values, bootstrap_status_by_model
        ),
    }


__all__ = [
    "AnalysisError",
    "CRITICAL_POINT_DELTA",
    "EXPECTED_PRIMARY_DELTAS",
    "COMPARISON_FAMILY",
    "LOWER_QUANTILE",
    "UPPER_QUANTILE",
    "R2_FLOOR",
    "STRONG_NEGATIVE_R2_CEILING",
    "CI_LEVEL_PER_COMPARISON",
    "split_primary_diagnostic_deltas",
    "compute_primary_r2",
    "compute_quantiles",
    "classify_positive",
    "classify_strong_negative_and",
    "classify_strong_negative_abs",
    "classify_outcome",
    "get_applicable_comparisons",
    "classify_positive_v2",
    "classify_strong_negative_and_v2",
    "classify_outcome_v2",
    "classify_outcome_detailed",
    "overall_verdict",
    "verify_bootstrap_idx_paired",
    "verify_prediction_tuple_uniqueness",
    "REQUIRED_PREDICTION_COLUMNS",
    "verify_admitted_sizes",
    "compute_summary_metrics",
]
