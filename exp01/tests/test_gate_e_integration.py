"""
Gate E integration tests — E02, E03, E04, E05, E06 (E01 deferred).

Covers:
    - E02: Known-null (BLOCKED — minimum_sst unresolved).
    - E03: Known-signal → classification == Positive.
    - E04: Known-strong-negative → classification == Strong negative.
    - E05: Corrupted/INVALID gate → 04 refuses.
    - E06: Missing/INVALID gate → 03 refuses.

Run with:
    python3 -m pytest exp01/tests/test_gate_e_integration.py -v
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
    COMPARISON_FAMILY,
    AnalysisError,
)
from exp01_checks import (  # noqa: E402
    Exp01CheckError,
    get_minimum_sst,
)
from run_03_train_phi_and_lp import (  # noqa: E402
    OrchestratorError,
    verify_gate_report,
)
from run_04_analyze_results import (  # noqa: E402
    analyze_bundle,
    load_predictions_csv,
    verify_gate,
)


# ---------------------------------------------------------------------------
# Helpers: construct synthetic bootstrap DataFrames
# ---------------------------------------------------------------------------

DELTAS_9 = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
PRIMARY_DELTAS = [d for d in DELTAS_9 if d != 1.0]


def _ref_for(delta: float) -> float:
    """Reference M_AF² as a smooth function of delta."""
    return 0.1 + 0.2 * delta  # linear, always positive and varying


def _make_synthetic_predictions(
    *,
    phi_behavior: str,
    B: int = 200,
    seed: int = 0,
    noise_scale: float = 0.02,
) -> "pandas.DataFrame":
    """
    Build a synthetic bootstrap predictions DataFrame.

    phi_behavior:
        - "signal": phi predictions track refs closely (high R²).
        - "noise": phi predictions are noisy around a constant (low R²).
        - "anti_signal": phi predictions are worse than baselines (negative ΔR²).
    Baselines: random_phi, zz_raw, symmetry_structure.

    Baselines' predictions:
        - random_phi: noise around constant.
        - zz_raw: weak signal.
        - symmetry_structure: weak signal.

    B iterations, 4 models × 9 deltas × B rows.
    """
    pandas = pytest.importorskip("pandas")
    rng = np.random.default_rng(seed)

    refs = {d: _ref_for(d) for d in DELTAS_9}
    mean_ref = sum(refs.values()) / len(refs)

    # Per-model prediction functions (delta, b) -> float
    def phi_pred(delta, b):
        if phi_behavior == "signal":
            return refs[delta] + rng.normal(scale=noise_scale)
        elif phi_behavior == "noise":
            return mean_ref + rng.normal(scale=0.3)
        elif phi_behavior == "anti_signal":
            return mean_ref - 0.5 * (refs[delta] - mean_ref) + rng.normal(scale=0.1)
        raise ValueError(f"Unknown phi_behavior: {phi_behavior}")

    def random_phi_pred(delta, b):
        return mean_ref + rng.normal(scale=0.3)

    def zz_raw_pred(delta, b):
        # Weak signal
        return 0.3 * refs[delta] + 0.7 * mean_ref + rng.normal(scale=0.05)

    def sym_struct_pred(delta, b):
        # Also weak signal (but slightly better than zz_raw)
        return 0.4 * refs[delta] + 0.6 * mean_ref + rng.normal(scale=0.05)

    model_fns = {
        "phi": phi_pred,
        "random_phi": random_phi_pred,
        "zz_raw": zz_raw_pred,
        "symmetry_structure": sym_struct_pred,
    }

    rows = []
    for model, fn in model_fns.items():
        for b in range(B):
            for delta in DELTAS_9:
                pred = fn(delta, b)
                rows.append({
                    "arm": "primary_raw",
                    "N": 12,
                    "delta": delta,
                    "model": model,
                    "bootstrap_iteration": b,
                    "bootstrap_seed": 4004,
                    "maf2_pred": pred,
                    "maf2_ref_selected": refs[delta],
                    "n_training_samples": 100,
                    "model_fit_attempted": True,
                })

    return pandas.DataFrame(rows)


def _write_csv(df, path: Path) -> None:
    df.to_csv(path, index=False)


def _write_gate_report(
    path: Path,
    *,
    status: str = "PASS",
    admitted_sizes: list[int] | None = None,
) -> None:
    import json
    payload = {
        "overall_status": status,
        "admitted_sizes": admitted_sizes if admitted_sizes is not None else [12],
        "violations": [],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_config(cfg_path: Path) -> None:
    """Write a full config using conftest._full_config_dict()."""
    import json as _json
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import conftest as _cf
    cfg_path.write_text(_json.dumps(_cf._full_config_dict()), encoding="utf-8")


# ============================================================================
# E02 — Known-null (BLOCKED — minimum_sst unresolved)
# ============================================================================

def test_e02_known_null_not_positive() -> None:
    """
    E02: known-null should not produce Positive.

    STATUS: BLOCKED — minimum_sst threshold is unresolved
    (get_minimum_sst() returns None). Without a registered threshold,
    we cannot determine whether null meets the SST floor.

    Per the Test Matrix (v1.0), E02 is BLOCKED until this gap is resolved.
    """
    sst_min = get_minimum_sst()
    if sst_min is None:
        pytest.skip(
            "BLOCKED — minimum_sst threshold unresolved "
            "(get_minimum_sst() returns None)"
        )
    # (If ever resolved, this test would check that null → != Positive)


# ============================================================================
# E03 — Known-signal → Positive
# ============================================================================

def test_e03_known_signal_positive() -> None:
    """
    E03: φ ≈ M_AF² + noise, beating baselines → classification == Positive.
    """
    pandas = pytest.importorskip("pandas")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        df = _make_synthetic_predictions(
            phi_behavior="signal", B=100, seed=1, noise_scale=0.01
        )
        csv_path = td / "preds.csv"
        _write_csv(df, csv_path)

        bundle = load_predictions_csv(csv_path)
        result = analyze_bundle(bundle)

        assert result.classification == "Positive", (
            f"Expected Positive, got {result.classification}; "
            f"r2_phi={result.r2_primary_phi:.3f}, "
            f"L_m={result.L_m}"
        )


# ============================================================================
# E04 — Known-strong-negative → Strong negative via AND
# ============================================================================

def test_e04_known_strong_negative_and() -> None:
    """
    E04: φ worse than all baselines (and R²_φ < 0.25 ceiling) → Strong negative.
    """
    pandas = pytest.importorskip("pandas")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        df = _make_synthetic_predictions(
            phi_behavior="anti_signal", B=100, seed=2, noise_scale=0.05
        )
        csv_path = td / "preds.csv"
        _write_csv(df, csv_path)

        bundle = load_predictions_csv(csv_path)
        result = analyze_bundle(bundle)

        assert result.classification == "Strong negative", (
            f"Expected Strong negative, got {result.classification}; "
            f"r2_phi={result.r2_primary_phi:.3f}, "
            f"U_m={result.U_m}"
        )


# ============================================================================
# E05 — Corrupted/INVALID gate → 04 refuses
# ============================================================================

def test_e05_corrupted_gate_blocks_04(tmp_path: Path) -> None:
    """E05: run_04.verify_gate raises on INVALID gate_report."""
    cfg_path = tmp_path / "cfg.yaml"
    _write_config(cfg_path)

    report_path = tmp_path / "gate_report.json"
    _write_gate_report(report_path, status="INVALID")

    with pytest.raises(AnalysisError, match="gate_report check failed"):
        verify_gate(cfg_path, report_path)


def test_e05_missing_gate_blocks_04(tmp_path: Path) -> None:
    """E05: run_04.verify_gate raises on missing gate_report."""
    cfg_path = tmp_path / "cfg.yaml"
    _write_config(cfg_path)

    missing_report = tmp_path / "nonexistent.json"
    with pytest.raises(AnalysisError, match="gate_report missing"):
        verify_gate(cfg_path, missing_report)


# ============================================================================
# E06 — Missing/INVALID gate → 03 refuses
# ============================================================================

def test_e06_missing_gate_blocks_03(tmp_path: Path) -> None:
    """E06: run_03.verify_gate_report raises on missing gate_report."""
    cfg_path = tmp_path / "cfg.yaml"
    _write_config(cfg_path)

    missing_report = tmp_path / "nonexistent.json"
    with pytest.raises(OrchestratorError, match="gate_report missing"):
        verify_gate_report(cfg_path, missing_report)


def test_e06_invalid_gate_blocks_03(tmp_path: Path) -> None:
    """E06: run_03.verify_gate_report raises on INVALID gate_report."""
    cfg_path = tmp_path / "cfg.yaml"
    _write_config(cfg_path)

    report_path = tmp_path / "gate_report.json"
    _write_gate_report(report_path, status="INVALID")

    with pytest.raises(OrchestratorError, match="gate_report check failed"):
        verify_gate_report(cfg_path, report_path)
