"""
Tests for run_04 with Amendment 001 (bootstrap_status handling).

Run with:
    python3 -m pytest exp01/tests/test_run_04_amendment.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from run_04_analyze_results import (  # noqa: E402
    load_bootstrap_status_from_manifest,
)
from analysis_helpers import AnalysisError  # noqa: E402


# ============================================================================
# Manifest loader tests
# ============================================================================

def test_load_manifest_bootstrap_status_valid(tmp_path: Path) -> None:
    """Manifest with valid bootstrap_status for all 3 models."""
    manifest = {
        "arm": "primary_raw",
        "N": 12,
        "model_provenance": {
            "phi": {"bootstrap_status": "APPLICABLE", "feature_dim": 8},
            "random_phi": {"bootstrap_status": "APPLICABLE", "feature_dim": 8},
            "zz_raw": {"bootstrap_status": "APPLICABLE", "feature_dim": 11},
            "symmetry_structure": {"bootstrap_status": "NOT_APPLICABLE", "feature_dim": 5},
        },
    }
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")

    status = load_bootstrap_status_from_manifest(p)
    assert status["phi"] == "APPLICABLE"
    assert status["random_phi"] == "APPLICABLE"
    assert status["zz_raw"] == "APPLICABLE"
    assert status["symmetry_structure"] == "NOT_APPLICABLE"


def test_load_manifest_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(AnalysisError, match="missing"):
        load_bootstrap_status_from_manifest(tmp_path / "nonexistent.json")


def test_load_manifest_invalid_status_raises(tmp_path: Path) -> None:
    manifest = {
        "model_provenance": {
            "phi": {"bootstrap_status": "UNKNOWN"},
        },
    }
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AnalysisError, match="Invalid bootstrap_status"):
        load_bootstrap_status_from_manifest(p)


def test_load_manifest_no_provenance_raises(tmp_path: Path) -> None:
    manifest = {"arm": "primary_raw", "N": 12}
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AnalysisError, match="model_provenance"):
        load_bootstrap_status_from_manifest(p)
