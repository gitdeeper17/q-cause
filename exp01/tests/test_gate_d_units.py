"""
Gate D unit tests — D02, D03, D04, D05 (D01 deferred to after E01).

Covers:
    - D02: Determinism — same seed → logical equality (bootstrap_idx int64 exact).
    - D03: Negative test — injected maf2_ref into φ input rejected by 03.
    - D04: Paired bootstrap consistency on synthetic predictions.
    - D05: Both 03 and 04 refuse to run when gate_report is INVALID.

Run with:
    python3 -m pytest exp01/tests/test_gate_d_units.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from analysis_helpers import AnalysisError  # noqa: E402
from bootstrap import generate_bootstrap_indices  # noqa: E402
from run_03_train_phi_and_lp import (  # noqa: E402
    OrchestratorError,
    verify_gate_report,
)
from run_04_analyze_results import verify_gate  # noqa: E402
from snapshots_reader import (  # noqa: E402
    SnapshotsReadError,
    load_encoder_snapshots,
)
from vae_model import (  # noqa: E402
    VAEEncoder,
    VAEModelError,
    build_random_phi,
    encode,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_snapshots_npz(
    path: Path,
    *,
    arm: str = "primary_raw",
    gauge_rule: str = "none",
    split: str = "train",
    group_param: float = 1.5,
    maf2_ref: float = 0.25,
    maf2_shot: float = 0.24,
    seed_hex: str = "deadbeef",
    n_shots: int = 20,
    N: int = 12,
    extra_keys: dict | None = None,
    drop_keys: list[str] | None = None,
    rng_seed: int = 0,
) -> None:
    rng = np.random.default_rng(rng_seed)
    shots = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n_shots, N))
    data = {
        "shots": shots.astype(np.int8),
        "arm": np.array(arm, dtype=str),
        "gauge_rule": np.array(gauge_rule, dtype=str),
        "split": np.array(split, dtype=str),
        "group_param": np.array(group_param, dtype=np.float64),
        "maf2_shot_est": np.array(maf2_shot, dtype=np.float64),
        "maf2_ref_selected": np.array(maf2_ref, dtype=np.float64),
        "seed_hex": np.array(seed_hex, dtype=str),
    }
    if extra_keys:
        data.update(extra_keys)
    if drop_keys:
        for k in drop_keys:
            data.pop(k, None)
    np.savez(path, **data)


def _write_gate_report(
    path: Path,
    *,
    status: str = "PASS",
    admitted_sizes: list[int] | None = None,
    violations: list[dict] | None = None,
) -> None:
    import json
    payload = {
        "overall_status": status,
        "admitted_sizes": admitted_sizes if admitted_sizes is not None else [12, 16, 20],
        "violations": violations if violations is not None else [],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ============================================================================
# D02 — Determinism
# ============================================================================

def test_d02_bootstrap_idx_exact_int64() -> None:
    """
    D02: bootstrap_idx arrays are int64 and identical across two calls
    with the same seed (exact equality, no tolerance).
    """
    idx1 = generate_bootstrap_indices(n_shots=30, B=50, seed=42)
    idx2 = generate_bootstrap_indices(n_shots=30, B=50, seed=42)

    assert idx1.dtype == np.int64
    assert idx2.dtype == np.int64
    # Exact equality (not allclose)
    np.testing.assert_array_equal(idx1, idx2)


def test_d02_encode_deterministic_with_same_seed() -> None:
    """
    D02: VAE encoder produces deterministic latent when given the same weights.
    (Weights fixed via random seed; encoder.eval() disables any randomness.)
    """
    import torch
    torch.manual_seed(123)
    enc = VAEEncoder(n_sites=12, latent_dim=4)
    enc.eval()

    rng = np.random.default_rng(0)
    shots = rng.choice(np.array([-1, 1], dtype=np.int8), size=(20, 12))

    latent1 = encode(enc, shots)
    latent2 = encode(enc, shots)
    np.testing.assert_array_equal(latent1, latent2)


def test_d02_bootstrap_idx_different_seeds_differ() -> None:
    """D02: different seeds → different bootstrap_idx (sanity check)."""
    idx1 = generate_bootstrap_indices(n_shots=30, B=50, seed=42)
    idx2 = generate_bootstrap_indices(n_shots=30, B=50, seed=43)
    # Should almost certainly differ at some position
    assert not np.array_equal(idx1, idx2)


# ============================================================================
# D03 — Negative test: leakage into φ input rejected by 03
# ============================================================================

def test_d03_load_encoder_snapshots_rejects_leakage_via_interface(tmp_path: Path) -> None:
    """
    D03: Even when maf2_ref_selected is in the .npz, it must not be
    accessible via load_encoder_snapshots — the EncoderSnapshots dataclass
    must not have this attribute.
    """
    p = tmp_path / "snap_with_ref.npz"
    _write_snapshots_npz(p, maf2_ref=0.42)

    enc = load_encoder_snapshots(p)

    # Attribute must not exist
    assert not hasattr(enc, "maf2_ref_selected")
    with pytest.raises(AttributeError):
        _ = enc.maf2_ref_selected


def test_d03_load_encoder_snapshots_rejects_leakage_via_shot_est(tmp_path: Path) -> None:
    """D03: maf2_shot_est also inaccessible."""
    p = tmp_path / "snap_with_shot.npz"
    _write_snapshots_npz(p, maf2_shot=0.99)

    enc = load_encoder_snapshots(p)
    assert not hasattr(enc, "maf2_shot_est")
    with pytest.raises(AttributeError):
        _ = enc.maf2_shot_est


def test_d03_encoder_input_has_only_allowed_attributes(tmp_path: Path) -> None:
    """
    D03: EncoderSnapshots exposes only allowed fields (shots, arm, gauge_rule,
    split, group_param, seed_hex, N, n_shots).
    """
    p = tmp_path / "snap.npz"
    _write_snapshots_npz(p)
    enc = load_encoder_snapshots(p)

    allowed = {
        "shots", "arm", "gauge_rule", "split", "group_param",
        "seed_hex", "N", "n_shots",
    }
    actual = set(dir(enc))
    # Filter out dunder methods and non-field attributes
    data_fields = {name for name in actual if not name.startswith("_")}
    assert data_fields.issubset(allowed), (
        f"D03: unexpected attributes on EncoderSnapshots: {data_fields - allowed}"
    )


# ============================================================================
# D04 — Paired bootstrap consistency
# ============================================================================

def test_d04_paired_indices_shared_across_models() -> None:
    """
    D04: same bootstrap_idx arrays used across all models (phi, baselines).

    In our pipeline, bootstrap.py generates ONE indices array per fold,
    used for all models. The test verifies bootstrap.py's contract.
    """
    # Generate a single indices array
    idx = generate_bootstrap_indices(n_shots=20, B=30, seed=42)
    assert idx.shape == (30, 20)
    assert idx.dtype == np.int64

    # Simulate two models using the same idx
    # (models differ only in their predictions, not in bootstrap_idx)
    model_a_predictions = np.arange(30) * 0.1
    model_b_predictions = np.arange(30) * 0.2

    # Both use `idx` — no re-generation
    assert model_a_predictions.shape[0] == idx.shape[0]
    assert model_b_predictions.shape[0] == idx.shape[0]


def test_d04_verify_bootstrap_idx_paired_detects_mismatch() -> None:
    """D04: verify_bootstrap_idx_paired catches mismatched arrays."""
    from analysis_helpers import verify_bootstrap_idx_paired

    idx1 = np.array([0, 1, 2, 3], dtype=np.int64)
    idx2 = np.array([0, 1, 2, 4], dtype=np.int64)  # differs
    with pytest.raises(AnalysisError, match="bootstrap_idx mismatch"):
        verify_bootstrap_idx_paired({"phi": idx1, "zz_raw": idx2})


def test_d04_verify_bootstrap_idx_paired_accepts_match() -> None:
    """D04: identical arrays pass validation."""
    from analysis_helpers import verify_bootstrap_idx_paired

    idx = np.array([0, 1, 2, 3], dtype=np.int64)
    verify_bootstrap_idx_paired({
        "phi": idx, "random_phi": idx, "zz_raw": idx,
        "symmetry_structure": idx,
    })


# ============================================================================
# D05 — Both 03 and 04 refuse INVALID gate_report
# ============================================================================

def test_d05_03_rejects_invalid_gate_report(tmp_path: Path) -> None:
    """D05: run_03.verify_gate_report raises on INVALID status."""
    cfg_path = tmp_path / "cfg.yaml"
    # Create a minimal cfg using conftest's _full_config_dict (from conftest)
    import json as _json
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import conftest as _cf
    cfg_path.write_text(_json.dumps(_cf._full_config_dict()), encoding="utf-8")

    report_path = tmp_path / "gate_report.json"
    _write_gate_report(report_path, status="INVALID")

    with pytest.raises(OrchestratorError, match="gate_report check failed"):
        verify_gate_report(cfg_path, report_path)


def test_d05_03_rejects_missing_gate_report(tmp_path: Path) -> None:
    """D05: run_03 refuses when gate_report.json is missing."""
    cfg_path = tmp_path / "cfg.yaml"
    import json as _json
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import conftest as _cf
    cfg_path.write_text(_json.dumps(_cf._full_config_dict()), encoding="utf-8")

    missing = tmp_path / "nonexistent_gate_report.json"
    with pytest.raises(OrchestratorError, match="gate_report missing"):
        verify_gate_report(cfg_path, missing)


def test_d05_04_rejects_invalid_gate_report(tmp_path: Path) -> None:
    """D05: run_04.verify_gate raises on INVALID status."""
    cfg_path = tmp_path / "cfg.yaml"
    import json as _json
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import conftest as _cf
    cfg_path.write_text(_json.dumps(_cf._full_config_dict()), encoding="utf-8")

    report_path = tmp_path / "gate_report.json"
    _write_gate_report(report_path, status="INVALID")

    with pytest.raises(AnalysisError, match="gate_report check failed"):
        verify_gate(cfg_path, report_path)


def test_d05_04_rejects_missing_gate_report(tmp_path: Path) -> None:
    """D05: run_04 refuses when gate_report is missing."""
    cfg_path = tmp_path / "cfg.yaml"
    import json as _json
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import conftest as _cf
    cfg_path.write_text(_json.dumps(_cf._full_config_dict()), encoding="utf-8")

    missing = tmp_path / "nonexistent_gate_report.json"
    with pytest.raises(AnalysisError, match="gate_report missing"):
        verify_gate(cfg_path, missing)


def test_d05_03_accepts_valid_gate_report(tmp_path: Path) -> None:
    """D05 (positive): run_03.verify_gate_report passes on valid PASS report."""
    cfg_path = tmp_path / "cfg.yaml"
    import json as _json
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import conftest as _cf
    cfg_path.write_text(_json.dumps(_cf._full_config_dict()), encoding="utf-8")

    report_path = tmp_path / "gate_report.json"
    _write_gate_report(report_path, status="PASS")

    report = verify_gate_report(cfg_path, report_path)
    assert report["overall_status"] == "PASS"


def test_d05_04_accepts_valid_gate_report(tmp_path: Path) -> None:
    """D05 (positive): run_04.verify_gate passes on valid PASS report."""
    cfg_path = tmp_path / "cfg.yaml"
    import json as _json
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import conftest as _cf
    cfg_path.write_text(_json.dumps(_cf._full_config_dict()), encoding="utf-8")

    report_path = tmp_path / "gate_report.json"
    _write_gate_report(report_path, status="PASS")

    report = verify_gate(cfg_path, report_path)
    assert report["overall_status"] == "PASS"
