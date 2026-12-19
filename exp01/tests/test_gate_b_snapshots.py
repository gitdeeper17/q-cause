"""
Gate B tests — snapshots_reader.py (B01, B03) + supporting helpers.

Covers:
    - B01: Encoder input is snapshots-only; maf2_ref_selected / maf2_shot_est
           are NOT accessible via load_encoder_snapshots.
    - B03: Weak labels are sourced from maf2_ref_selected via a separate
           interface; maf2_shot_est is diagnostic only.
    - Bonus: split consistency (part of B05 pre-check).

Run with:
    python3 -m pytest exp01/tests/test_gate_b_snapshots.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Make exp01/src importable
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from snapshots_reader import (  # noqa: E402
    ALLOWED_SPLITS,
    EncoderSnapshots,
    FORBIDDEN_ENCODER_FIELDS,
    SnapshotsReadError,
    load_diagnostic_estimate,
    load_encoder_snapshots,
    load_weak_labels,
    verify_split_consistency,
)


# ---------------------------------------------------------------------------
# Fixture: write an .npz snapshots file with all required fields
# ---------------------------------------------------------------------------

def _write_npz(
    path: Path,
    *,
    n_shots: int = 10,
    N: int = 12,
    arm: str = "primary_raw",
    gauge_rule: str = "none",
    split: str = "train",
    group_param: float = 1.5,
    maf2_ref_selected: float = 0.25,
    maf2_shot_est: float = 0.24,
    seed_hex: str = "deadbeef",
    rng_seed: int = 0,
) -> None:
    rng = np.random.default_rng(rng_seed)
    shots = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n_shots, N))
    np.savez(
        path,
        shots=shots.astype(np.int8),
        arm=np.array(arm, dtype=str),
        gauge_rule=np.array(gauge_rule, dtype=str),
        split=np.array(split, dtype=str),
        group_param=np.array(group_param, dtype=np.float64),
        maf2_shot_est=np.array(maf2_shot_est, dtype=np.float64),
        maf2_ref_selected=np.array(maf2_ref_selected, dtype=np.float64),
        seed_hex=np.array(seed_hex, dtype=str),
    )


@pytest.fixture
def make_npz(tmp_path: Path):
    counter = {"n": 0}

    def _factory(**kwargs):
        counter["n"] += 1
        path = tmp_path / f"snap_{counter['n']}.npz"
        _write_npz(path, **kwargs)
        return path

    return _factory


# ============================================================================
# B01 — Encoder input is snapshots-only
# ============================================================================

def test_b01_encoder_reads_snapshots_only(make_npz) -> None:
    """
    B01: EncoderSnapshots exposes only allowed fields; maf2_ref_selected
    and maf2_shot_est are NOT accessible via the encoder interface.
    """
    path = make_npz(
        split="train", group_param=1.5,
        maf2_ref_selected=0.42, maf2_shot_est=0.40,
    )
    enc = load_encoder_snapshots(path)

    # --- Allowed fields accessible ---
    assert enc.shots is not None
    assert enc.shots.dtype == np.int8
    assert enc.arm == "primary_raw"
    assert enc.gauge_rule == "none"
    assert enc.split == "train"
    assert enc.group_param == 1.5
    assert enc.seed_hex == "deadbeef"
    assert enc.N == 12
    assert enc.n_shots == 10

    # --- Forbidden fields NOT accessible ---
    for forbidden in FORBIDDEN_ENCODER_FIELDS:
        assert not hasattr(enc, forbidden), (
            f"EncoderSnapshots must not have attribute '{forbidden}'"
        )
        with pytest.raises(AttributeError):
            getattr(enc, forbidden)


# ============================================================================
# B03 — Weak labels are sourced from maf2_ref_selected
# ============================================================================

def test_b03_weak_label_from_ref(make_npz) -> None:
    """
    B03: load_weak_labels returns maf2_ref_selected, NOT maf2_shot_est.
    """
    # Deliberately make ref != shot_est with a large gap
    path = make_npz(maf2_ref_selected=0.55, maf2_shot_est=0.10)

    weak = load_weak_labels(path)
    assert weak == pytest.approx(0.55, abs=1e-12)

    # Diagnostic estimate is accessible via separate interface
    diag = load_diagnostic_estimate(path)
    assert diag == pytest.approx(0.10, abs=1e-12)

    # Ensure the two are NOT interchangeable
    assert weak != diag


def test_b03_weak_label_not_accessible_via_encoder(make_npz) -> None:
    """
    B03 (strengthened): even with maf2_ref_selected present in the .npz,
    the encoder interface must not expose it.
    """
    path = make_npz(maf2_ref_selected=0.77, maf2_shot_est=0.01)
    enc = load_encoder_snapshots(path)

    for forbidden in FORBIDDEN_ENCODER_FIELDS:
        with pytest.raises(AttributeError):
            getattr(enc, forbidden)


# ============================================================================
# Supporting tests for snapshots_reader.py
# ============================================================================

def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(SnapshotsReadError, match="missing"):
        load_encoder_snapshots(tmp_path / "does_not_exist.npz")


def test_missing_required_field_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.npz"
    # Write a file lacking the 'maf2_ref_selected' field
    rng = np.random.default_rng(1)
    np.savez(
        path,
        shots=rng.choice(np.array([-1, 1], dtype=np.int8), size=(10, 12)),
        arm=np.array("primary_raw", dtype=str),
        gauge_rule=np.array("none", dtype=str),
        split=np.array("train", dtype=str),
        group_param=np.array(1.5, dtype=np.float64),
        maf2_shot_est=np.array(0.1, dtype=np.float64),
        seed_hex=np.array("deadbeef", dtype=str),
    )
    with pytest.raises(SnapshotsReadError, match="maf2_ref_selected"):
        load_encoder_snapshots(path)


def test_invalid_shots_value_raises(tmp_path: Path) -> None:
    """Shots values other than {-1, +1} must be rejected."""
    path = tmp_path / "bad_shots.npz"
    np.savez(
        path,
        shots=np.zeros((10, 12), dtype=np.int8),  # zeros are invalid
        arm=np.array("primary_raw", dtype=str),
        gauge_rule=np.array("none", dtype=str),
        split=np.array("train", dtype=str),
        group_param=np.array(1.5, dtype=np.float64),
        maf2_shot_est=np.array(0.1, dtype=np.float64),
        maf2_ref_selected=np.array(0.2, dtype=np.float64),
        seed_hex=np.array("deadbeef", dtype=str),
    )
    with pytest.raises(SnapshotsReadError, match="only -1 or \\+1"):
        load_encoder_snapshots(path)


def test_invalid_split_value_raises(make_npz) -> None:
    path = make_npz(split="unknown_split")
    with pytest.raises(SnapshotsReadError, match="Unexpected split"):
        load_encoder_snapshots(path)


def test_invalid_arm_value_raises(make_npz) -> None:
    path = make_npz(arm="not_an_arm")
    with pytest.raises(SnapshotsReadError, match="Unexpected arm"):
        load_encoder_snapshots(path)


# ============================================================================
# Split consistency — supporting test (part of B05 pre-check)
# ============================================================================

def test_split_consistency_no_overlap(make_npz) -> None:
    """train and val cover same group_params; eval_reserved doesn't overlap."""
    train_paths = [
        make_npz(split="train", group_param=0.5),
        make_npz(split="train", group_param=1.5),
    ]
    val_paths = [
        make_npz(split="val", group_param=0.5),
        make_npz(split="val", group_param=1.5),
    ]
    eval_paths = [
        make_npz(split="eval_reserved", group_param=2.0),
    ]
    by_split = {
        "train": [load_encoder_snapshots(p) for p in train_paths],
        "val": [load_encoder_snapshots(p) for p in val_paths],
        "eval_reserved": [load_encoder_snapshots(p) for p in eval_paths],
        "heldout_extrap": [],
    }
    verify_split_consistency(by_split)  # should not raise


def test_split_consistency_train_val_mismatch(make_npz) -> None:
    """train/val must cover the same group_params."""
    train_paths = [make_npz(split="train", group_param=0.5)]
    val_paths = [make_npz(split="val", group_param=1.5)]  # different
    by_split = {
        "train": [load_encoder_snapshots(p) for p in train_paths],
        "val": [load_encoder_snapshots(p) for p in val_paths],
        "eval_reserved": [],
        "heldout_extrap": [],
    }
    with pytest.raises(SnapshotsReadError, match="same group_params"):
        verify_split_consistency(by_split)


def test_split_consistency_eval_overlap_raises(make_npz) -> None:
    """eval_reserved must not overlap with train/val."""
    train_paths = [make_npz(split="train", group_param=1.5)]
    val_paths = [make_npz(split="val", group_param=1.5)]
    eval_paths = [make_npz(split="eval_reserved", group_param=1.5)]  # overlap
    by_split = {
        "train": [load_encoder_snapshots(p) for p in train_paths],
        "val": [load_encoder_snapshots(p) for p in val_paths],
        "eval_reserved": [load_encoder_snapshots(p) for p in eval_paths],
        "heldout_extrap": [],
    }
    with pytest.raises(SnapshotsReadError, match="overlaps"):
        verify_split_consistency(by_split)


def test_split_consistency_heldout_overlap_raises(make_npz) -> None:
    """heldout_extrap must not overlap with train/val."""
    train_paths = [make_npz(split="train", group_param=1.5)]
    val_paths = [make_npz(split="val", group_param=1.5)]
    heldout_paths = [make_npz(split="heldout_extrap", group_param=1.5)]
    by_split = {
        "train": [load_encoder_snapshots(p) for p in train_paths],
        "val": [load_encoder_snapshots(p) for p in val_paths],
        "eval_reserved": [],
        "heldout_extrap": [load_encoder_snapshots(p) for p in heldout_paths],
    }
    with pytest.raises(SnapshotsReadError, match="overlaps"):
        verify_split_consistency(by_split)
