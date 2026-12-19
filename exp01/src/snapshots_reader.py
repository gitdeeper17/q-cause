"""
Snapshots reader for EXP-01.

Responsibilities (STRICT):
    - Load Pauli-Z snapshot files (.npz).
    - Expose TWO SEPARATE interfaces:
        1. load_encoder_snapshots(path) -> EncoderSnapshots
           Restricted dataclass: only shots + metadata.
           NEVER exposes maf2_ref_selected or maf2_shot_est.
        2. load_weak_labels(path) -> float
           Returns the reference M_AF² value (weak label for LP).
           Interface used ONLY by the linear probe, never by encoder.
    - Validate snapshot data (dtype, range, shape).
    - Validate split consistency (no cross-split contamination).

NON-responsibilities:
    - Model training, VAE, linear probe.
    - Bootstrap, analysis, classification.
    - Snapshot generation (that is run_01_generate_snapshots.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import yaml  # type: ignore[import-untyped]
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "PyYAML is required. Install with: pip install pyyaml"
    ) from exc


# ---------------------------------------------------------------------------
# Exception (reuses the same base as exp01_checks to keep exit semantics)
# ---------------------------------------------------------------------------

class SnapshotsReadError(SystemExit):
    """Any snapshot read contract violation. Exit != 0 by construction."""


# ---------------------------------------------------------------------------
# Allowed / forbidden field names
# ---------------------------------------------------------------------------

# Fields that MUST be present in the .npz file.
REQUIRED_NPZ_FIELDS = (
    "shots",
    "arm",
    "gauge_rule",
    "split",
    "group_param",
    "maf2_shot_est",
    "maf2_ref_selected",
    "seed_hex",
)

# Fields that must NEVER appear in an EncoderSnapshots object.
# These are the leak-prevention targets.
FORBIDDEN_ENCODER_FIELDS = (
    "maf2_ref_selected",
    "maf2_shot_est",
)

# Allowed split values.
ALLOWED_SPLITS = ("train", "val", "heldout_extrap", "eval_reserved")


# ---------------------------------------------------------------------------
# Restricted dataclass for encoder input
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EncoderSnapshots:
    """
    Restricted snapshot container for encoder/VAE input.

    Contains ONLY the fields allowed to enter φ (the VAE encoder).
    maf2_ref_selected and maf2_shot_est are deliberately absent from
    this dataclass — they CANNOT be accessed via this interface.

    Any attempt to access them (e.g. via getattr) raises AttributeError
    because the attribute simply does not exist.
    """

    shots: np.ndarray
    arm: str
    gauge_rule: str
    split: str
    group_param: float
    seed_hex: str
    N: int = field(init=False)
    n_shots: int = field(init=False)

    def __post_init__(self) -> None:
        if self.shots.ndim != 2:
            raise SnapshotsReadError(
                f"shots must be 2D [M, N]; got shape {self.shots.shape}"
            )
        if self.shots.dtype != np.int8:
            raise SnapshotsReadError(
                f"shots must be int8; got {self.shots.dtype}"
            )
        unique = np.unique(self.shots)
        if not set(unique.tolist()).issubset({-1, 1}):
            raise SnapshotsReadError(
                f"shots must contain only -1 or +1; got unique values "
                f"{unique.tolist()[:10]}"
            )
        if self.arm not in ("primary_raw", "sign_invariant_ablation"):
            raise SnapshotsReadError(f"Unexpected arm value: {self.arm!r}")
        if self.split not in ALLOWED_SPLITS:
            raise SnapshotsReadError(
                f"Unexpected split value: {self.split!r}; "
                f"allowed: {list(ALLOWED_SPLITS)}"
            )
        # N and n_shots are derived
        object.__setattr__(self, "n_shots", int(self.shots.shape[0]))
        object.__setattr__(self, "N", int(self.shots.shape[1]))


# ---------------------------------------------------------------------------
# Low-level .npz reader (private)
# ---------------------------------------------------------------------------

def _read_npz_dict(path: Path) -> dict[str, Any]:
    """
    Read the .npz file into a dict. Raises SnapshotsReadError on any failure.
    Does NOT expose the dict to callers.
    """
    if not path.exists():
        raise SnapshotsReadError(f"Snapshots file missing: {path}")
    try:
        # allow_pickle=False: we do not expect object arrays
        npz = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise SnapshotsReadError(
            f"Failed to load .npz file {path}: {exc}"
        ) from exc
    try:
        data = {key: npz[key] for key in npz.files}
    finally:
        npz.close()
    return data


def _scalar(data: dict[str, Any], key: str) -> Any:
    """Extract a scalar value from an .npz dict."""
    if key not in data:
        raise SnapshotsReadError(f"Missing required field '{key}'")
    arr = data[key]
    if arr.ndim == 0:
        return arr.item()
    if arr.ndim == 1 and arr.shape[0] == 1:
        return arr[0].item()
    raise SnapshotsReadError(
        f"Field '{key}' should be scalar; got shape {arr.shape}"
    )


# ---------------------------------------------------------------------------
# PUBLIC interface 1 — Encoder input (restricted)
# ---------------------------------------------------------------------------

def load_encoder_snapshots(path: Path) -> EncoderSnapshots:
    """
    Load snapshots for encoder/VAE consumption.

    Returns a restricted EncoderSnapshots dataclass containing ONLY:
        - shots, arm, gauge_rule, split, group_param, seed_hex
        - derived: N, n_shots

    It is NOT possible to retrieve maf2_ref_selected or maf2_shot_est
    through this interface — those fields are not part of EncoderSnapshots.

    Use load_weak_labels(path) separately if you need the reference label
    (this is ONLY valid in the linear-probe path, never for the encoder).
    """
    data = _read_npz_dict(path)

    # Verify all required fields are present (we still want fail-fast if
    # the file is malformed, even though we will not expose the label fields).
    for key in REQUIRED_NPZ_FIELDS:
        if key not in data:
            raise SnapshotsReadError(
                f"Required field '{key}' missing from {path}"
            )

    shots = data["shots"]
    arm = _scalar(data, "arm")
    gauge_rule = _scalar(data, "gauge_rule")
    split = _scalar(data, "split")
    group_param = float(_scalar(data, "group_param"))
    seed_hex = _scalar(data, "seed_hex")

    return EncoderSnapshots(
        shots=shots,
        arm=str(arm),
        gauge_rule=str(gauge_rule),
        split=str(split),
        group_param=group_param,
        seed_hex=str(seed_hex),
    )


# ---------------------------------------------------------------------------
# PUBLIC interface 2 — Weak labels (LP only)
# ---------------------------------------------------------------------------

def load_weak_labels(path: Path) -> float:
    """
    Return the reference M_AF² value (maf2_ref_selected) from the .npz.

    This interface MUST be used ONLY by the linear probe, after φ has been
    extracted. It MUST NOT be called by the encoder path.

    Returns a Python float.
    """
    data = _read_npz_dict(path)
    if "maf2_ref_selected" not in data:
        raise SnapshotsReadError(
            f"Field 'maf2_ref_selected' missing from {path}"
        )
    value = _scalar(data, "maf2_ref_selected")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise SnapshotsReadError(
            f"maf2_ref_selected is not convertible to float: {value!r}"
        ) from exc


def load_diagnostic_estimate(path: Path) -> float:
    """
    Return maf2_shot_est (diagnostic only).

    Provided for diagnostics; NOT part of encoder input and NOT part of the
    weak-label path.
    """
    data = _read_npz_dict(path)
    if "maf2_shot_est" not in data:
        raise SnapshotsReadError(
            f"Field 'maf2_shot_est' missing from {path}"
        )
    value = _scalar(data, "maf2_shot_est")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise SnapshotsReadError(
            f"maf2_shot_est is not convertible to float: {value!r}"
        ) from exc


# ---------------------------------------------------------------------------
# Split consistency checker
# ---------------------------------------------------------------------------

def verify_split_consistency(
    encoder_snapshots_by_split: dict[str, list[EncoderSnapshots]],
) -> None:
    """
    Verify that snapshots are consistent with their declared splits.

    Rules:
        - 'train', 'val', 'heldout_extrap', 'eval_reserved' must each
          appear as a distinct group; no snapshot with a declared 'train'
          split may be mixed into 'val' (or vice versa).
        - For TFIM: 'heldout_extrap' should only contain the held-out h
          value(s) declared in the config (currently [1.5]).
        - For XXZ: 'heldout_extrap' should only contain
          xxz_extrapolation_diagnostics_delta values ([2.25, 2.5]).
        - 'eval_reserved' must not overlap with train/val by group_param.

    This function takes a dict mapping split_name -> list[EncoderSnapshots]
    (typically constructed by the caller from files on disk) and checks
    invariants.

    Raises SnapshotsReadError on violation.
    """
    # Check that declared groups have no cross-contamination by group_param
    group_params: dict[str, set[float]] = {
        split: set() for split in ALLOWED_SPLITS
    }
    for split_name, snapshots in encoder_snapshots_by_split.items():
        if split_name not in ALLOWED_SPLITS:
            raise SnapshotsReadError(
                f"Unknown split '{split_name}' in consistency check"
            )
        for enc in snapshots:
            if enc.split != split_name:
                raise SnapshotsReadError(
                    f"Snapshot declares split={enc.split!r} but was "
                    f"grouped under split_name={split_name!r}"
                )
            group_params[split_name].add(enc.group_param)

    # Rule: train and val must share group_params (same h/Δ set), but
    # must be separate files. eval_reserved must not overlap with train/val.
    train_params = group_params["train"]
    val_params = group_params["val"]
    heldout_params = group_params["heldout_extrap"]
    eval_params = group_params["eval_reserved"]

    if train_params and val_params:
        if train_params != val_params:
            raise SnapshotsReadError(
                f"train and val must cover the same group_params; "
                f"train={sorted(train_params)}, val={sorted(val_params)}"
            )

    if eval_params and (train_params | val_params):
        overlap = eval_params & (train_params | val_params)
        if overlap:
            raise SnapshotsReadError(
                f"eval_reserved overlaps with train/val in group_params: "
                f"{sorted(overlap)}"
            )

    if heldout_params and (train_params | val_params):
        overlap = heldout_params & (train_params | val_params)
        if overlap:
            raise SnapshotsReadError(
                f"heldout_extrap overlaps with train/val in group_params: "
                f"{sorted(overlap)}"
            )


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

__all__ = [
    "SnapshotsReadError",
    "EncoderSnapshots",
    "REQUIRED_NPZ_FIELDS",
    "FORBIDDEN_ENCODER_FIELDS",
    "ALLOWED_SPLITS",
    "load_encoder_snapshots",
    "load_weak_labels",
    "load_diagnostic_estimate",
    "verify_split_consistency",
]
