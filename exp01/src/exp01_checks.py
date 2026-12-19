"""
EXP-01 shared validation helpers — Gate A only (v0.1).

Responsibilities (STRICT):
    - Read exp01_locked.yaml from disk and validate its structure.
    - Extract the first YAML block from checklist_v1_0.md and parse it.
    - Reject DRAFT_TO_LOCK and any __OPEN_*__ placeholder.
    - Provide functions for Gate A (A1–A8) only.
    - Provide `get_minimum_sst() -> None` as a documented gap.

NON-responsibilities (must NOT appear here, now or later):
    - Training, VAE, linear probe, model fitting.
    - Bootstrap resampling or statistical analysis.
    - Snapshot generation, DMRG, ED.
    - Any function that produces a scientific classification.

Design rules:
    - All runtime values are read from YAML, not hard-coded.
    - Any failure raises Exp01CheckError (subclass of SystemExit) → exit != 0.
    - Success of this module is not equivalent to a Gate PASS.
      Gates are marked PASS only after running the corresponding pytest test
      and recording evidence in run_log.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

try:
    import yaml  # type: ignore[import-untyped]
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "PyYAML is required for exp01_checks. Install with: pip install pyyaml"
    ) from exc


# ---------------------------------------------------------------------------
# Exception and constants
# ---------------------------------------------------------------------------

class Exp01CheckError(SystemExit):
    """Any EXP-01 contract violation. Exit != 0 by construction."""


# Constants sourced from Checklist (not YAML) — see test_matrix_v1_0.md.
# These are the only non-YAML constants permitted in this module.
_MINIMUM_COVERAGE_FLOOR = 0.90  # from checklist D01; test D01
_YAML_BLOCK_OPEN = "```yaml"
_YAML_BLOCK_CLOSE = "```"

# Enforcement vocabulary — informational, used in error messages.
_ENFORCEMENT_YAML_CODE = "YAML + Code"
_ENFORCEMENT_CHECKLIST_CODE = "Checklist + Code"


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    """Return hex SHA-256 of a file's bytes."""
    if not path.exists():
        raise Exp01CheckError(f"File missing: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_open_placeholder(value: Any) -> bool:
    """Return True if value is a __OPEN_*__ placeholder string."""
    return isinstance(value, str) and value.startswith("__OPEN_")


def _load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML file, raising Exp01CheckError on any failure."""
    if not path.exists():
        raise Exp01CheckError(f"YAML file missing: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise Exp01CheckError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise Exp01CheckError(f"YAML root is not a mapping in {path}")
    return data


def _require_key(cfg: dict[str, Any], dotted_key: str) -> Any:
    """Return cfg[dotted_key], raising if any segment is missing."""
    node: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(node, dict):
            raise Exp01CheckError(
                f"Key '{dotted_key}' path broken at '{part}': parent is not a mapping"
            )
        if part not in node:
            raise Exp01CheckError(f"Key '{dotted_key}' missing from YAML")
        node = node[part]
    return node


# ---------------------------------------------------------------------------
# Checklist reader
# ---------------------------------------------------------------------------

def extract_first_yaml_block(checklist_path: Path) -> str:
    """
    Extract the first ```yaml ... ``` block from a Markdown checklist.

    Raises Exp01CheckError if:
        - File is missing.
        - No opening ```yaml fence exists.
        - No matching ``` closing fence exists.
        - The block content is empty.
    """
    if not checklist_path.exists():
        raise Exp01CheckError(f"Checklist missing: {checklist_path}")
    text = checklist_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    start: int | None = None
    for i, line in enumerate(lines):
        if line.strip() == _YAML_BLOCK_OPEN:
            start = i
            break
    if start is None:
        raise Exp01CheckError(
            f"No ```yaml block found in {checklist_path}"
        )
    end: int | None = None
    for i in range(start + 1, len(lines)):
        if lines[i].strip() == _YAML_BLOCK_CLOSE:
            end = i
            break
    if end is None:
        raise Exp01CheckError(
            f"Unterminated ```yaml block in {checklist_path}"
        )
    block = "\n".join(lines[start + 1 : end])
    if not block.strip():
        raise Exp01CheckError(f"Empty ```yaml block in {checklist_path}")
    return block


def load_checklist_header(checklist_path: Path) -> dict[str, Any]:
    """
    Load the YAML header block from the checklist and return the contents
    of the ``header:`` key.

    If the block contains a top-level ``header`` mapping, its content is
    returned directly (so callers can do ``header["config_sha256"]``).
    Otherwise the parsed block is returned as-is.
    """
    block = extract_first_yaml_block(checklist_path)
    try:
        parsed = yaml.safe_load(block)
    except yaml.YAMLError as exc:
        raise Exp01CheckError(
            f"Invalid YAML header in {checklist_path}: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise Exp01CheckError(
            f"Checklist YAML header is not a mapping in {checklist_path}"
        )
    if "header" in parsed and isinstance(parsed["header"], dict):
        return parsed["header"]
    return parsed


def load_checklist_yaml_root(checklist_path: Path) -> dict[str, Any]:
    """
    Return the raw parsed content of the checklist's first YAML block
    without unwrapping the ``header`` key. Use this only when access
    to the top-level structure is required.
    """
    block = extract_first_yaml_block(checklist_path)
    try:
        parsed = yaml.safe_load(block)
    except yaml.YAMLError as exc:
        raise Exp01CheckError(
            f"Invalid YAML header in {checklist_path}: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise Exp01CheckError(
            f"Checklist YAML header is not a mapping in {checklist_path}"
        )
    return parsed


def verify_checklist_locked(checklist_path: Path) -> dict[str, Any]:
    """
    Verify that the checklist is LOCKED with all required header fields filled.

    Required:
        - status == "LOCKED"
        - config_sha256 filled (not __OPEN_*__)
        - checklist_sha256 filled (not __OPEN_*__)
        - freeze_date filled (not __OPEN_*__)
        - signed_by.{pi, implementer, reviewer} all filled (not __OPEN_*__)
    """
    header = load_checklist_header(checklist_path)

    status = header.get("status")
    if status != "LOCKED":
        raise Exp01CheckError(
            f"Checklist not LOCKED (status={status!r}); "
            f"DRAFT_TO_LOCK is not runnable."
        )

    for field in ("config_sha256", "checklist_sha256", "freeze_date"):
        value = header.get(field)
        if _is_open_placeholder(value) or not value:
            raise Exp01CheckError(
                f"Checklist header field '{field}' not filled: {value!r}"
            )

    signed_by = header.get("signed_by")
    if not isinstance(signed_by, dict):
        raise Exp01CheckError("Checklist header 'signed_by' is not a mapping")
    for role in ("pi", "implementer", "reviewer"):
        value = signed_by.get(role)
        if _is_open_placeholder(value) or not value:
            raise Exp01CheckError(
                f"Checklist signature '{role}' not filled: {value!r}"
            )

    return header


# ---------------------------------------------------------------------------
# YAML config loader
# ---------------------------------------------------------------------------

def load_locked_config(config_path: Path) -> dict[str, Any]:
    """Load exp01_locked.yaml and validate basic top-level presence."""
    cfg = _load_yaml_file(config_path)
    required_top = (
        "experiment",
        "models",
        "sampling",
        "gauge_rules",
        "representation_phi",
        "linear_probe",
        "critical_point_handling",
        "baselines_spec",
        "statistics",
        "percentile_handling",
        "bootstrap",
        "overall_verdict_rule",
        "seeds",
        "assertions",
        "gate_report_schema",
    )
    for key in required_top:
        if key not in cfg:
            raise Exp01CheckError(
                f"YAML top-level key '{key}' missing from {config_path}"
            )
    return cfg


# ---------------------------------------------------------------------------
# A1 — Config SHA-256 match + checklist LOCKED
# ---------------------------------------------------------------------------

def verify_config_sha256(
    config_path: Path, expected_sha256: str
) -> str:
    """
    A1: Verify config file hash matches the expected value AND that the
    expected value is not a placeholder.

    Does NOT verify checklist lock status — that is verify_checklist_locked's job.
    This function may be called standalone for hash-only checks.
    """
    if _is_open_placeholder(expected_sha256) or not expected_sha256.strip():
        raise Exp01CheckError(
            "config_sha256 is not filled (placeholder or empty)."
        )
    actual = sha256_file(config_path)
    if actual != expected_sha256:
        raise Exp01CheckError(
            f"config_sha256 mismatch: expected {expected_sha256}, got {actual}"
        )
    return actual


# ---------------------------------------------------------------------------
# A2–A4 — Gate Report
# ---------------------------------------------------------------------------

def load_and_verify_gate_report(
    gate_report_path: Path, cfg: dict[str, Any]
) -> dict[str, Any]:
    """
    A2–A4: Validate gate_report.json:
        - File exists and parses as JSON.
        - overall_status in cfg.gate_report_schema.overall_status_values.
        - admitted_sizes non-empty, unique, subset of cfg.models.chain_lengths.
        - If 20 not in admitted_sizes, at least one violation references N=20.
    Returns the parsed report on success.
    """
    if not gate_report_path.exists():
        raise Exp01CheckError(f"gate_report.json missing: {gate_report_path}")
    try:
        report = json.loads(gate_report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise Exp01CheckError(f"Corrupted gate_report.json: {exc}") from exc
    if not isinstance(report, dict):
        raise Exp01CheckError("gate_report.json root is not an object")

    declared_statuses = set(
        _require_key(cfg, "gate_report_schema.overall_status_values")
    )
    status = report.get("overall_status")
    if status not in declared_statuses:
        raise Exp01CheckError(
            f"Unknown gate_report overall_status: {status!r}; "
            f"declared: {sorted(declared_statuses)}"
        )

    # Only these statuses authorize downstream execution.
    # INVALID is a declared status but does not authorize anything.
    runnable_statuses = {"PASS", "PASS_WITH_N20_EXCLUDED"}
    if status not in runnable_statuses:
        raise Exp01CheckError(
            f"gate_report overall_status={status!r} does not authorize "
            f"execution. Runnable statuses: {sorted(runnable_statuses)}."
        )

    allowed_sizes = set(_require_key(cfg, "models.chain_lengths"))
    admitted = report.get("admitted_sizes")
    if not isinstance(admitted, list) or not admitted:
        raise Exp01CheckError("gate_report admitted_sizes must be a non-empty list")
    if len(admitted) != len(set(admitted)):
        raise Exp01CheckError(f"gate_report admitted_sizes has duplicates: {admitted}")
    if not set(admitted).issubset(allowed_sizes):
        raise Exp01CheckError(
            f"admitted_sizes outside chain_lengths {sorted(allowed_sizes)}: {admitted}"
        )

    if 20 not in admitted:
        violations = report.get("violations", [])
        if not isinstance(violations, list):
            raise Exp01CheckError("gate_report violations must be a list")
        has_n20 = any("20" in json.dumps(v) for v in violations)
        if not has_n20:
            raise Exp01CheckError(
                "N=20 excluded from admitted_sizes without documented violation "
                "referencing N=20."
            )

    return report


# ---------------------------------------------------------------------------
# A5 — Bootstrap budget
# ---------------------------------------------------------------------------

def verify_bootstrap_budget(cfg: dict[str, Any]) -> None:
    """A5: gate_resamples and primary_analysis_resamples must both equal 5000."""
    gate_n = _require_key(cfg, "bootstrap.gate_resamples")
    primary_n = _require_key(cfg, "bootstrap.primary_analysis_resamples")
    if gate_n != 5000 or primary_n != 5000:
        raise Exp01CheckError(
            f"Bootstrap resamples must both equal 5000 "
            f"(got gate={gate_n}, primary={primary_n})."
        )


# ---------------------------------------------------------------------------
# A6 — CLI bootstrap override rejection
# ---------------------------------------------------------------------------

def parse_04_cli_args(argv: list[str]) -> argparse.Namespace:
    """
    A6: Parse 04 CLI arguments. Rejects --bootstrap-resamples explicitly.

    Required: --config, --gate-report, --out-dir.
    Any unknown argument raises Exp01CheckError.
    Presence of --bootstrap-resamples (any value) raises Exp01CheckError.
    """
    parser = argparse.ArgumentParser(
        prog="run_04_analyze_results.py",
        add_help=True,
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--gate-report", required=True)
    parser.add_argument("--out-dir", required=True)
    # Registered only so we can produce a targeted error message.
    parser.add_argument(
        "--bootstrap-resamples",
        nargs="?",
        const="FORBIDDEN",
        default=None,
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        # argparse already exits non-zero on unknown args; wrap for clarity.
        raise Exp01CheckError(f"Invalid CLI invocation: {exc}") from exc
    if args.bootstrap_resamples is not None:
        raise Exp01CheckError(
            "Forbidden CLI override: --bootstrap-resamples is read-only from YAML."
        )
    return args


# ---------------------------------------------------------------------------
# A7 — Critical point policy
# ---------------------------------------------------------------------------

def verify_critical_point_policy(cfg: dict[str, Any]) -> None:
    """A7: critical_point_handling must equal 'diagnostic_only'."""
    policy = cfg.get("critical_point_handling")
    if policy != "diagnostic_only":
        raise Exp01CheckError(
            f"critical_point_handling must be 'diagnostic_only', got {policy!r}."
        )


# ---------------------------------------------------------------------------
# A8 — Baselines spec completeness
# ---------------------------------------------------------------------------

_REQUIRED_BASELINE_SUBKEYS: dict[str, set[str]] = {
    "zz_raw": {"features", "n_features_per_N"},
    "symmetry_structure": {
        "model",
        "features",
        "component_diagnostics",
    },
    "random_phi": {"match", "same_aggregation"},
    "target_trained_oracle": {"role", "included_in_holm_family"},
}


def verify_baselines_spec(cfg: dict[str, Any]) -> None:
    """A8: Verify all required baseline subkeys are present."""
    spec = cfg.get("baselines_spec")
    if not isinstance(spec, dict):
        raise Exp01CheckError("baselines_spec missing or not a mapping.")
    for baseline, required in _REQUIRED_BASELINE_SUBKEYS.items():
        section = spec.get(baseline)
        if not isinstance(section, dict):
            raise Exp01CheckError(f"baselines_spec.{baseline} missing.")
        missing = required - set(section.keys())
        if missing:
            raise Exp01CheckError(
                f"baselines_spec.{baseline} missing subkeys: {sorted(missing)}"
            )


# ---------------------------------------------------------------------------
# Documented gap — minimum_sst (used by test E02 → BLOCKED)
# ---------------------------------------------------------------------------

def get_minimum_sst() -> float | None:
    """
    Return the pre-registered minimum SST threshold for EXP-01.

    CURRENT STATE: unresolved. No YAML key, no Checklist value.

    Returns None. Test E02 must report BLOCKED when this returns None.
    Do NOT substitute a default value here.
    """
    return None


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

__all__ = [
    "Exp01CheckError",
    "sha256_file",
    "extract_first_yaml_block",
    "load_checklist_header",
    "load_checklist_yaml_root",
    "verify_checklist_locked",
    "load_locked_config",
    "verify_config_sha256",
    "load_and_verify_gate_report",
    "verify_bootstrap_budget",
    "parse_04_cli_args",
    "verify_critical_point_policy",
    "verify_baselines_spec",
    "get_minimum_sst",
]
