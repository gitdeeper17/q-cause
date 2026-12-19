"""
Shared pytest fixtures for EXP-01 Gate A tests (and downstream gates).

Design rules:
    - `_full_config_dict()` mirrors exp01_locked.yaml literally (15 top-level
      keys, real values). Test-specific mutations are applied by individual
      fixtures, never baked into the base dict.
    - `make_checklist_locked()` produces a copy of the real Checklist with
      status LOCKED and all header fields filled with internally consistent
      values (config_sha256 matches the real YAML, checklist_sha256 matches
      the canonicalized content).
    - `make_gate_report()` produces a report that follows the actual
      gate_report_schema declared in exp01_locked.yaml. No invented fields.
    - No import side effects beyond adding exp01/src to sys.path relative to
      this file's location.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

import pytest


# ---------------------------------------------------------------------------
# Make exp01_checks importable without requiring an editable install
# ---------------------------------------------------------------------------

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from exp01_checks import (  # noqa: E402
    Exp01CheckError,
    load_checklist_header,
    parse_04_cli_args,
    sha256_file,
)


# ---------------------------------------------------------------------------
# Constants that must match exp01_locked.yaml and the real Checklist
# ---------------------------------------------------------------------------

# SHA-256 of the actual exp01/config/exp01_locked.yaml on disk.
_REAL_CONFIG_SHA256 = (
    "d6a0cf7df18d73ccaa7da9916710cdeb98a161dcb0934ad70edae070198cc7a7"
)

# Path to the real locked configuration (used by fixtures that need
# to compute the real SHA-256).
_REAL_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "exp01_locked.yaml"
)

# Path to the real Checklist (used by make_checklist_locked / _draft).
_REAL_CHECKLIST_PATH = (
    Path(__file__).resolve().parent.parent / "docs" / "checklist_v1_0.md"
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _full_config_dict(
    *,
    boot_primary: int = 5000,
    boot_gate: int = 5000,
    critical_point_handling: str = "diagnostic_only",
    chain_lengths: list[int] | None = None,
    overall_status_values: list[str] | None = None,
    drop_baseline_key: str | None = None,
    drop_top_key: str | None = None,
) -> dict[str, Any]:
    """
    Build a full config dict matching exp01_locked.yaml's structure.

    All 15 top-level keys are present by default. Test-specific mutations
    are applied via the keyword arguments — no extra keys are added beyond
    what the real YAML contains.
    """
    cfg: dict[str, Any] = {
        "experiment": {
            "id": "EXP-01",
            "version": "1.0-locked",
            "title": (
                "Unsupervised Latent Structure of TFIM Snapshots and "
                "Target-Side Probing on 1D XXZ (Bounded Internal "
                "Extrapolation)"
            ),
            "umbrella": "Q-CAUSE",
            "outcome_classes": [
                "Positive",
                "Strong negative",
                "Inconclusive",
                "Invalid",
            ],
        },
        "models": {
            "boundary_conditions": "PBC",
            "chain_lengths": chain_lengths or [12, 16, 20],
            "tfim_train_val_h": [0.5, 0.9, 1.0, 1.1],
            "tfim_heldout_h": [1.5],
            "xxz_train_grid_delta": [
                0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0,
            ],
            "xxz_extrapolation_diagnostics_delta": [2.25, 2.5],
        },
        "sampling": {
            "shots_train_val": 2000,
            "shots_eval_reserved": 1000,
            "arms": ["primary_raw", "sign_invariant_ablation"],
            "dmrg_chi_grid": [64, 128, 256, 512],
            "dmrg_maf2_diff_max": 0.01,
            "maf2_gate_alpha": 0.01,
        },
        "gauge_rules": {
            "tfim": {
                "formula": "sign(sum_i Z_i)",
                "zero_sum_policy": "keep_raw",
            },
            "xxz": {
                "formula": "sign(sum_i (-1)^i Z_i)",
                "zero_sum_policy": "keep_raw",
                "note_at_delta_zero": (
                    "procedural only; no physical Neel order at Delta=0"
                ),
            },
        },
        "representation_phi": {
            "type": "vae_unsupervised",
            "latent_dim_candidates": [2, 4, 8],
            "random_phi_matched_params": True,
            "training_split": "tfim_train_only",
            "validation_split": "tfim_val_only",
            "note": (
                "no maf2_ref_selected or maf2_shot_est in phi input"
            ),
        },
        "linear_probe": {
            "input_restriction": "phi_s_only",
            "aggregation_unit_eval": "delta_mean",
            "loo_folds": 9,
            "nested_cv_folds": 3,
            "max_trainable_params": 256,
            "weak_label_source": "maf2_ref_selected",
            "note_max_trainable_params": (
                "safety ceiling; not binding for our baselines"
            ),
        },
        "critical_point_handling": critical_point_handling,
        "baselines_spec": {
            "zz_raw": {
                "features": "per_snapshot_nn_correlations",
                "n_features_per_N": {"12": 11, "16": 15, "20": 19},
            },
            "symmetry_structure": {
                "model": "single_ridge_regression",
                "features": [
                    "uniform_z2",
                    "staggered_z2",
                    "S0",
                    "S_pi",
                    "translation_breaking",
                ],
                "component_diagnostics": True,
            },
            "random_phi": {
                "match": "encoder_only",
                "same_aggregation": True,
            },
            "target_trained_oracle": {
                "role": "upper_reference_only",
                "included_in_holm_family": False,
            },
        },
        "statistics": {
            "r2_floor": 0.50,
            "strong_negative_r2_ceiling": 0.25,
            "bonferroni_alpha": 0.01,
            "family_size": 3,
            "family_members": [
                "random_phi", "zz_raw", "symmetry_structure",
            ],
            "ci_level_per_comparison": 0.996667,
            "tail_quantile_lower": 0.003333,
            "tail_quantile_upper": 0.996667,
        },
        "percentile_handling": {
            "method": "percentile_one_sided_lower",
            "fwer_claim": (
                "Bonferroni-adjusted percentile-bootstrap decision rule "
                "(NOT formal FWER proof)"
            ),
            "documented_caveats": [
                "Tail at 0.333% holds ~16-17 bootstrap replicates; "
                "operational not coverage-proof",
                "Near-symmetry of DeltaR2 bootstrap distributions is an "
                "empirical check, not assumed",
            ],
            "prohibited_alternatives": [
                "BC",
                "BCa",
                "bootstrap_fraction_pvalue",
                "symmetric_percentile_interval",
            ],
            "empirical_symmetry_check": {
                "required": True,
                "where": "summary_{arm}_N{N}.json",
                "metrics": [
                    "skewness", "kurtosis", "bc_lower_gap", "bca_lower_gap",
                ],
                "flag_thresholds": {
                    "skew_abs_max": 0.5,
                    "bc_gap_ratio_max": 0.05,
                },
                "flag_name": "distributional_caution",
            },
            "exploratory_sensitivity": {
                "label": "exploratory_only_not_decisional",
                "methods": ["BC", "BCa_with_delta_jackknife"],
            },
        },
        "bootstrap": {
            "pipeline_test_resamples": 200,
            "gate_resamples": boot_gate,
            "primary_analysis_resamples": boot_primary,
            "cli_max_delta_from_config": 0,
            "paired_by_construction": True,
            "producer": "run_03_train_phi_and_lp.py",
            "consumer": "run_04_analyze_results.py",
        },
        "overall_verdict_rule": {
            "three_admitted_sizes": (
                "Positive if at least 2 of 3 are Positive"
            ),
            "two_admitted_sizes": (
                "Positive only if both are Positive"
            ),
            "one_admitted_size": "Insufficient admitted sizes",
            "zero_admitted_sizes": "Invalid experiment",
        },
        "seeds": {
            "master": 20261218,
            "data_gen": 1001,
            "vae_train": 2002,
            "probe_loo": 3003,
            "bootstrap": 4004,
        },
        "assertions": {
            "forbid_test_in_val_gates": True,
            "forbid_post_hoc_threshold_edit": True,
            "require_gate_pass_before_training": True,
            "forbid_cli_bootstrap_override": True,
            "forbid_bc_bca_in_decision_path": True,
            "require_checklist_locked_before_run": True,
        },
        "gate_report_schema": {
            "admitted_for_sampling_from_ref": True,
            "admitted_for_training": [],
            "overall_status_values": (
                overall_status_values
                or ["PASS", "PASS_WITH_N20_EXCLUDED", "INVALID"]
            ),
        },
    }

    if drop_baseline_key is not None:
        cfg["baselines_spec"].pop(drop_baseline_key, None)
    if drop_top_key is not None:
        cfg.pop(drop_top_key, None)

    return cfg


def _write_config_yaml(path: Path, data: dict[str, Any]) -> str:
    """
    Write a config dict as YAML and return its SHA-256.

    We serialize as JSON (valid YAML) to keep ordering deterministic without
    requiring PyYAML's dumper.
    """
    text = json.dumps(data, indent=2, sort_keys=False)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_checklist_markdown(
    *,
    status: str = "DRAFT_TO_LOCK",
    config_sha256: str = _REAL_CONFIG_SHA256,
    checklist_sha256: str = "__OPEN_UNTIL_LOCK__",
    freeze_date: str = "__OPEN_UNTIL_LOCK__",
    signed_by: dict[str, str] | None = None,
) -> str:
    """
    Produce a minimal-but-structurally-valid Checklist Markdown.

    The first ```yaml``` block contains the header mapping (matching the
    real Checklist's structure). Additional sections are placeholders but
    keep the document recognizable.
    """
    if signed_by is None:
        signed_by = {
            "pi": "__OPEN_UNTIL_LOCK__",
            "implementer": "__OPEN_UNTIL_LOCK__",
            "reviewer": "__OPEN_UNTIL_LOCK__",
        }
    header_block = {
        "header": {
            "experiment_id": "EXP-01",
            "version": "1.0-checklist-final-format",
            "status": status,
            "config_path": "exp01/config/exp01_locked.yaml",
            "config_sha256": config_sha256,
            "checklist_sha256": checklist_sha256,
            "freeze_date": freeze_date,
            "multiple_testing": "bonferroni_percentile_one_sided_99.6667",
            "signed_by": signed_by,
            "gate_status_at_authoring": {
                "A": "PENDING",
                "B": "PENDING",
                "C": "PENDING",
                "D": "PENDING",
                "E": "PENDING",
            },
        }
    }
    header_yaml = json.dumps(header_block, indent=2, sort_keys=False)

    return (
        "# EXP-01 Pre-execution Checklist v1.0\n"
        "\n"
        "## Header\n"
        "\n"
        "```yaml\n"
        f"{header_yaml}\n"
        "```\n"
        "\n"
        "## End of fixture-generated checklist\n"
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def make_config(tmp_path: Path) -> Callable[..., Path]:
    """
    Fixture: write an exp01_locked.yaml-shaped file to tmp_path.

    Returns the path. Keyword args are passed to _full_config_dict to
    produce a specific test case (bootstrap 200, wrong critical handling,
    missing baseline subkey, etc.).
    """
    counter = {"n": 0}

    def _factory(**kwargs: Any) -> Path:
        counter["n"] += 1
        cfg_path = tmp_path / f"exp01_contract_{counter['n']}.yaml"
        data = _full_config_dict(**kwargs)
        _write_config_yaml(cfg_path, data)
        return cfg_path

    return _factory


@pytest.fixture
def make_config_and_hash(tmp_path: Path) -> Callable[..., tuple[Path, str]]:
    """
    Fixture: create a config file and return (path, hash_to_check).

    Options:
        match_hash: if True, return the real SHA-256; if False, return a
                    deliberately wrong hash.
        placeholder: if True, return the __OPEN_*__ placeholder string.
    """
    counter = {"n": 0}

    def _factory(
        *,
        match_hash: bool = True,
        placeholder: bool = False,
    ) -> tuple[Path, str]:
        counter["n"] += 1
        cfg_path = tmp_path / f"exp01_hash_{counter['n']}.yaml"
        data = _full_config_dict()
        actual = _write_config_yaml(cfg_path, data)
        if placeholder:
            return cfg_path, "__OPEN_UNTIL_YAML_IS_FINAL__"
        if match_hash:
            return cfg_path, actual
        return cfg_path, "0" * 64

    return _factory


@pytest.fixture
def make_gate_report(tmp_path: Path) -> Callable[..., Path]:
    """
    Fixture: write a gate_report.json shaped to match gate_report_schema.

    Schema fields honored:
        - overall_status: one of the allowed values (or deliberately wrong).
        - admitted_sizes: subset of {12, 16, 20}.
        - violations: list of dicts (optionally referencing N=20).
        - corrupt: if True, write invalid JSON to trigger a parse error.

    Returns the path.
    """
    counter = {"n": 0}

    def _factory(
        *,
        status: str = "PASS",
        admitted_sizes: list[int] | None = None,
        violations: list[dict[str, Any]] | None = None,
        corrupt: bool = False,
    ) -> Path:
        counter["n"] += 1
        report_path = tmp_path / f"gate_report_{counter['n']}.json"

        if corrupt:
            report_path.write_text("{not-valid-json", encoding="utf-8")
            return report_path

        payload = {
            "overall_status": status,
            "admitted_sizes": (
                [12, 16, 20] if admitted_sizes is None else admitted_sizes
            ),
            "violations": [] if violations is None else violations,
        }
        report_path.write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        return report_path

    return _factory


@pytest.fixture
def make_checklist_locked(tmp_path: Path) -> Callable[..., Path]:
    """
    Fixture: write a Checklist file with status=LOCKED and all header
    fields filled with internally consistent values.

    - config_sha256 matches the real exp01_locked.yaml (if it exists),
      otherwise falls back to the recorded hash from the Checklist.
    - checklist_sha256 is computed after writing (placed in the file via a
      two-pass write: first pass with placeholder, then replace with the
      computed value, then recompute; the recorded value matches the final
      content).
    - freeze_date is a fixed date.
    - signed_by has all three roles filled with non-placeholder strings.

    Returns the path.
    """
    counter = {"n": 0}

    def _factory(
        *,
        config_sha256: str | None = None,
        freeze_date: str = "2026-12-18",
        signed_by: dict[str, str] | None = None,
        override_status: str = "LOCKED",
    ) -> Path:
        counter["n"] += 1
        checklist_path = tmp_path / f"checklist_locked_{counter['n']}.md"

        # Determine config_sha256: use real YAML if available
        if config_sha256 is None:
            if _REAL_CONFIG_PATH.exists():
                config_sha256 = sha256_file(_REAL_CONFIG_PATH)
            else:
                config_sha256 = _REAL_CONFIG_SHA256

        if signed_by is None:
            signed_by = {
                "pi": "Samir Baladi",
                "implementer": "Samir Baladi",
                "reviewer": "Samir Baladi",
            }

        # Pass 1: write with a placeholder for checklist_sha256
        placeholder = "CHECKSUM_PLACEHOLDER"
        text = _make_checklist_markdown(
            status=override_status,
            config_sha256=config_sha256,
            checklist_sha256=placeholder,
            freeze_date=freeze_date,
            signed_by=signed_by,
        )
        checklist_path.write_text(text, encoding="utf-8")

        # Pass 2: compute canonical hash (with placeholder present),
        # then substitute the real value.
        canonical_bytes = checklist_path.read_bytes()
        canonical_sha = hashlib.sha256(canonical_bytes).hexdigest()
        text = text.replace(placeholder, canonical_sha)
        checklist_path.write_text(text, encoding="utf-8")

        return checklist_path

    return _factory


@pytest.fixture
def make_checklist_draft(tmp_path: Path) -> Callable[..., Path]:
    """
    Fixture: write a Checklist file with status=DRAFT_TO_LOCK and
    __OPEN_*__ placeholders in all signature / date / hash fields.

    Returns the path.
    """
    counter = {"n": 0}

    def _factory(
        *,
        status: str = "DRAFT_TO_LOCK",
        config_sha256: str = _REAL_CONFIG_SHA256,
    ) -> Path:
        counter["n"] += 1
        checklist_path = tmp_path / f"checklist_draft_{counter['n']}.md"
        text = _make_checklist_markdown(
            status=status,
            config_sha256=config_sha256,
            checklist_sha256="__OPEN_UNTIL_LOCK__",
            freeze_date="__OPEN_UNTIL_LOCK__",
            signed_by={
                "pi": "__OPEN_UNTIL_LOCK__",
                "implementer": "__OPEN_UNTIL_LOCK__",
                "reviewer": "__OPEN_UNTIL_LOCK__",
            },
        )
        checklist_path.write_text(text, encoding="utf-8")
        return checklist_path

    return _factory


@pytest.fixture
def run_04_cli() -> Callable[[list[str]], Any]:
    """
    Fixture: expose parse_04_cli_args so tests can exercise the real
    CLI-parsing contract without a subprocess.
    """
    return parse_04_cli_args
