"""
Gate A tests — Config & Data Integrity (8 items: A1–A8).

Each test calls the REAL functions from exp01_checks (not reimplementations).
Fixtures come from conftest.py.

Run with:
    cd /storage/emulated/0/Download/Q-CAUSE
    python3 -m pytest exp01/tests/test_gate_a_config_data.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Ensure exp01_checks is importable (mirror conftest.py behavior)
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from exp01_checks import (  # noqa: E402
    Exp01CheckError,
    load_and_verify_gate_report,
    load_locked_config,
    parse_04_cli_args,
    sha256_file,
    verify_baselines_spec,
    verify_bootstrap_budget,
    verify_config_sha256,
    verify_critical_point_policy,
)


# ============================================================================
# A1 — Config SHA-256 match
# ============================================================================

def test_a1_config_sha256_match(make_config_and_hash) -> None:
    """A1: verify_config_sha256 passes on match, fails on mismatch/placeholder."""
    # --- Match ---
    cfg_path, valid_hash = make_config_and_hash(match_hash=True)
    result = verify_config_sha256(cfg_path, valid_hash)
    assert result == sha256_file(cfg_path)

    # --- Placeholder ---
    cfg_path_ph, placeholder = make_config_and_hash(placeholder=True)
    with pytest.raises(Exp01CheckError):
        verify_config_sha256(cfg_path_ph, placeholder)

    # --- Mismatch ---
    cfg_path_bad, bad_hash = make_config_and_hash(match_hash=False)
    with pytest.raises(Exp01CheckError, match="mismatch"):
        verify_config_sha256(cfg_path_bad, bad_hash)


# ============================================================================
# A2 — Gate report allowed status
# ============================================================================

def test_a2_gate_report_allowed_status(make_config, make_gate_report) -> None:
    """A2: accept PASS and PASS_WITH_N20_EXCLUDED; reject INVALID/unknown."""
    cfg = load_locked_config(make_config())

    # --- PASS ---
    report_pass = make_gate_report(status="PASS")
    out = load_and_verify_gate_report(report_pass, cfg)
    assert out["overall_status"] == "PASS"

    # --- PASS_WITH_N20_EXCLUDED (with proper N=20 documentation) ---
    report_excl = make_gate_report(
        status="PASS_WITH_N20_EXCLUDED",
        admitted_sizes=[12, 16],
        violations=[{"code": "DMRG_CONVERGENCE", "N": 20}],
    )
    out = load_and_verify_gate_report(report_excl, cfg)
    assert out["overall_status"] == "PASS_WITH_N20_EXCLUDED"

    # --- INVALID ---
    report_invalid = make_gate_report(status="INVALID")
    with pytest.raises(Exp01CheckError):
        load_and_verify_gate_report(report_invalid, cfg)

    # --- Unknown status ---
    report_unknown = make_gate_report(status="MAYBE")
    with pytest.raises(Exp01CheckError):
        load_and_verify_gate_report(report_unknown, cfg)


# ============================================================================
# A3 — Admitted sizes valid
# ============================================================================

def test_a3_admitted_sizes_valid(make_config, make_gate_report) -> None:
    """A3: accept non-empty unique subsets; reject empty / duplicates / out-of-range."""
    cfg = load_locked_config(make_config())

    # --- Valid subsets ---
    for sizes in ([12, 16], [12, 16, 20], [12], [20]):
        report = make_gate_report(
            status="PASS" if 20 in sizes else "PASS_WITH_N20_EXCLUDED",
            admitted_sizes=sizes,
            violations=(
                [] if 20 in sizes
                else [{"N": 20, "reason": "for_documentation"}]
            ),
        )
        out = load_and_verify_gate_report(report, cfg)
        assert out["admitted_sizes"] == sizes

    # --- Empty ---
    report_empty = make_gate_report(admitted_sizes=[])
    with pytest.raises(Exp01CheckError, match="non-empty"):
        load_and_verify_gate_report(report_empty, cfg)

    # --- Out of range ---
    report_bad = make_gate_report(admitted_sizes=[12, 99])
    with pytest.raises(Exp01CheckError, match="outside"):
        load_and_verify_gate_report(report_bad, cfg)

    # --- Duplicates ---
    report_dup = make_gate_report(admitted_sizes=[12, 12, 16])
    with pytest.raises(Exp01CheckError, match="duplicates"):
        load_and_verify_gate_report(report_dup, cfg)


# ============================================================================
# A4 — N=20 exclusion documentation
# ============================================================================

def test_a4_n20_exclusion_documented(make_config, make_gate_report) -> None:
    """A4: if 20 not admitted, at least one violation must reference N=20."""
    cfg = load_locked_config(make_config())

    # --- Undocumented exclusion (fail) ---
    report_undoc = make_gate_report(
        status="PASS_WITH_N20_EXCLUDED",
        admitted_sizes=[12, 16],
        violations=[],
    )
    with pytest.raises(Exp01CheckError, match="N=20"):
        load_and_verify_gate_report(report_undoc, cfg)

    # --- Documented exclusion (pass) ---
    report_doc = make_gate_report(
        status="PASS_WITH_N20_EXCLUDED",
        admitted_sizes=[12, 16],
        violations=[{"N": 20, "reason": "chi_512_diff_exceeded"}],
    )
    out = load_and_verify_gate_report(report_doc, cfg)
    assert out["admitted_sizes"] == [12, 16]

    # --- N=20 admitted: no need for violation ---
    report_admitted = make_gate_report(
        status="PASS",
        admitted_sizes=[12, 16, 20],
        violations=[],
    )
    out = load_and_verify_gate_report(report_admitted, cfg)
    assert 20 in out["admitted_sizes"]


# ============================================================================
# A5 — Bootstrap resamples == 5000
# ============================================================================

def test_a5_bootstrap_resamples_5000(make_config) -> None:
    """A5: both gate_resamples and primary_analysis_resamples must be 5000."""
    # --- Valid ---
    cfg_ok = load_locked_config(make_config(boot_primary=5000, boot_gate=5000))
    verify_bootstrap_budget(cfg_ok)  # should not raise

    # --- Invalid primary ---
    cfg_bad_primary = load_locked_config(
        make_config(boot_primary=200, boot_gate=5000)
    )
    with pytest.raises(Exp01CheckError, match="5000"):
        verify_bootstrap_budget(cfg_bad_primary)

    # --- Invalid gate ---
    cfg_bad_gate = load_locked_config(
        make_config(boot_primary=5000, boot_gate=500)
    )
    with pytest.raises(Exp01CheckError, match="5000"):
        verify_bootstrap_budget(cfg_bad_gate)

    # --- Both wrong ---
    cfg_both_bad = load_locked_config(
        make_config(boot_primary=200, boot_gate=200)
    )
    with pytest.raises(Exp01CheckError, match="5000"):
        verify_bootstrap_budget(cfg_both_bad)


# ============================================================================
# A6 — CLI bootstrap override rejection
# ============================================================================

def test_a6_cli_rejects_bootstrap_override(run_04_cli) -> None:
    """A6: CLI --bootstrap-resamples raises; valid invocation succeeds."""
    base_argv = [
        "--config", "exp01/config/exp01_locked.yaml",
        "--gate-report", "exp01/artifacts/gates/gate_report.json",
        "--out-dir", "exp01/artifacts/final_reports",
    ]

    # --- Valid ---
    args = run_04_cli(base_argv)
    assert args.bootstrap_resamples is None

    # --- Forbidden override: with value ---
    with pytest.raises(Exp01CheckError, match="Forbidden CLI override"):
        run_04_cli(base_argv + ["--bootstrap-resamples", "200"])

    # --- Forbidden override: flag only (const="FORBIDDEN") ---
    with pytest.raises(Exp01CheckError, match="Forbidden CLI override"):
        run_04_cli(base_argv + ["--bootstrap-resamples"])

    # --- Unknown argument ---
    with pytest.raises(Exp01CheckError):
        run_04_cli(base_argv + ["--nonexistent-flag"])


# ============================================================================
# A7 — Critical point diagnostic_only
# ============================================================================

def test_a7_critical_point_diagnostic_only(make_config) -> None:
    """A7: critical_point_handling must be 'diagnostic_only'."""
    # --- Valid ---
    cfg_ok = load_locked_config(
        make_config(critical_point_handling="diagnostic_only")
    )
    verify_critical_point_policy(cfg_ok)  # should not raise

    # --- Invalid ---
    cfg_bad = load_locked_config(
        make_config(critical_point_handling="include_in_r2")
    )
    with pytest.raises(Exp01CheckError, match="diagnostic_only"):
        verify_critical_point_policy(cfg_bad)

    # --- Missing (None) ---
    cfg_missing = load_locked_config(
        make_config(critical_point_handling="")
    )
    with pytest.raises(Exp01CheckError, match="diagnostic_only"):
        verify_critical_point_policy(cfg_missing)


# ============================================================================
# A8 — Baselines spec completeness
# ============================================================================

def test_a8_baselines_spec_complete(make_config) -> None:
    """A8: all four baseline sections with required subkeys must be present."""
    # --- Valid ---
    cfg_ok = load_locked_config(make_config())
    verify_baselines_spec(cfg_ok)  # should not raise

    # --- Missing each required baseline ---
    for key in ("zz_raw", "symmetry_structure", "random_phi",
                "target_trained_oracle"):
        cfg_missing = load_locked_config(make_config(drop_baseline_key=key))
        with pytest.raises(Exp01CheckError, match=key):
            verify_baselines_spec(cfg_missing)

    # --- Missing subkey (mutate dict directly, since fixture only supports
    #     whole-section drops) ---
    cfg_no_subkey = load_locked_config(make_config())
    del cfg_no_subkey["baselines_spec"]["symmetry_structure"]["features"]
    with pytest.raises(Exp01CheckError, match="symmetry_structure"):
        verify_baselines_spec(cfg_no_subkey)
