"""Tests for RUN-03 (C1: PR vs MSE)."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXP03 = REPO / "exp03"
ART = EXP03 / "artifacts"
SRC = EXP03 / "src" / "run_03_pr_mse.py"

PROTOCOL = EXP03 / "config" / "exp03_locked.yaml"
MSE_GRID = REPO / "exp02" / "artifacts" / "tau" / "mse_grid.json"
EFF_DIM = ART / "effective_dim.json"

OUT_JSON = ART / "c1_pr_mse_pairs.json"
OUT_CSV = ART / "c1_pr_mse_pairs.csv"
OUT_MANIFEST = ART / "run_03_manifest.json"
SCOPE = EXP03 / "research" / "run_03_scope.md"

PROTOCOL_SHA256 = "b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159"
MSE_GRID_SHA256 = "224404b0cfbe22b24f26e79d1b65dd2bcb657d260403d2771e8ab5c9caa94292"
EFF_DIM_SHA256 = "73e37652b0851fef025faac6866e45f82af1d705ab6df151ec2d216e9769e089"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_payload():
    return json.loads(OUT_JSON.read_text())


# ---------- Gate A ----------

def test_A1_scope_exists():
    assert SCOPE.exists(), "run_03_scope.md missing"


def test_A2_c1_literal_quoted():
    text = SCOPE.read_text()
    assert "C1:" in text
    assert "Effective dimension vs MSE" in text
    assert "Descriptive scatter and co-variation analysis" in text
    assert "coverage_caveat" in text
    assert "No p-values, no significance claims" in text


def test_A3_protocol_sha256_unchanged():
    assert sha256(PROTOCOL) == PROTOCOL_SHA256


def test_A4_determinism():
    before = OUT_JSON.read_bytes() if OUT_JSON.exists() else None
    if before is None:
        pytest.skip("artifacts not yet generated")
    r = subprocess.run(
        [sys.executable, str(SRC)],
        cwd=REPO, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    after = OUT_JSON.read_bytes()
    assert before == after, "RUN-03 not deterministic"


def test_A5_inputs_unchanged():
    assert sha256(MSE_GRID) == MSE_GRID_SHA256
    assert sha256(EFF_DIM) == EFF_DIM_SHA256


# ---------- Gate B ----------

def test_B1_n_pairs():
    payload = load_payload()
    assert payload["metadata"]["n_pairs"] == 80
    assert len(payload["pairs"]) == 80


def test_B2_n_unique_configs():
    payload = load_payload()
    assert payload["metadata"]["n_unique_configs"] == 3
    assert sorted(payload["metadata"]["configs_unique"]) == [
        "tfim_1.50", "xxz_2.25", "xxz_2.50",
    ]


def test_B3_xxz_shared_pr_diff_mse():
    payload = load_payload()
    pairs = payload["pairs"]
    for cfg in ["xxz_2.25", "xxz_2.50"]:
        rows = {
            (r["condition"], r["b_tr"], r["b_te"]): r
            for r in pairs if r["config"] == cfg
        }
        for b_tr in ("Z", "X", "Y", "rot"):
            for b_te in ("Z", "X", "Y", "rot"):
                s = rows[("S_to_T", b_tr, b_te)]
                t = rows[("T_to_T", b_tr, b_te)]
                assert s["pr"] == t["pr"], f"PR must be equal for {cfg}/{b_tr}/{b_te}"
                assert s["mse"] != t["mse"], f"MSE must differ for {cfg}/{b_tr}/{b_te}"


def test_B4_pr_matches_effective_dim_exact():
    payload = load_payload()
    eff = json.loads(EFF_DIM.read_text())
    for p in payload["pairs"]:
        expected = eff[p["config"]][p["b_tr"]][p["b_te"]]["PR"]
        assert p["pr"] == expected, f"PR mismatch at {p['pair_index']}"


def test_B5_mse_matches_mse_grid_exact():
    payload = load_payload()
    grid = json.loads(MSE_GRID.read_text())
    for p in payload["pairs"]:
        expected = grid[p["condition"]][p["config"]][p["b_tr"]][p["b_te"]]
        assert p["mse"] == expected, f"MSE mismatch at {p['pair_index']}"


def test_B6_no_nan_or_inf():
    payload = load_payload()
    import math
    for p in payload["pairs"]:
        assert math.isfinite(p["pr"]), f"PR not finite at {p['pair_index']}"
        assert math.isfinite(p["mse"]), f"MSE not finite at {p['pair_index']}"


def test_B7_frozen_artifacts_unchanged():
    assert sha256(ART / "distributions.json") == (
        "7e7fdd7078230e682d36b777869e5fdaa62555cce4d6baeaafbcee3423804ee0"
    )
    assert sha256(ART / "b1_comparison.json") == (
        "7e7fdd7078230e682d36b777869e5fdaa62555cce4d6baeaafbcee3423804ee0"
    )
    assert sha256(ART / "b2_pr_comparison.json") == (
        "b76f00a0ad9a8413c6d5ab162504049cc1531ee29f80e15e65b7652f2b42635c"
    )


# ---------- Gate C ----------

def test_C1_allowed_fields_only():
    payload = load_payload()
    allowed_meta = {
        "run", "experiment", "analysis",
        "protocol_version", "protocol_sha256",
        "sources",
        "n_pairs", "n_unique_configs", "n_condition_config_pairs",
        "n_unique_config_btr_bte",
        "conditions", "configs_unique",
        "note",
    }
    allowed_pair = {
        "pair_index", "condition", "config", "b_tr", "b_te",
        "pr", "mse", "is_unique_config",
    }
    assert set(payload["metadata"].keys()).issubset(allowed_meta)
    for p in payload["pairs"]:
        assert set(p.keys()).issubset(allowed_pair), p.keys()


def test_C2_no_forbidden_fields():
    text = OUT_JSON.read_text().lower()
    for token in [
        "p_value", "pval", "ci_low", "ci_high", "confidence_interval",
        "correlation", "pearson", "spearman", "kendall",
        "r_squared", "significant", "effect_size", "cohens_d",
        "causal", "bonferroni", "fdr", "threshold",
    ]:
        assert token not in text, f"forbidden token present: {token}"


def test_C3_csv_readable():
    with OUT_CSV.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 80
    assert set(rows[0].keys()) == {
        "pair_index", "condition", "config", "b_tr", "b_te",
        "pr", "mse", "is_unique_config",
    }


def test_C4_manifest_hashes():
    m = json.loads(OUT_MANIFEST.read_text())
    assert m["files"]["c1_pr_mse_pairs.json"] == sha256(OUT_JSON)
    assert m["files"]["c1_pr_mse_pairs.csv"] == sha256(OUT_CSV)
    assert m["inputs"]["mse_grid.json"] == MSE_GRID_SHA256
    assert m["inputs"]["effective_dim.json"] == EFF_DIM_SHA256
    assert m["inputs"]["exp03_locked.yaml"] == PROTOCOL_SHA256


def test_C5_runs_log_updated():
    log = (EXP03 / "research" / "runs_log.md").read_text()
    assert "RUN-03" in log
    assert "run_03_report.md" in log


def test_C6_report_has_constraints():
    rpt = (EXP03 / "research" / "run_03_report.md").read_text()
    for token in [
        "diagnostic",
        "No p-values",
        "No significance",
        "No causal",
        "coverage_caveat",
        "S_to_S", "S_to_T", "T_to_T",
    ]:
        assert token in rpt, f"missing in report: {token}"
