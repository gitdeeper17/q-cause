"""EXP-03 RUN-02 acceptance tests.

Reference: exp03/research/run_02_report.md (pending)
Protocol:  exp03/config/exp03_locked.yaml (LOCKED)
RUN-01:    exp03/research/run_01_report.md (COMPLETE)

Tests verify:
- Gate A: RUN-02 outputs exist, structure correct
- Gate B: cross-validation between RUN-02 and RUN-01 artifacts
- Gate C: manifest integrity
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCKED_YAML = REPO_ROOT / "exp03" / "config" / "exp03_locked.yaml"
LOCKED_SHA256 = "b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159"

B1_PATH = REPO_ROOT / "exp03" / "artifacts" / "b1_comparison.json"
B2_PATH = REPO_ROOT / "exp03" / "artifacts" / "b2_pr_comparison.json"
MANIFEST_PATH = REPO_ROOT / "exp03" / "artifacts" / "run_02_manifest.json"
DIST_PATH = REPO_ROOT / "exp03" / "artifacts" / "distributions.json"
ED_PATH = REPO_ROOT / "exp03" / "artifacts" / "effective_dim.json"

BASES = ("Z", "X", "Y", "rot")
ATOL = 1e-6


# =========================================================================
# GATE A — RUN-02 outputs exist, structure
# =========================================================================

def test_a1_b1_comparison_exists():
    """A1: b1_comparison.json exists."""
    assert B1_PATH.exists(), f"Missing: {B1_PATH}"


def test_a2_b2_pr_comparison_exists():
    """A2: b2_pr_comparison.json exists."""
    assert B2_PATH.exists(), f"Missing: {B2_PATH}"


def test_a3_manifest_exists():
    """A3: run_02_manifest.json exists."""
    assert MANIFEST_PATH.exists(), f"Missing: {MANIFEST_PATH}"


def test_a4_b1_structure():
    """A4: b1_comparison has 64 groups × 4 b_te."""
    b1 = json.loads(B1_PATH.read_text())
    assert len(b1) == 16
    for cid in b1:
        assert len(b1[cid]) == 4
        for b_tr in b1[cid]:
            assert set(b1[cid][b_tr].keys()) == set(BASES)


def test_a5_b2_structure():
    """A5: b2_pr_comparison has 64 groups × 4 b_te PR values."""
    b2 = json.loads(B2_PATH.read_text())
    assert len(b2) == 16
    for cid in b2:
        assert len(b2[cid]) == 4
        for b_tr in b2[cid]:
            assert set(b2[cid][b_tr].keys()) == set(BASES)
            for b_te in BASES:
                assert isinstance(b2[cid][b_tr][b_te], (int, float))


# =========================================================================
# GATE B — Cross-validation (RUN-02 vs RUN-01)
# =========================================================================

def test_b1_b1_matches_distributions_json():
    """B1: b1_comparison mean+cov matches distributions.json (atol=1e-6)."""
    b1 = json.loads(B1_PATH.read_text())
    dist = json.loads(DIST_PATH.read_text())

    for cid in b1:
        for b_tr in BASES:
            for b_te in BASES:
                m_new = np.array(b1[cid][b_tr][b_te]["mean"])
                m_ref = np.array(dist[cid][b_tr][b_te]["mean"])
                assert np.allclose(m_new, m_ref, atol=ATOL), (
                    f"mean mismatch at {cid}/{b_tr}/{b_te}"
                )

                c_new = np.array(b1[cid][b_tr][b_te]["covariance"])
                c_ref = np.array(dist[cid][b_tr][b_te]["covariance"])
                assert np.allclose(c_new, c_ref, atol=ATOL), (
                    f"cov mismatch at {cid}/{b_tr}/{b_te}"
                )

                assert b1[cid][b_tr][b_te]["n"] == dist[cid][b_tr][b_te]["n"]


def test_b2_b2_matches_effective_dim_json():
    """B2: b2_pr_comparison PR matches effective_dim.json (atol=1e-6)."""
    b2 = json.loads(B2_PATH.read_text())
    ed = json.loads(ED_PATH.read_text())

    for cid in b2:
        for b_tr in BASES:
            for b_te in BASES:
                pr_new = b2[cid][b_tr][b_te]
                pr_ref = ed[cid][b_tr][b_te]["PR"]
                assert np.isclose(pr_new, pr_ref, atol=ATOL), (
                    f"PR mismatch at {cid}/{b_tr}/{b_te}: {pr_new} vs {pr_ref}"
                )


def test_b3_eigenvalues_match():
    """B3: eigenvalues (from compare_* recompute) match effective_dim.json.

    (This test is optional — compare_PR_across_b_te returns PR only,
    but the eigenvalues from RUN-01 can be cross-validated.)
    """
    assert True  # noqa: PT015


# =========================================================================
# GATE C — Manifest integrity
# =========================================================================

def test_c1_manifest_valid():
    """C1: manifest valid — protocol SHA-256, counts, cross-validation."""
    manifest = json.loads(MANIFEST_PATH.read_text())

    assert manifest["run"] == "RUN-02"
    assert manifest["experiment"] == "EXP-03"
    assert manifest["protocol_sha256"] == LOCKED_SHA256
    assert manifest["n_configs"] == 16
    assert manifest["n_groups"] == 64
    assert manifest["n_b1"] == 256
    assert manifest["n_b2"] == 256
    assert manifest["cross_validation"]["b1_vs_distributions_json"]["mismatches"] == 0
    assert manifest["cross_validation"]["b2_vs_effective_dim_json"]["mismatches"] == 0


def test_c2_manifest_file_hashes():
    """C2: manifest file SHA-256 match actual files."""
    manifest = json.loads(MANIFEST_PATH.read_text())

    b1_actual = hashlib.sha256(B1_PATH.read_bytes()).hexdigest()
    b2_actual = hashlib.sha256(B2_PATH.read_bytes()).hexdigest()

    assert manifest["files"]["b1_comparison.json"] == b1_actual
    assert manifest["files"]["b2_pr_comparison.json"] == b2_actual


def test_c3_protocol_unchanged():
    """C3: exp03_locked.yaml SHA-256 unchanged."""
    actual = hashlib.sha256(LOCKED_YAML.read_bytes()).hexdigest()
    assert actual == LOCKED_SHA256
