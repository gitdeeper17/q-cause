"""EXP-03 RUN-01 acceptance tests (27 tests, 5 gates).

Reference: exp03/research/test_matrix_v1_0.md
Protocol:  exp03/config/exp03_locked.yaml (LOCKED)

TDD: these tests are written before src/run_01_characterize.py.
Initial run is expected to fail (ImportError) until implementation exists.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

# --- Imports (will fail until src is implemented — TDD red phase) ---
from exp03.src.run_01_characterize import (
    load_phi,
    distribution,
    effective_dimension,
    compare_distributions_across_b_te,
    compare_PR_across_b_te,
    pair_PR_with_MSE,
)

# --- Constants (locked) ---
REPO_ROOT = Path(__file__).resolve().parents[2]
LOCKED_YAML = REPO_ROOT / "exp03" / "config" / "exp03_locked.yaml"
LOCKED_SHA256 = "b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159"

PHI_DIR = REPO_ROOT / "exp02" / "artifacts" / "phi"
SNAPSHOT_DIR = REPO_ROOT / "exp02" / "data" / "snapshots"
RAW_REF_DIR = REPO_ROOT / "exp01" / "data" / "raw_ref"
MSE_PATH = REPO_ROOT / "exp02" / "artifacts" / "tau" / "mse_grid.json"
TAU_POINT_PATH = REPO_ROOT / "exp02" / "artifacts" / "tau" / "tau_point.json"
H3_PATH = REPO_ROOT / "exp02" / "artifacts" / "tau" / "h3" / "h3_primary.json"

BASES = ("Z", "X", "Y", "rot")
LATENT_DIM = 8
N_SNAPSHOTS = 2000

# =========================================================================
# GATE A — Config and Data (8 tests)
# =========================================================================

def test_a1_locked_yaml_loads():
    """A1: exp03_locked.yaml loads with status LOCKED, protocol_locked: true."""
    import yaml

    assert LOCKED_YAML.exists(), f"Locked protocol missing: {LOCKED_YAML}"
    data = yaml.safe_load(LOCKED_YAML.read_text())

    assert data["status"] == "LOCKED"
    assert data["status_detail"]["protocol_locked"] is True
    assert data["status_detail"]["protocol_draft"] is False
    assert data["status_detail"]["analyses_executed"] is False


def test_a2_locked_yaml_sha256():
    """A2: exp03_locked.yaml SHA-256 matches recorded value."""
    actual = hashlib.sha256(LOCKED_YAML.read_bytes()).hexdigest()
    assert actual == LOCKED_SHA256, (
        f"Protocol SHA-256 mismatch.\n"
        f"  expected: {LOCKED_SHA256}\n"
        f"  actual:   {actual}"
    )


def test_a3_phi_files_exist():
    """A3: 64 φ NPZ files, 16 configs, all shape (2000, 8)."""
    files = sorted(PHI_DIR.rglob("*.npz"))
    assert len(files) == 64, f"Expected 64 φ files, got {len(files)}"

    configs = set()
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            cid = str(d["config_id"].item())
            configs.add(cid)
            for b_te in BASES:
                arr = d[f"phi_{b_te}"]
                assert arr.shape == (N_SNAPSHOTS, LATENT_DIM), (
                    f"{f.name} phi_{b_te}: expected ({N_SNAPSHOTS}, {LATENT_DIM}), "
                    f"got {arr.shape}"
                )
    assert len(configs) == 16, f"Expected 16 configs, got {len(configs)}"


def test_a4_snapshot_files_exist():
    """A4: 64 snapshot NPZ files, shape (2000, 12) int8."""
    files = sorted(SNAPSHOT_DIR.rglob("*.npz"))
    assert len(files) == 64, f"Expected 64 snapshot files, got {len(files)}"

    for f in files:
        with np.load(f, allow_pickle=True) as d:
            arr = d["snapshots"]
            assert arr.shape == (N_SNAPSHOTS, 12), (
                f"{f.name}: expected (2000, 12), got {arr.shape}"
            )
            assert arr.dtype == np.int8


def test_a5_raw_ref_files_exist():
    """A5: 16 raw_ref NPZ files."""
    files = sorted(RAW_REF_DIR.glob("*.npz"))
    assert len(files) == 16, f"Expected 16 raw_ref files, got {len(files)}"


def test_a6_mse_grid_loads():
    """A6: MSE grid loads, 80 values."""
    assert MSE_PATH.exists()
    mse = json.loads(MSE_PATH.read_text())

    n_values = 0
    for cond, configs in mse.items():
        for cid, b_tr_dict in configs.items():
            for b_tr, b_te_dict in b_tr_dict.items():
                for b_te in b_te_dict:
                    n_values += 1
    assert n_values == 80, f"Expected 80 MSE values, got {n_values}"


def test_a7_tau_point_loads():
    """A7: τ point loads, 60 values."""
    assert TAU_POINT_PATH.exists()
    tp = json.loads(TAU_POINT_PATH.read_text())

    n_values = 0
    for cond, configs in tp.items():
        for cid, estimands in configs.items():
            for est_name, by_base in estimands.items():
                n_values += len(by_base)
    assert n_values == 60, f"Expected 60 τ values, got {n_values}"


def test_a8_h3_primary_loads():
    """A8: H3 primary loads, 6 contrasts."""
    assert H3_PATH.exists()
    h3 = json.loads(H3_PATH.read_text())

    # Structure: {contrast: {config_id: {basis: {...}}}}
    contrasts = list(h3.keys())
    n_contrasts = 0
    for contrast_name in contrasts:
        for cid, by_basis in h3[contrast_name].items():
            for b in by_basis:
                n_contrasts += 1
    assert n_contrasts == 6, f"Expected 6 H3 contrasts, got {n_contrasts}"


# =========================================================================
# GATE B — Computation A1, A2 (8 tests)
# =========================================================================

def test_b1_load_phi_shape():
    """B1: load_phi returns (2000, 8)."""
    phi = load_phi("tfim_0.50", "Z", "Z")
    assert isinstance(phi, np.ndarray)
    assert phi.shape == (N_SNAPSHOTS, LATENT_DIM)
    assert phi.dtype == np.float32


def test_b2_distribution_shape():
    """B2: distribution(φ) returns mean (8,) + cov (8, 8) + n."""
    phi = load_phi("tfim_0.50", "Z", "Z")
    d = distribution(phi)

    assert set(d.keys()) == {"mean", "covariance", "n"}
    assert len(d["mean"]) == LATENT_DIM
    cov = np.asarray(d["covariance"])
    assert cov.shape == (LATENT_DIM, LATENT_DIM)
    assert d["n"] == N_SNAPSHOTS


def test_b3_distribution_cov_symmetric():
    """B3: covariance is symmetric."""
    phi = load_phi("tfim_0.50", "Z", "Z")
    d = distribution(phi)
    cov = np.asarray(d["covariance"])

    assert np.allclose(cov, cov.T, atol=1e-10), "Covariance not symmetric"


def test_b4_pr_in_range():
    """B4: effective_dimension returns PR in [1, 8]."""
    phi = load_phi("tfim_0.50", "Z", "Z")
    r = effective_dimension(phi)

    assert "PR" in r
    assert "eigenvalues" in r
    assert 1.0 <= r["PR"] <= LATENT_DIM + 1e-6, f"PR out of range: {r['PR']}"


def test_b5_pr_rank1_returns_1():
    """B5: PR on rank-1 matrix returns 1."""
    rng = np.random.default_rng(0)
    # Rank-1: constant vector + scaled version
    base = rng.normal(size=LATENT_DIM)
    phi = np.outer(rng.normal(size=N_SNAPSHOTS), base).astype(np.float32)
    r = effective_dimension(phi)

    assert r["PR"] == pytest.approx(1.0, abs=1e-6), f"Rank-1 PR={r['PR']}"


def test_b6_pr_isotropic_returns_d():
    """B6: PR on isotropic covariance returns d (8)."""
    rng = np.random.default_rng(0)
    phi = rng.normal(size=(N_SNAPSHOTS, LATENT_DIM)).astype(np.float32)
    r = effective_dimension(phi)

    # Isotropic covariance: eigenvalues approximately equal
    # PR ≈ d = 8
    assert r["PR"] == pytest.approx(LATENT_DIM, abs=0.05), f"Isotropic PR={r['PR']}"


def test_b7_pr_invariant_to_rotation():
    """B7: PR is invariant to orthogonal rotation."""
    rng = np.random.default_rng(0)
    phi = rng.normal(size=(N_SNAPSHOTS, LATENT_DIM)).astype(np.float32)

    # Random orthogonal matrix via QR
    Q, _ = np.linalg.qr(rng.normal(size=(LATENT_DIM, LATENT_DIM)))
    phi_rot = (phi @ Q.T).astype(np.float32)

    r1 = effective_dimension(phi)["PR"]
    r2 = effective_dimension(phi_rot)["PR"]

    assert r1 == pytest.approx(r2, abs=1e-5), (
        f"PR not rotation-invariant: {r1} vs {r2}"
    )


def test_b8_pr_invariant_to_scaling():
    """B8: PR is invariant to positive scaling."""
    rng = np.random.default_rng(0)
    phi = rng.normal(size=(N_SNAPSHOTS, LATENT_DIM)).astype(np.float32)

    r1 = effective_dimension(phi)["PR"]
    r2 = effective_dimension(phi * 3.0)["PR"]
    r3 = effective_dimension(phi * 0.1)["PR"]

    assert r1 == pytest.approx(r2, abs=1e-5)
    assert r1 == pytest.approx(r3, abs=1e-5)


def test_b9_pr_zero_covariance():
    """B9 (extra): PR on zero covariance returns 0.0, not NaN/Inf."""
    phi = np.zeros((N_SNAPSHOTS, LATENT_DIM), dtype=np.float32)
    r = effective_dimension(phi)

    assert r["PR"] == 0.0
    assert not np.isnan(r["PR"])
    assert not np.isinf(r["PR"])


# =========================================================================
# GATE C — Computation B1, B2 (3 tests)
# =========================================================================

def test_c1_compare_distributions_across_b_te():
    """C1: compare_distributions_across_b_te returns 4 distributions."""
    d = compare_distributions_across_b_te("tfim_0.50", "Z")

    assert set(d.keys()) == set(BASES)
    for b_te in BASES:
        assert set(d[b_te].keys()) == {"mean", "covariance", "n"}


def test_c2_compare_pr_across_b_te():
    """C2: compare_PR_across_b_te returns 4 PR values."""
    r = compare_PR_across_b_te("tfim_0.50", "Z")

    assert set(r.keys()) == set(BASES)
    for b_te in BASES:
        assert isinstance(r[b_te], float)
        assert 0.0 <= r[b_te] <= LATENT_DIM + 1e-6


def test_c3_uses_same_encoder():
    """C3: across b_te comparison uses same encoder (b_tr constant)."""
    # All 4 distributions within one call must come from the same b_tr
    # (verified by contract: load_phi with same b_tr, different b_te)
    d = compare_distributions_across_b_te("tfim_0.50", "X")

    # Internal check: keys should be exactly BASES (all 4 b_te)
    assert set(d.keys()) == set(BASES)

    # Verify: calling with same (cid, b_tr) is deterministic
    d2 = compare_distributions_across_b_te("tfim_0.50", "X")
    for b_te in BASES:
        assert np.allclose(d[b_te]["mean"], d2[b_te]["mean"])


# =========================================================================
# GATE D — Computation C1 (3 tests)
# =========================================================================

def test_d1_pair_pr_with_mse():
    """D1: pair_PR_with_MSE returns (PR, MSE) when MSE available.

    Condition is required — no cross-condition lookup.
    """
    # xxz_2.25 held-out in S_to_T
    pair = pair_PR_with_MSE("xxz_2.25", "Z", "Z", condition="S_to_T")
    assert pair is not None
    assert pair["condition"] == "S_to_T"
    assert pair["config_id"] == "xxz_2.25"
    assert pair["b_tr"] == "Z"
    assert pair["b_te"] == "Z"
    assert set(pair.keys()) == {"condition", "config_id", "b_tr", "b_te", "PR", "MSE"}
    assert isinstance(pair["PR"], float)
    assert isinstance(pair["MSE"], float)


def test_d2_coverage_caveat():
    """D2: pair_PR_with_MSE returns None when MSE not available for
    the exact (condition, cid, b_tr, b_te) tuple."""
    # tfim_0.50 is in vae_train / development — no held-out MSE
    pair = pair_PR_with_MSE("tfim_0.50", "Z", "Z", condition="S_to_S")
    assert pair is None, (
        f"Expected None for non-held-out config, got {pair}"
    )

    # tfim_1.50 is held-out in S_to_S — MSE should be available
    pair_heldout = pair_PR_with_MSE("tfim_1.50", "Z", "Z", condition="S_to_S")
    assert pair_heldout is not None

    # xxz_2.25 in S_to_T — MSE available (condition-aware)
    pair_s2t = pair_PR_with_MSE("xxz_2.25", "Z", "Z", condition="S_to_T")
    assert pair_s2t is not None

    # xxz_2.25 in T_to_T — MSE available (different condition, different MSE)
    pair_t2t = pair_PR_with_MSE("xxz_2.25", "Z", "Z", condition="T_to_T")
    assert pair_t2t is not None

    # S_to_T and T_to_T MSE values are DIFFERENT (no cross-condition mixing)
    assert pair_s2t["MSE"] != pair_t2t["MSE"], (
        "S_to_T and T_to_T MSE should differ — condition-aware lookup"
    )


def test_d3_no_statistical_inference():
    """D3: C1 computes descriptive co-variation only — no statistical test.

    Verify by:
    1. The implementation module does not import scipy.stats or any
       statistical-test package.
    2. No p_value, t_stat, chi2, or similar keys appear in the
       pair_PR_with_MSE output.
    3. The output is limited to {"PR", "MSE"} — no significance fields.
    """
    import exp03.src.run_01_characterize as mod

    # 1. No statistical test package imported
    forbidden = ("scipy", "statsmodels", "sklearn")
    mod_file = Path(mod.__file__).read_text()
    for lib in forbidden:
        assert lib not in mod_file, (
            f"Implementation must not import {lib} (no statistical tests allowed)"
        )

    # 2. Output structure: only PR and MSE
    pair = pair_PR_with_MSE("xxz_2.25", "Z", "Z", condition="S_to_T")
    assert set(pair.keys()) == {"condition", "config_id", "b_tr", "b_te", "PR", "MSE"}, (
        f"Unexpected output keys: {pair.keys()}"
    )

    # 3. No p-value key
    forbidden_keys = ("p_value", "pval", "p", "t_stat", "z_stat", "chi2", "f_stat")
    for k in forbidden_keys:
        assert k not in pair, f"Forbidden key found: {k}"


# =========================================================================
# GATE E — Integration (5 tests)
# =========================================================================

def test_e1_full_pipeline_a1_a2():
    """E1: Full pipeline A1 + A2 produces 256 distributions and 256 PR values."""
    # Sample 2 configs × 4 b_tr × 4 b_te = 32 (full would be 16 × 16 = 256)
    configs = ["tfim_0.50", "xxz_2.25"]
    n_dist = 0
    n_pr = 0

    for cid in configs:
        for b_tr in BASES:
            for b_te in BASES:
                phi = load_phi(cid, b_tr, b_te)
                d = distribution(phi)
                r = effective_dimension(phi)
                assert "mean" in d
                assert "PR" in r
                n_dist += 1
                n_pr += 1

    assert n_dist == 32
    assert n_pr == 32


def test_e2_full_pipeline_b1_b2():
    """E2: B1 + B2 groups 64 (config, b_tr) comparisons × 4 b_te."""
    # Sample: 2 configs × 4 b_tr = 8 groups, each with 4 b_te PR values
    configs = ["tfim_0.50", "xxz_2.25"]
    groups = 0
    pr_values = 0

    for cid in configs:
        for b_tr in BASES:
            prs = compare_PR_across_b_te(cid, b_tr)
            assert set(prs.keys()) == set(BASES)
            groups += 1
            pr_values += len(prs)

    assert groups == 8
    assert pr_values == 32


def test_e3_full_pipeline_c1():
    """E3: C1 pairs PR with MSE where available; None otherwise."""
    # Held-out config in S_to_T
    pair_heldout = pair_PR_with_MSE("xxz_2.25", "Z", "Z", condition="S_to_T")
    assert pair_heldout is not None

    # Non-held-out config
    pair_not_heldout = pair_PR_with_MSE("tfim_0.50", "Z", "Z", condition="S_to_S")
    assert pair_not_heldout is None


def test_e4_no_frozen_artifact_modified():
    """E4: No frozen artifact was modified by test execution.

    Recorded SHA-256 values are stable across the test run.
    """
    # Locked protocol SHA-256 must be unchanged
    actual = hashlib.sha256(LOCKED_YAML.read_bytes()).hexdigest()
    assert actual == LOCKED_SHA256

    # exp02_locked.yaml SHA-256 must be unchanged (from exp03_locked.yaml)
    exp02_locked = REPO_ROOT / "exp02" / "config" / "exp02_locked.yaml"
    assert exp02_locked.exists()
    exp02_sha = hashlib.sha256(exp02_locked.read_bytes()).hexdigest()
    assert exp02_sha.startswith("112fe0ca"), (
        f"exp02_locked.yaml SHA mismatch: {exp02_sha}"
    )


def test_e5_output_json_valid():
    """E5: distribution and effective_dimension outputs are JSON-serializable."""
    phi = load_phi("tfim_0.50", "Z", "Z")
    d = distribution(phi)
    r = effective_dimension(phi)

    # Must round-trip through JSON
    s_d = json.dumps(d)
    s_r = json.dumps(r)
    d2 = json.loads(s_d)
    r2 = json.loads(s_r)

    assert d2["n"] == d["n"]
    assert r2["PR"] == pytest.approx(r["PR"])
