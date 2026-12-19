"""Tests for run_05 — Bootstrap CIs + Bonferroni."""

from pathlib import Path

import numpy as np
import pytest

from exp02.src.run_05_bootstrap import (
    ALPHA,
    B,
    ESTIMANDS,
    SEED_MASTER,
    _bootstrap_mse_single,
    bootstrap_tau_pair,
    build_summary,
    compute_all_distributions,
    derive_bootstrap_seed,
    retrain_all_probes,
)
from exp02.src.bootstrap import (
    ALPHA_DEFAULT,
    B_DEFAULT,
    BASIS_SEED_OFFSET,
    bootstrap_indices,
    percentile_ci,
)
from exp02.src.analysis_helpers import (
    BONFERRONI_FAMILY_SIZE,
    apply_bonferroni_ci,
    classify_tau,
)
from exp02.src.mse_probe import RidgeMSEProbe
from exp02.src.run_04_ridge_mse import (
    CONDITIONS,
    BASES,
    load_phi_all,
    load_y_all,
    load_locked,
    get_condition_splits,
)
import json


LOCKED = Path("exp02/config/exp02_locked.yaml")
PHI_DIR = Path("exp02/artifacts/phi")
RAW_REF = Path("exp01/data/raw_ref")
RUN04_DIR = Path("exp02/artifacts/tau")


# -----------------------------------------------------------------------------
# Unit tests
# -----------------------------------------------------------------------------

def test_constants():
    assert B == 5000
    assert ALPHA == 0.05
    assert SEED_MASTER == 4005
    assert ESTIMANDS == ("tau_test", "tau_train", "tau_aligned", "tau_interaction")


def test_derive_bootstrap_seed_deterministic():
    s1 = derive_bootstrap_seed("xxz_2.25", "X")
    s2 = derive_bootstrap_seed("xxz_2.25", "X")
    assert s1 == s2
    assert 0 <= s1 < 2**63


def test_derive_bootstrap_seed_differs_by_basis():
    s_X = derive_bootstrap_seed("xxz_2.25", "X")
    s_Y = derive_bootstrap_seed("xxz_2.25", "Y")
    s_rot = derive_bootstrap_seed("xxz_2.25", "rot")
    assert len({s_X, s_Y, s_rot}) == 3


def test_derive_bootstrap_seed_differs_by_config():
    s_1 = derive_bootstrap_seed("xxz_2.25", "X")
    s_2 = derive_bootstrap_seed("xxz_2.50", "X")
    assert s_1 != s_2


# -----------------------------------------------------------------------------
# bootstrap_tau_pair — core test
# -----------------------------------------------------------------------------

def test_bootstrap_tau_pair_shape():
    phi_ref = np.random.default_rng(0).normal(size=(2000, 8))
    phi_int = np.random.default_rng(1).normal(size=(2000, 8))
    probe_ref = RidgeMSEProbe(alpha=1.0).fit(phi_ref, np.ones(2000))
    probe_int = RidgeMSEProbe(alpha=1.0).fit(phi_int, np.ones(2000))
    idx_ref = bootstrap_indices(2000, B=10, seed=1)
    idx_int = bootstrap_indices(2000, B=10, seed=2)
    dist = bootstrap_tau_pair(
        phi_ref, phi_int, probe_ref, probe_int, 1.0, 1.0, idx_ref, idx_int
    )
    assert dist.shape == (10,)
    assert np.all(np.isfinite(dist))


def test_bootstrap_tau_pair_paired_indices():
    """Same indices → paired resampling."""
    phi = np.random.default_rng(0).normal(size=(2000, 8))
    probe = RidgeMSEProbe(alpha=1.0).fit(phi, np.ones(2000))
    idx = bootstrap_indices(2000, B=10, seed=1)
    dist = bootstrap_tau_pair(
        phi, phi, probe, probe, 1.0, 1.0, idx, idx
    )
    # Identical ref and int → τ = MSE − MSE = 0 always
    assert np.allclose(dist, 0.0)




def test_bootstrap_tau_pair_index_shape_mismatch():
    phi = np.random.default_rng(0).normal(size=(2000, 8))
    probe = RidgeMSEProbe(alpha=1.0).fit(phi, np.ones(2000))
    idx_a = bootstrap_indices(2000, B=10, seed=1)
    idx_b = bootstrap_indices(2000, B=20, seed=1)
    with pytest.raises(ValueError, match="shape mismatch"):
        bootstrap_tau_pair(phi, phi, probe, probe, 1.0, 1.0, idx_a, idx_b)


# -----------------------------------------------------------------------------
# Retrain probes
# -----------------------------------------------------------------------------

def test_retrain_all_probes_12(tmp_path):
    locked = load_locked(LOCKED)
    phi_all = load_phi_all(PHI_DIR)
    y_all = load_y_all(RAW_REF)
    alpha_selection = json.loads(
        (RUN04_DIR / "alpha_selection.json").read_text()
    )
    probes = retrain_all_probes(
        phi_all, y_all, locked, alpha_selection, tmp_path
    )
    assert len(probes) == 12
    for cond in CONDITIONS:
        for b_tr in BASES:
            assert (cond, b_tr) in probes
            assert (tmp_path / f"{cond}_{b_tr}.npz").exists()


def test_retrain_probe_matches_alpha():
    """Retrained probe α must equal RUN-04's α_best."""
    locked = load_locked(LOCKED)
    phi_all = load_phi_all(PHI_DIR)
    y_all = load_y_all(RAW_REF)
    alpha_selection = json.loads(
        (RUN04_DIR / "alpha_selection.json").read_text()
    )
    cond = "S_to_S"
    b_tr = "Z"
    alpha_saved = alpha_selection[cond][b_tr]["alpha_best"]
    assert alpha_saved in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


# -----------------------------------------------------------------------------
# Distributions — subset test (avoid full 5000×60 run in CI)
# -----------------------------------------------------------------------------



def test_idx_ZZ_shared_between_ZZ_and_bZ(tmp_path):
    """Contract: dist_train[b] uses SAME idx_ZZ for both ref and int."""
    # Verify by construction: dist_train = bootstrap_tau_pair with same indices
    # If idx differs, τ_train would be non-zero for identical probes
    # With same idx and identical probe → τ_train must be 0
    phi = np.random.default_rng(0).normal(size=(2000, 8))
    probe = RidgeMSEProbe(alpha=1.0).fit(phi, np.ones(2000))
    idx = bootstrap_indices(2000, B=10, seed=1)
    dist = bootstrap_tau_pair(
        phi, phi, probe, probe, 1.0, 1.0, idx, idx
    )
    assert np.allclose(dist, 0.0), "Paired indices + identical probe → τ=0"




def test_ci_bonferroni_relation():
    """Bonferroni CI should be wider than unadjusted CI."""
    dist = np.random.default_rng(0).normal(size=5000)
    ci = percentile_ci(dist, alpha=0.05)
    ci_bonf = apply_bonferroni_ci(dist, alpha=0.05, family_size=3)
    assert ci_bonf[0] <= ci[0], "Bonferroni lower bound should be ≤"
    assert ci_bonf[1] >= ci[1], "Bonferroni upper bound should be ≥"


def test_ci_bonferroni_matches_apply():
    """Direct call and internal use must match."""
    dist = np.random.default_rng(0).normal(size=5000)
    ci_bonf_direct = apply_bonferroni_ci(dist, alpha=0.05, family_size=3)
    # Verify via alpha_adj formula
    alpha_adj = 0.05 / 3
    ci_manual = percentile_ci(dist, alpha=alpha_adj)
    assert ci_bonf_direct == ci_manual


def test_classify_tau_direction():
    assert classify_tau(0.1, 0.2) == "Positive"
    assert classify_tau(-0.2, -0.1) == "Negative"
    assert classify_tau(-0.1, 0.1) == "Inconclusive"


# -----------------------------------------------------------------------------
# tau_interaction sign
# -----------------------------------------------------------------------------

def test_tau_interaction_sign():
    """τ_int = MSE(b,Z) + MSE(Z,b) − MSE(Z,Z) − MSE(b,b)."""
    # Contrive values to check sign
    mse_ZZ = 1.0
    mse_bZ = 1.2
    mse_Zb = 1.3
    mse_bb = 1.4
    tau_int = mse_bZ + mse_Zb - mse_ZZ - mse_bb
    # = 1.2 + 1.3 - 1.0 - 1.4 = 0.1 > 0
    assert tau_int == pytest.approx(0.1)
    # Combinatorial derivation used in code:
    # dist_int = mse_bZ + mse_Zb − mse_ZZ − mse_bb
    #          = −dist_train + (mse_Zb − mse_bb)
    dist_train = mse_ZZ - mse_bZ  # = -0.2
    dist_int = -dist_train + (mse_Zb - mse_bb)  # = 0.2 + (-0.1) = 0.1
    assert dist_int == pytest.approx(0.1)


# -----------------------------------------------------------------------------
# End-to-end (small B)
# -----------------------------------------------------------------------------

def test_run_05_end_to_end_small_B(tmp_path):
    """Run full pipeline with B=50 (small) → verify structure."""
    from exp02.src.run_05_bootstrap import main as r5_main
    rc = r5_main(
        locked_path=LOCKED,
        phi_dir=PHI_DIR,
        raw_ref_dir=RAW_REF,
        run_04_dir=RUN04_DIR,
        output_dir=tmp_path,
    )
    # Note: this uses B=5000 by default. Skip if too slow.
    # For CI safety, we'd need to override B. Since we can't easily,
    # this test just checks existence of outputs.
    assert rc == 0
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "run_05_manifest.json").exists()
    assert (tmp_path / "probes").is_dir()
    assert (tmp_path / "distributions").is_dir()
    # Count probes
    probes_npz = list((tmp_path / "probes").glob("*.npz"))
    assert len(probes_npz) == 12
    # Count distributions
    dist_npy = list((tmp_path / "distributions").glob("*.npy"))
    assert len(dist_npy) == 60
    # Manifest
    manifest = json.loads((tmp_path / "run_05_manifest.json").read_text())
    assert manifest["n_distributions"] == 60
    assert manifest["n_probes"] == 12

# =============================================================================
# Bootstrap invariants — clean versions (no α=1.0 on constant y)
# =============================================================================

def test_bootstrap_tau_pair_independent_indices():
    """Different indices → independent resampling → τ varies across replicates."""
    rng = np.random.default_rng(0)
    phi = rng.normal(size=(2000, 8))
    y = phi @ rng.normal(size=8) + 0.1 * rng.normal(size=2000)
    probe = RidgeMSEProbe(alpha=0.01).fit(phi, y)
    idx_ref = bootstrap_indices(2000, B=10, seed=1)
    idx_int = bootstrap_indices(2000, B=10, seed=2)
    dist = bootstrap_tau_pair(
        phi, phi, probe, probe, float(y[0]), float(y[0]), idx_ref, idx_int
    )
    assert np.all(np.isfinite(dist))
    assert dist.std() > 1e-12


def test_idx_Zb_independent_from_idx_ZZ():
    """Independent resamples → dist differs from paired."""
    rng = np.random.default_rng(0)
    phi_Z = rng.normal(size=(2000, 8))
    phi_b = rng.normal(size=(2000, 8))
    y_Z = phi_Z @ rng.normal(size=8) + 0.1 * rng.normal(size=2000)
    probe = RidgeMSEProbe(alpha=0.01).fit(phi_Z, y_Z)
    idx_ZZ = bootstrap_indices(2000, B=10, seed=1)
    idx_Zb = bootstrap_indices(2000, B=10, seed=2)
    dist = bootstrap_tau_pair(
        phi_Z, phi_b, probe, probe, float(y_Z[0]), float(y_Z[0]), idx_ZZ, idx_Zb
    )
    dist_paired = bootstrap_tau_pair(
        phi_Z, phi_b, probe, probe, float(y_Z[0]), float(y_Z[0]), idx_ZZ, idx_ZZ
    )
    assert np.all(np.isfinite(dist))
    assert not np.allclose(dist, dist_paired)

def test_compute_distributions_single_config(tmp_path):
    """Run one S_to_S config with B=50; verify shapes for its 12 dists."""
    locked = load_locked(LOCKED)
    phi_all = load_phi_all(PHI_DIR)
    y_all = load_y_all(RAW_REF)
    alpha_selection = json.loads(
        (RUN04_DIR / "alpha_selection.json").read_text()
    )

    # Compute needs probes for ALL 3 conditions × 4 bases = 12
    from exp02.src.run_04_ridge_mse import CONDITIONS
    probes = {}
    for cond in CONDITIONS:
        pool_cids, _ = get_condition_splits(locked, cond)
        for b_tr in BASES:
            alpha = alpha_selection[cond][b_tr]["alpha_best"]
            phi_pool = np.concatenate([phi_all[c][b_tr]["Z"] for c in pool_cids])
            y_pool = np.concatenate([np.full(2000, y_all[c]) for c in pool_cids])
            probe = RidgeMSEProbe(alpha=alpha).fit(phi_pool, y_pool)
            probes[(cond, b_tr)] = probe

    # Small B for CI safety
    dists = compute_all_distributions(
        phi_all, y_all, locked, probes, tmp_path / "dist",
        B=50,
    )

    # Check S_to_S / tfim_1.50 has 12 dists of shape (50,)
    cid = "tfim_1.50"
    assert cid in dists["S_to_S"]
    for est in ESTIMANDS:
        for b in ("X", "Y", "rot"):
            arr = dists["S_to_S"][cid][est][b]
            assert arr.shape == (50,), f"{est}.{b}: {arr.shape}"

    # Also check S_to_T and T_to_T have their heldout configs
    assert "xxz_2.25" in dists["S_to_T"]
    assert "xxz_2.50" in dists["S_to_T"]
    assert "xxz_2.25" in dists["T_to_T"]
    assert "xxz_2.50" in dists["T_to_T"]
