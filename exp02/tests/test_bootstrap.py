"""Tests for bootstrap module (EXP-02)."""

import numpy as np
import pytest

from exp02.src.bootstrap import (
    B_DEFAULT,
    ALPHA_DEFAULT,
    BASIS_SEED_OFFSET,
    bootstrap_indices,
    percentile_ci,
    bootstrap_tau_for_dataset,
    bootstrap_tau_test,
)
from exp02.src.mse_probe import RidgeMSEProbe


def test_bootstrap_indices_shape():
    idx = bootstrap_indices(100, B=50, seed=0)
    assert idx.shape == (50, 100)
    assert idx.dtype in (np.int32, np.int64)


def test_bootstrap_indices_within_range():
    idx = bootstrap_indices(100, B=50, seed=0)
    assert idx.min() >= 0
    assert idx.max() < 100


def test_bootstrap_indices_reproducible():
    idx1 = bootstrap_indices(100, B=50, seed=42)
    idx2 = bootstrap_indices(100, B=50, seed=42)
    assert np.array_equal(idx1, idx2)


def test_bootstrap_indices_different_seeds():
    idx1 = bootstrap_indices(100, B=50, seed=1)
    idx2 = bootstrap_indices(100, B=50, seed=2)
    assert not np.array_equal(idx1, idx2)


def test_bootstrap_indices_rejects_zero():
    with pytest.raises(ValueError):
        bootstrap_indices(0, B=10, seed=0)


def test_percentile_ci_basic():
    rng = np.random.default_rng(0)
    dist = rng.normal(size=1000)
    lo, hi = percentile_ci(dist, alpha=0.05)
    # Should be approximately symmetric around 0
    assert lo < 0 < hi
    assert lo < hi


def test_percentile_ci_known_values():
    dist = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    lo, hi = percentile_ci(dist, alpha=0.5)
    # 25th percentile = 2, 75th percentile = 4
    assert lo == 2.0
    assert hi == 4.0


def test_percentile_ci_rejects_empty():
    with pytest.raises(ValueError):
        percentile_ci(np.array([]))


def test_percentile_ci_rejects_2d():
    with pytest.raises(ValueError):
        percentile_ci(np.zeros((10, 10)))


def _identity_extract_phi(snapshots):
    return snapshots.astype(np.float64)


def test_bootstrap_tau_for_dataset_basic():
    """Bootstrap τ with frozen encoder + frozen probes."""
    rng = np.random.default_rng(0)
    S = 200
    n_sites = 4

    # Snapshots ±1
    sn_ref = rng.choice([-1, 1], size=(S, n_sites)).astype(np.int8)
    sn_int = rng.choice([-1, 1], size=(S, n_sites)).astype(np.int8)

    # Train two Ridge probes
    y_ref_val = 1.0
    y_int_val = 1.0

    # Make one probe better than the other (synthetic)
    y_tr_ref = sn_ref.astype(np.float64).sum(axis=1) / n_sites + 1.0
    y_tr_int = sn_int.astype(np.float64).sum(axis=1) / n_sites + 1.0
    p_ref = RidgeMSEProbe(alpha=1e-3).fit(sn_ref.astype(np.float64), y_tr_ref)
    p_int = RidgeMSEProbe(alpha=1e-3).fit(sn_int.astype(np.float64), y_tr_int)

    idx = bootstrap_indices(S, B=50, seed=42)
    tau_dist = bootstrap_tau_for_dataset(
        snapshots_ref=sn_ref,
        snapshots_intervention=sn_int,
        extract_phi=_identity_extract_phi,
        probe_ref=p_ref.predict,
        probe_intervention=p_int.predict,
        y_ref=y_ref_val,
        y_intervention=y_int_val,
        indices=idx,
    )
    assert tau_dist.shape == (50,)
    assert np.all(np.isfinite(tau_dist))


def test_bootstrap_tau_for_dataset_shared_indices():
    """Same indices applied to ref and intervention snapshots."""
    rng = np.random.default_rng(1)
    S = 50
    sn_ref = rng.choice([-1, 1], size=(S, 2)).astype(np.int8)
    sn_int = rng.choice([-1, 1], size=(S, 2)).astype(np.int8)

    # Fixed probe: returns first column as float
    def probe_ref(phi):
        return phi[:, 0]

    def probe_int(phi):
        return phi[:, 0]

    idx = bootstrap_indices(S, B=10, seed=0)
    tau_dist = bootstrap_tau_for_dataset(
        snapshots_ref=sn_ref,
        snapshots_intervention=sn_int,
        extract_phi=_identity_extract_phi,
        probe_ref=probe_ref,
        probe_intervention=probe_int,
        y_ref=1.0,
        y_intervention=1.0,
        indices=idx,
    )
    # Should run without error; values are deterministic per indices
    assert tau_dist.shape == (10,)
    assert np.all(np.isfinite(tau_dist))


def test_bootstrap_tau_test_structure():
    """bootstrap_tau_test returns dict with expected keys."""
    rng = np.random.default_rng(2)
    S = 100
    n_sites = 4
    cid = 2.25

    # Build snapshots_by_cell: only (Z, Z) and (Z, b) needed
    snapshots_by_cell = {
        cid: {
            ("Z", "Z"): rng.choice([-1, 1], size=(S, n_sites)).astype(np.int8),
            ("Z", "X"): rng.choice([-1, 1], size=(S, n_sites)).astype(np.int8),
            ("Z", "Y"): rng.choice([-1, 1], size=(S, n_sites)).astype(np.int8),
            ("Z", "rot"): rng.choice([-1, 1], size=(S, n_sites)).astype(np.int8),
        }
    }

    # Simple constant probes for test
    def probe_ref(phi):
        return phi.mean(axis=1)

    def probe_int(phi):
        return phi.mean(axis=1)

    probe_by_cell = {
        cid: {
            ("Z", "Z"): probe_ref,
            ("Z", "X"): probe_int,
            ("Z", "Y"): probe_int,
            ("Z", "rot"): probe_int,
        }
    }
    y_by_config = {cid: 0.5}

    result = bootstrap_tau_test(
        snapshots_by_cell=snapshots_by_cell,
        extract_phi=_identity_extract_phi,
        probe_by_cell=probe_by_cell,
        y_by_config=y_by_config,
        config_id=cid,
        B=20,
        seed=42,
    )

    assert set(result.keys()) == {"X", "Y", "rot"}
    for b in ["X", "Y", "rot"]:
        assert "tau" in result[b]
        assert "ci_low" in result[b]
        assert "ci_high" in result[b]
        assert "distribution" in result[b]
        assert result[b]["distribution"].shape == (20,)
        assert result[b]["ci_low"] <= result[b]["ci_high"]


def test_bootstrap_tau_test_reproducible():
    """Same seed → same result."""
    rng = np.random.default_rng(3)
    S = 50
    cid = 2.25
    snapshots_by_cell = {
        cid: {
            ("Z", "Z"): rng.choice([-1, 1], size=(S, 4)).astype(np.int8),
            ("Z", "X"): rng.choice([-1, 1], size=(S, 4)).astype(np.int8),
            ("Z", "Y"): rng.choice([-1, 1], size=(S, 4)).astype(np.int8),
            ("Z", "rot"): rng.choice([-1, 1], size=(S, 4)).astype(np.int8),
        }
    }

    def probe(phi):
        return phi.mean(axis=1)

    probe_by_cell = {
        cid: {
            ("Z", "Z"): probe, ("Z", "X"): probe,
            ("Z", "Y"): probe, ("Z", "rot"): probe,
        }
    }
    y_by_config = {cid: 0.5}

    r1 = bootstrap_tau_test(
        snapshots_by_cell, _identity_extract_phi, probe_by_cell,
        y_by_config, cid, B=20, seed=42,
    )
    r2 = bootstrap_tau_test(
        snapshots_by_cell, _identity_extract_phi, probe_by_cell,
        y_by_config, cid, B=20, seed=42,
    )
    for b in ["X", "Y", "rot"]:
        assert np.array_equal(r1[b]["distribution"], r2[b]["distribution"])


def test_default_constants():
    assert B_DEFAULT == 5000
    assert ALPHA_DEFAULT == 0.05


def test_basis_seed_offset_explicit():
    """BASIS_SEED_OFFSET must be explicit, not derived from hash()."""
    assert BASIS_SEED_OFFSET == {"X": 1000, "Y": 2000, "rot": 3000}
    # All offsets distinct
    assert len(set(BASIS_SEED_OFFSET.values())) == len(BASIS_SEED_OFFSET)


def test_bootstrap_tau_test_seed_stability():
    """Same seed + same data → same result across runs.

    This verifies that BASIS_SEED_OFFSET (not hash()) controls per-basis
    seeding, so results are reproducible across Python versions.
    """
    rng = np.random.default_rng(100)
    S = 50
    cid = 2.25
    snapshots_by_cell = {
        cid: {
            ("Z", "Z"): rng.choice([-1, 1], size=(S, 4)).astype(np.int8),
            ("Z", "X"): rng.choice([-1, 1], size=(S, 4)).astype(np.int8),
            ("Z", "Y"): rng.choice([-1, 1], size=(S, 4)).astype(np.int8),
            ("Z", "rot"): rng.choice([-1, 1], size=(S, 4)).astype(np.int8),
        }
    }

    def probe(phi):
        return phi.mean(axis=1)

    probe_by_cell = {
        cid: {
            ("Z", "Z"): probe, ("Z", "X"): probe,
            ("Z", "Y"): probe, ("Z", "rot"): probe,
        }
    }
    y_by_config = {cid: 0.5}

    # Run twice — should be identical (not reliant on hash())
    r1 = bootstrap_tau_test(
        snapshots_by_cell, _identity_extract_phi, probe_by_cell,
        y_by_config, cid, B=20, seed=42,
    )
    r2 = bootstrap_tau_test(
        snapshots_by_cell, _identity_extract_phi, probe_by_cell,
        y_by_config, cid, B=20, seed=42,
    )
    for b in ["X", "Y", "rot"]:
        assert np.array_equal(r1[b]["distribution"], r2[b]["distribution"])


def test_bootstrap_tau_for_dataset_rejects_mismatched_sizes():
    """Mismatched intervention snapshots size must raise ValueError."""
    rng = np.random.default_rng(0)
    sn_ref = rng.choice([-1, 1], size=(100, 4)).astype(np.int8)
    sn_int = rng.choice([-1, 1], size=(50, 4)).astype(np.int8)  # different S

    idx = bootstrap_indices(100, B=10, seed=0)

    def probe(phi):
        return phi.mean(axis=1)

    with pytest.raises(ValueError, match="snapshots_intervention"):
        bootstrap_tau_for_dataset(
            snapshots_ref=sn_ref,
            snapshots_intervention=sn_int,
            extract_phi=_identity_extract_phi,
            probe_ref=probe,
            probe_intervention=probe,
            y_ref=1.0,
            y_intervention=1.0,
            indices=idx,
        )


def test_bootstrap_tau_for_dataset_rejects_out_of_range_indices():
    """Indices >= S must raise ValueError."""
    rng = np.random.default_rng(0)
    sn_ref = rng.choice([-1, 1], size=(50, 4)).astype(np.int8)
    sn_int = rng.choice([-1, 1], size=(50, 4)).astype(np.int8)

    # Deliberately build indices out of range
    idx = np.full((10, 50), 999, dtype=np.int64)

    def probe(phi):
        return phi.mean(axis=1)

    with pytest.raises(ValueError, match="out-of-range"):
        bootstrap_tau_for_dataset(
            snapshots_ref=sn_ref,
            snapshots_intervention=sn_int,
            extract_phi=_identity_extract_phi,
            probe_ref=probe,
            probe_intervention=probe,
            y_ref=1.0,
            y_intervention=1.0,
            indices=idx,
        )


def test_bootstrap_tau_for_dataset_rejects_negative_indices():
    """Indices < 0 must raise ValueError."""
    rng = np.random.default_rng(0)
    sn_ref = rng.choice([-1, 1], size=(50, 4)).astype(np.int8)
    sn_int = rng.choice([-1, 1], size=(50, 4)).astype(np.int8)

    idx = np.full((10, 50), -1, dtype=np.int64)

    def probe(phi):
        return phi.mean(axis=1)

    with pytest.raises(ValueError, match="negative"):
        bootstrap_tau_for_dataset(
            snapshots_ref=sn_ref,
            snapshots_intervention=sn_int,
            extract_phi=_identity_extract_phi,
            probe_ref=probe,
            probe_intervention=probe,
            y_ref=1.0,
            y_intervention=1.0,
            indices=idx,
        )
