"""Tests for run_01 — generate all bases (EXP-02)."""

import json
from pathlib import Path

import numpy as np
import pytest

from exp02.src.run_01_generate_all_bases import (
    SHOTS_PER_CONFIG_BASIS,
    BASES,
    N_SITES,
    derive_seed,
    config_id,
    load_raw_ref,
    sample_from_psi,
    apply_basis_to_state,
    generate_snapshots_for_basis,
    save_snapshots,
    build_reuse_map,
)


def test_constants():
    assert SHOTS_PER_CONFIG_BASIS == 2000
    assert set(BASES) == {"Z", "X", "Y", "rot"}
    assert N_SITES == 12


def test_derive_seed_deterministic():
    """Same inputs → same seed."""
    s1 = derive_seed(12345, "ed", "tfim", "0.50")
    s2 = derive_seed(12345, "ed", "tfim", "0.50")
    assert s1 == s2


def test_derive_seed_different_inputs():
    """Different inputs → different seeds."""
    s1 = derive_seed(12345, "ed", "tfim", "0.50")
    s2 = derive_seed(12345, "ed", "tfim", "0.90")
    assert s1 != s2


def test_derive_seed_stable_across_calls():
    """Repeated calls with same args → same value."""
    for _ in range(10):
        assert derive_seed(20261219, "data_gen", "tfim_0.50", "Z") == \
               derive_seed(20261219, "data_gen", "tfim_0.50", "Z")


def test_config_id_format():
    assert config_id("tfim", 0.5) == "tfim_0.50"
    assert config_id("xxz", 0.0) == "xxz_0.00"
    assert config_id("xxz", 1.25) == "xxz_1.25"
    assert config_id("xxz", 2.5) == "xxz_2.50"


def test_load_raw_ref_finds_16():
    """load_raw_ref loads all 16 reference files."""
    refs = load_raw_ref(Path("exp01/data/raw_ref"))
    assert len(refs) == 16
    assert "tfim_0.50" in refs
    assert "tfim_1.50" in refs
    assert "xxz_0.00" in refs
    assert "xxz_2.50" in refs


def test_load_raw_ref_fields():
    """Each reference has required fields."""
    refs = load_raw_ref(Path("exp01/data/raw_ref"))
    for cid, r in refs.items():
        assert "model" in r
        assert "param_value" in r
        assert "energy" in r
        assert "maf2_ref" in r
        assert "admitted_for_sampling" in r
        assert r["admitted_for_sampling"] is True


def test_sample_from_psi_basic():
    """Sample from |00> state → all +1."""
    psi = np.zeros(4, dtype=np.complex128)
    psi[0] = 1.0
    rng = np.random.default_rng(0)
    shots = sample_from_psi(psi, 100, rng)
    assert shots.shape == (100, 2)
    assert np.all(shots == 1)


def test_sample_from_psi_normalization_check():
    """Non-normalized psi → ValueError."""
    psi = np.zeros(4, dtype=np.complex128)
    psi[0] = 2.0
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        sample_from_psi(psi, 100, rng)


def test_apply_basis_Z_identity():
    """Z basis: state unchanged."""
    rng = np.random.default_rng(0)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    rotated = apply_basis_to_state(psi, "Z", 4)
    assert np.allclose(rotated, psi)


def test_apply_basis_preserves_norm():
    """All bases preserve state norm."""
    rng = np.random.default_rng(1)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    for basis in BASES:
        rotated = apply_basis_to_state(psi, basis, 4)
        assert np.isclose(np.linalg.norm(rotated), 1.0)


def test_generate_snapshots_for_basis_shape():
    """Snapshots shape and dtype are correct."""
    rng = np.random.default_rng(2)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    shots, used_seed = generate_snapshots_for_basis(psi, "Z", 100, 4, seed=42)
    assert shots.shape == (100, 4)
    assert shots.dtype == np.int8
    assert used_seed == 42


def test_generate_snapshots_for_basis_reproducible():
    """Same seed → same snapshots."""
    rng = np.random.default_rng(3)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    s1, _ = generate_snapshots_for_basis(psi, "X", 100, 4, seed=42)
    s2, _ = generate_snapshots_for_basis(psi, "X", 100, 4, seed=42)
    assert np.array_equal(s1, s2)


def test_save_snapshots_roundtrip(tmp_path):
    """Save then load should recover the same data."""
    rng = np.random.default_rng(4)
    shots = rng.choice([-1, 1], size=(50, 4)).astype(np.int8)
    path = tmp_path / "Z" / "tfim_0.50.npz"
    save_snapshots(
        snapshots=shots,
        config_id="tfim_0.50",
        family="tfim",
        param_name="h",
        param_value=0.5,
        basis="Z",
        seed=42,
        energy_ref=-12.76,
        output_path=path,
    )
    assert path.exists()
    d = np.load(path, allow_pickle=True)
    assert d["snapshots"].shape == (50, 4)
    assert str(d["config_id"]) == "tfim_0.50"
    assert str(d["basis"]) == "Z"
    assert int(d["seed"]) == 42
    assert int(d["n_shots"]) == 50
    assert int(d["N"]) == 4
    assert float(d["energy_ref"]) == -12.76


def test_build_reuse_map():
    """reuse_map has correct structure."""
    cids = ["tfim_0.50", "xxz_0.00"]
    rm = build_reuse_map(cids)
    assert set(rm.keys()) == set(cids)
    for cid in cids:
        assert set(rm[cid].keys()) == set(BASES)
        for b in BASES:
            assert rm[cid][b] == list(BASES)  # all 4 training bases reuse
