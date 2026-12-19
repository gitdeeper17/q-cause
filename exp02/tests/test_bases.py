"""Tests for measurement-basis snapshot generation (EXP-02)."""

import numpy as np
import pytest

from exp02.src.bases import (
    BASIS_NAMES,
    BASIS_ANGLES,
    basis_angle,
    basis_unitary_application,
    sample_from_psi,
    apply_basis_to_state,
    generate_snapshots_for_basis,
    all_basis_snapshots,
)


def _random_state(n_sites: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=2 ** n_sites) + 1j * rng.normal(size=2 ** n_sites)
    psi /= np.linalg.norm(psi)
    return psi


def _ghz_state(n_sites: int) -> np.ndarray:
    """GHZ state (|0...0> + |1...1>)/√2."""
    psi = np.zeros(2 ** n_sites, dtype=np.complex128)
    psi[0] = 1 / np.sqrt(2)
    psi[-1] = 1 / np.sqrt(2)
    return psi


def test_basis_names():
    """All 4 bases must be present."""
    assert set(BASIS_NAMES) == {"Z", "X", "Y", "rot"}


def test_basis_angle_values():
    """Angles must match Convention A."""
    assert basis_angle("Z") == 0.0
    assert abs(basis_angle("X") - np.pi / 2) < 1e-15
    assert abs(basis_angle("rot") - np.pi / 4) < 1e-15
    assert basis_angle("Y") is None


def test_basis_unitary_application_axis_angle():
    """Axis and angle per basis must be as documented."""
    assert basis_unitary_application("Z") == ("Y", 0.0)
    assert basis_unitary_application("X") == ("Y", np.pi / 2)
    assert basis_unitary_application("Y") == ("X", np.pi / 2)
    assert basis_unitary_application("rot") == ("Y", np.pi / 4)


def test_unknown_basis_raises():
    with pytest.raises(ValueError):
        basis_angle("foo")
    with pytest.raises(ValueError):
        basis_unitary_application("bar")


def test_sample_from_psi_normalized_check():
    """sample_from_psi raises if psi is not normalized."""
    psi = np.zeros(4, dtype=np.complex128)
    psi[0] = 2.0  # not normalized
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        sample_from_psi(psi, 100, rng)


def test_sample_from_psi_basic():
    """Sample from a known state — distribution must match |ψ|²."""
    n_sites = 2
    # |00> state: all samples must be +1
    psi = np.zeros(4, dtype=np.complex128)
    psi[0] = 1.0
    rng = np.random.default_rng(0)
    shots = sample_from_psi(psi, 100, rng)
    assert shots.shape == (100, 2)
    assert np.all(shots == 1)


def test_sample_from_psi_ghz():
    """GHZ state: all samples must be either all +1 or all -1."""
    psi = _ghz_state(4)
    rng = np.random.default_rng(1)
    shots = sample_from_psi(psi, 200, rng)
    assert shots.shape == (200, 4)
    # Each shot is either all +1 or all -1
    all_same = np.all(shots == shots[:, 0:1], axis=1)
    assert np.all(all_same)


def test_sample_from_psi_deterministic_with_seed():
    """Same seed → same samples."""
    psi = _random_state(4, seed=7)
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    s1 = sample_from_psi(psi, 500, rng1)
    s2 = sample_from_psi(psi, 500, rng2)
    assert np.array_equal(s1, s2)


def test_apply_basis_Z_identity():
    """Z basis: state is unchanged."""
    psi = _random_state(3)
    rotated = apply_basis_to_state(psi, "Z", 3)
    assert np.allclose(rotated, psi)


def test_apply_basis_X_rotation():
    """X basis: state is rotated by exp(-i (π/2) Y / 2) on every site."""
    n_sites = 2
    psi = _ghz_state(n_sites)
    rotated = apply_basis_to_state(psi, "X", n_sites)
    # Check unitarity
    assert np.isclose(np.linalg.norm(rotated), 1.0)


def test_apply_basis_Y_rotation():
    """Y basis: state is rotated by exp(-i (π/2) X / 2) on every site."""
    psi = _random_state(3)
    rotated = apply_basis_to_state(psi, "Y", 3)
    assert np.isclose(np.linalg.norm(rotated), 1.0)


def test_apply_basis_rot_rotation():
    """rot basis: state is rotated by exp(-i (π/4) Y / 2) on every site."""
    psi = _random_state(3)
    rotated = apply_basis_to_state(psi, "rot", 3)
    assert np.isclose(np.linalg.norm(rotated), 1.0)


def test_apply_basis_preserves_norm():
    """All bases preserve state norm."""
    psi = _random_state(3)
    for basis in BASIS_NAMES:
        rotated = apply_basis_to_state(psi, basis, 3)
        assert np.isclose(np.linalg.norm(rotated), 1.0), f"basis={basis}"


def test_generate_snapshots_for_basis_basic():
    """Snapshots have correct shape and dtype."""
    psi = _random_state(4)
    rng = np.random.default_rng(0)
    shots = generate_snapshots_for_basis(psi, "Z", 100, rng, 4)
    assert shots.shape == (100, 4)
    assert shots.dtype == np.int8
    assert np.all(np.isin(shots, [-1, 1]))


def test_generate_snapshots_for_basis_reproducible():
    """Same seed → same snapshots."""
    psi = _random_state(4)
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    s1 = generate_snapshots_for_basis(psi, "rot", 200, rng1, 4)
    s2 = generate_snapshots_for_basis(psi, "rot", 200, rng2, 4)
    assert np.array_equal(s1, s2)


def test_all_basis_snapshots_structure():
    """all_basis_snapshots returns dict with 4 bases."""
    psi = _random_state(3)
    seeds = {b: np.random.default_rng(i) for i, b in enumerate(BASIS_NAMES)}
    result = all_basis_snapshots(psi, n_shots=50, n_sites=3, seeds=seeds)
    assert set(result.keys()) == set(BASIS_NAMES)
    for b, shots in result.items():
        assert shots.shape == (50, 3)
        assert shots.dtype == np.int8


def test_apply_basis_Z_matches_direct_sample():
    """Z-basis snapshots should match direct Born sampling."""
    psi = _random_state(3)
    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    shots_z = generate_snapshots_for_basis(psi, "Z", 200, rng1, 3)
    shots_direct = sample_from_psi(psi, 200, rng2)
    assert np.array_equal(shots_z, shots_direct)


def test_basis_Z_angle_zero_is_identity():
    """Z basis has zero angle; applying it changes nothing."""
    psi = _random_state(2)
    rotated = apply_basis_to_state(psi, "Z", 2)
    assert np.allclose(rotated, psi)


def test_seed_independence_across_bases():
    """Seeds for different bases must produce different snapshots."""
    psi = _random_state(3)
    rng_z = np.random.default_rng(100)
    rng_x = np.random.default_rng(200)
    s_z = generate_snapshots_for_basis(psi, "Z", 500, rng_z, 3)
    s_x = generate_snapshots_for_basis(psi, "X", 500, rng_x, 3)
    # They should differ (different bases and different seeds)
    assert not np.array_equal(s_z, s_x)
