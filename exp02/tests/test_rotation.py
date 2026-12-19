"""Tests for rotation convention (frozen in exp02_locked.yaml)."""

import numpy as np
import pytest

from exp02.src.rotation import (
    rotation_angle_default,
    rotation_single_site,
    rotation_unitary,
    apply_local_rotation,
    rotated_observable,
    verify_convention,
)


def test_single_site_unitary():
    """U(θ) must be unitary."""
    for theta in [0.0, np.pi / 4, np.pi / 2, np.pi]:
        U = rotation_single_site(theta)
        eye = np.eye(2, dtype=np.complex128)
        assert np.allclose(U @ U.conj().T, eye, atol=1e-12)


def test_rotation_convention_45_deg():
    """Verify the frozen convention at 45°."""
    verify_convention(rotation_angle_default, n_sites=2)


def test_rotation_convention_zero_deg():
    """At θ=0, O(0) = Z."""
    verify_convention(0.0, n_sites=2)


def test_rotation_convention_90_deg():
    """At θ=90°, O(90°) = X."""
    verify_convention(np.pi / 2, n_sites=2)


def test_rotation_convention_every_site():
    """Verify on every site of a small chain."""
    verify_convention(rotation_angle_default, n_sites=4)


def test_wrong_sign_convention_fails():
    """The opposite sign convention U'(θ) = exp(+i θ Y / 2) yields
    O'(θ) = cos(θ) Z − sin(θ) X, which must fail the frozen convention check.
    """
    theta = np.pi / 4
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    U_wrong = np.array([[c, s], [-s, c]], dtype=np.complex128)
    U0_full = np.kron(U_wrong, np.eye(2, dtype=np.complex128))
    Z0 = np.kron(Z, np.eye(2, dtype=np.complex128))
    X0 = np.kron(X, np.eye(2, dtype=np.complex128))

    lhs = U0_full @ Z0 @ U0_full.conj().T
    rhs_right = np.cos(theta) * Z0 + np.sin(theta) * X0
    rhs_wrong = np.cos(theta) * Z0 - np.sin(theta) * X0

    assert np.allclose(lhs, rhs_wrong, atol=1e-12)
    assert not np.allclose(lhs, rhs_right, atol=1e-6)


def test_dense_unitary_matches_local_application():
    """Dense U and apply_local_rotation must match on small chains."""
    theta = np.pi / 4
    n_sites = 4
    rng = np.random.default_rng(0)
    state = rng.normal(size=2 ** n_sites) + 1j * rng.normal(size=2 ** n_sites)
    state /= np.linalg.norm(state)

    U = rotation_unitary(theta, n_sites)
    dense_result = U @ state

    local_result = state.copy()
    for site in range(n_sites):
        local_result = apply_local_rotation(local_result, theta, n_sites, site)

    assert np.allclose(dense_result, local_result, atol=1e-12)


def test_measurement_via_rotation_matches_observable():
    """⟨ψ_θ| Z_i |ψ_θ⟩ == ⟨ψ| O(θ)_i |ψ⟩ for every site."""
    rng = np.random.default_rng(42)
    n_sites = 4
    psi = rng.normal(size=2 ** n_sites) + 1j * rng.normal(size=2 ** n_sites)
    psi /= np.linalg.norm(psi)

    theta = np.pi / 4
    U = rotation_unitary(theta, n_sites)
    psi_theta = U.conj().T @ psi

    for site in range(n_sites):
        Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        I = np.eye(2, dtype=np.complex128)
        Z_site = np.kron(
            np.kron(np.eye(2 ** site), Z),
            np.eye(2 ** (n_sites - site - 1))
        )
        lhs = np.vdot(psi_theta, Z_site @ psi_theta)

        O = rotated_observable(theta)
        O_site = np.kron(
            np.kron(np.eye(2 ** site), O),
            np.eye(2 ** (n_sites - site - 1))
        )
        rhs = np.vdot(psi, O_site @ psi)

        assert np.allclose(lhs, rhs, atol=1e-12), f"site {site}"


def test_observable_shape_and_hermiticity():
    """O(θ) must be 2×2 Hermitian, and O(θ)² = I for real θ."""
    for theta in [0.0, np.pi / 4, np.pi / 2, np.pi]:
        O = rotated_observable(theta)
        assert O.shape == (2, 2)
        assert np.allclose(O, O.conj().T, atol=1e-12)
        assert np.allclose(O @ O, np.eye(2), atol=1e-12)


def test_rotation_angle_default_is_pi_over_4():
    """The frozen default angle must be π/4."""
    assert abs(rotation_angle_default - np.pi / 4) < 1e-15
