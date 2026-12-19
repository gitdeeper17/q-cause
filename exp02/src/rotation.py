"""Rotation module for EXP-02 measurement-basis interventions.

Convention (frozen in exp02_locked.yaml):
    O(θ) = cos(θ) Z + sin(θ) X
    U(θ) = exp(-i θ Y / 2)
    |ψ_θ⟩ = U†(θ) |ψ⟩

Measurement of Z on |ψ_θ⟩ yields expectation values of O(θ) on |ψ⟩.

This is the only convention used in EXP-02. The sign of the X-component
is tied to this convention. Any deviation must be documented explicitly.
"""

import numpy as np

__all__ = [
    "rotation_angle_default",
    "rotation_single_site",
    "rotation_unitary",
    "apply_local_rotation",
    "rotated_observable",
    "verify_convention",
]

# Default angle: 45° = π/4
rotation_angle_default = np.pi / 4.0


def rotation_single_site(theta: float) -> np.ndarray:
    """Return the 2×2 single-site unitary U(θ) = exp(-i θ Y / 2).

    Parameters
    ----------
    theta : float
        Rotation angle in radians.

    Returns
    -------
    np.ndarray
        2×2 unitary matrix, complex128.
    """
    c = np.cos(theta / 2.0)
    s = np.sin(theta / 2.0)
    # exp(-i θ Y / 2) = cos(θ/2) I - i sin(θ/2) Y
    # Y = [[0, -i], [i, 0]]  →  -i Y = [[0, -1], [1, 0]]
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def rotation_unitary(theta: float, n_sites: int) -> np.ndarray:
    """Return U(θ) = ⊗_i exp(-i θ Y_i / 2) as a dense 2^n × 2^n matrix.

    WARNING: exponential in n_sites. Use only for small tests (n_sites ≤ 6).
    For n_sites = 12, use apply_local_rotation() instead.
    """
    if n_sites < 1:
        raise ValueError(f"n_sites must be >= 1, got {n_sites}")
    if n_sites > 6:
        raise ValueError(
            f"rotation_unitary() is for small tests only (n_sites <= 6). "
            f"For n_sites={n_sites}, use apply_local_rotation()."
        )
    single = rotation_single_site(theta)
    U = single
    for _ in range(n_sites - 1):
        U = np.kron(U, single)
    return U


def apply_local_rotation(
    state: np.ndarray,
    theta: float,
    n_sites: int,
    site: int,
) -> np.ndarray:
    """Apply U(θ) = exp(-i θ Y_site / 2) to a single site of a statevector.

    Parameters
    ----------
    state : np.ndarray
        Statevector of shape (2^n_sites,), complex128.
    theta : float
        Rotation angle in radians.
    n_sites : int
        Number of sites.
    site : int
        Site index (0-based, left to right).

    Returns
    -------
    np.ndarray
        Rotated statevector of the same shape.
    """
    if not (0 <= site < n_sites):
        raise ValueError(f"site must be in [0, {n_sites}), got {site}")
    if state.shape != (2 ** n_sites,):
        raise ValueError(
            f"state must have shape ({2 ** n_sites},), got {state.shape}"
        )

    U = rotation_single_site(theta)
    reshaped = state.reshape((2,) * n_sites)
    moved = np.moveaxis(reshaped, site, 0)
    moved = np.tensordot(U, moved, axes=([1], [0]))
    moved = np.moveaxis(moved, 0, site)
    return moved.reshape(state.shape)


def rotated_observable(theta: float) -> np.ndarray:
    """Return O(θ) = cos(θ) Z + sin(θ) X as a 2×2 matrix."""
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    return np.cos(theta) * Z + np.sin(theta) * X


def verify_convention(theta: float, n_sites: int = 2, tol: float = 1e-12) -> None:
    """Verify U(θ) Z U†(θ) == cos(θ) Z + sin(θ) X on every site.

    Uses rotation_unitary() for small n_sites only (n_sites ≤ 6).
    For larger systems, test via apply_local_rotation() on random states.
    """
    if n_sites > 6:
        raise ValueError(
            "verify_convention() is for small tests only (n_sites <= 6)."
        )
    I = np.eye(2, dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    U = rotation_unitary(theta, n_sites=n_sites)

    for site in range(n_sites):
        Z_site = Z.copy()
        X_site = X.copy()
        for _ in range(n_sites - 1):
            Z_site = np.kron(Z_site, I)
            X_site = np.kron(X_site, I)
        lhs = U @ Z_site @ U.conj().T
        rhs = np.cos(theta) * Z_site + np.sin(theta) * X_site
        diff = np.linalg.norm(lhs - rhs)
        if diff > tol:
            raise AssertionError(
                f"Convention check failed on site {site}: diff={diff}"
            )
