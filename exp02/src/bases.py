"""Measurement-basis snapshot generation for EXP-02.

Frozen decisions (from exp02_locked.yaml):
- Sampling: Born sampling from |ψ|², consistent with EXP-01.
- Basis application: rotate the state by U(θ), then measure in Z
  (Convention A: O(θ) = cos(θ)Z + sin(θ)X, U(θ) = exp(-iθY/2)).
- M_AF²: reference value from ED, shared across all bases.
- Seed: deterministic derivation from (master_seed, basis, config).
"""

import numpy as np

from exp02.src.rotation import (
    rotation_angle_default,
    apply_local_rotation,
)

__all__ = [
    "BASIS_NAMES",
    "BASIS_ANGLES",
    "basis_angle",
    "basis_unitary_application",
    "sample_from_psi",
    "apply_basis_to_state",
    "generate_snapshots_for_basis",
    "all_basis_snapshots",
]

# Frozen basis names and angles (from exp02_locked.yaml)
BASIS_NAMES = ("Z", "X", "Y", "rot")

# Angles for each basis (in radians):
#   Z: 0
#   X: π/2
#   Y: π/2 around Y? No — Y basis is X-rotated? See notes below.
#   rot: π/4 around Y

# Convention A:
#   U(θ) = exp(-i θ Y / 2)
#   O(θ) = cos(θ) Z + sin(θ) X
#
# Basis definitions:
#   Z:    θ = 0        → O = Z
#   X:    θ = π/2      → O = X
#   Y:    cannot be obtained by Y-rotation (O(θ) only spans Z and X).
#         Y basis requires rotation around X or Z.
#         For EXP-02 we use Y = rotation around X by π/2 (or around Z).
#         See note in `apply_basis_to_state`.
#   rot:  θ = π/4      → O = (Z + X) / √2

BASIS_ANGLES = {
    "Z": 0.0,
    "X": np.pi / 2,
    "Y": None,          # Y requires different axis — see apply_basis_to_state
    "rot": rotation_angle_default,  # π/4
}


def basis_angle(basis: str) -> float:
    """Return the rotation angle for the given basis.

    For Z, X, rot: angle in radians.
    For Y: returns None (Y requires axis-specific handling).
    """
    if basis not in BASIS_ANGLES:
        raise ValueError(
            f"Unknown basis {basis!r}; expected one of {BASIS_NAMES}"
        )
    return BASIS_ANGLES[basis]


def basis_unitary_application(basis: str) -> tuple[str, float]:
    """Return (axis, angle) for the basis rotation.

    Convention A handles Z, X, rot with Y-axis rotation:
        Z:   axis=Y, angle=0
        X:   axis=Y, angle=π/2
        rot: axis=Y, angle=π/4

    Y basis requires rotation around X (or Z) by π/2.
    We use X-axis rotation: U_Y = exp(-i (π/2) X / 2).
    See notes in apply_basis_to_state.
    """
    if basis == "Z":
        return ("Y", 0.0)
    if basis == "X":
        return ("Y", np.pi / 2)
    if basis == "Y":
        return ("X", np.pi / 2)   # rotate around X by π/2
    if basis == "rot":
        return ("Y", rotation_angle_default)
    raise ValueError(f"Unknown basis {basis!r}")


def sample_from_psi(psi: np.ndarray, n_shots: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n_shots configurations from Born distribution |ψ|².

    Parameters
    ----------
    psi : np.ndarray
        Statevector of shape (2^n_sites,), complex128, normalized.
    n_shots : int
        Number of shots.
    rng : np.random.Generator
        Random number generator (caller provides seed via basis_seed).

    Returns
    -------
    np.ndarray
        int8 array of shape (n_shots, n_sites), entries ±1.

    Basis ordering: bit 0 = site 0 (most significant in state index).
    Convention: Z = +1 for bit 0, Z = -1 for bit 1.
    """
    probs = np.abs(psi) ** 2
    total = probs.sum()
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"psi not normalized: sum(|psi|^2) = {total}")

    n_states = psi.shape[0]
    n_sites = int(np.log2(n_states))
    if 2 ** n_sites != n_states:
        raise ValueError(f"psi length {n_states} is not a power of 2")

    # Sample state indices
    indices = rng.choice(n_states, size=n_shots, p=probs)

    # Convert state index to spin configuration
    # Bit convention: index 0 = |0...0> (all +1)
    # For site i (0-based, left to right):
    #   bit position in index = n_sites - 1 - i
    shots = np.empty((n_shots, n_sites), dtype=np.int8)
    for i in range(n_sites):
        bit = (indices >> (n_sites - 1 - i)) & 1
        # Z = +1 for bit 0, -1 for bit 1
        shots[:, i] = np.where(bit == 0, 1, -1)

    return shots


def apply_basis_to_state(
    psi: np.ndarray,
    basis: str,
    n_sites: int,
) -> np.ndarray:
    """Apply the measurement-basis rotation to a state.

    For Z, X, rot: uses Convention A (Y-axis rotation) — implemented
    via apply_local_rotation.

    For Y: uses X-axis rotation U_Y = exp(-i (π/2) X / 2) applied to
    all sites. This is implemented here (local, per-site), and verified
    in tests.

    Parameters
    ----------
    psi : np.ndarray
        Statevector of shape (2^n_sites,), complex128.
    basis : str
        One of {"Z", "X", "Y", "rot"}.
    n_sites : int
        Number of sites.

    Returns
    -------
    np.ndarray
        Rotated statevector.
    """
    axis, angle = basis_unitary_application(basis)

    if basis == "Z":
        # No rotation
        return psi.copy()

    if axis == "Y":
        # Use rotation.py's apply_local_rotation
        rotated = psi.copy()
        for site in range(n_sites):
            rotated = apply_local_rotation(rotated, angle, n_sites, site)
        return rotated

    if axis == "X":
        # Y-basis: U_Y = exp(-i (π/2) X / 2) on every site
        # Single-site matrix: cos(π/4) I - i sin(π/4) X
        c = np.cos(angle / 2)
        s = np.sin(angle / 2)
        U_single = np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)

        rotated = psi.copy()
        for site in range(n_sites):
            reshaped = rotated.reshape((2,) * n_sites)
            moved = np.moveaxis(reshaped, site, 0)
            moved = np.tensordot(U_single, moved, axes=([1], [0]))
            moved = np.moveaxis(moved, 0, site)
            rotated = moved.reshape(psi.shape)
        return rotated

    raise ValueError(f"Unexpected axis {axis!r} for basis {basis!r}")


def generate_snapshots_for_basis(
    psi: np.ndarray,
    basis: str,
    n_shots: int,
    rng: np.random.Generator,
    n_sites: int,
) -> np.ndarray:
    """Generate Z-basis snapshots for a given measurement basis.

    1. Rotate the state by U (Convention A) for the given basis.
    2. Sample from Born distribution in Z basis (as EXP-01).

    Parameters
    ----------
    psi : np.ndarray
        Ground state (normalized), shape (2^n_sites,).
    basis : str
        One of {"Z", "X", "Y", "rot"}.
    n_shots : int
        Number of shots.
    rng : np.random.Generator
        Random generator (seeded via basis_seed).
    n_sites : int
        Number of sites.

    Returns
    -------
    np.ndarray
        int8 array of shape (n_shots, n_sites), entries ±1.
    """
    rotated = apply_basis_to_state(psi, basis, n_sites)
    return sample_from_psi(rotated, n_shots, rng)


def all_basis_snapshots(
    psi: np.ndarray,
    n_shots: int,
    n_sites: int,
    seeds: dict[str, np.random.Generator],
) -> dict[str, np.ndarray]:
    """Generate snapshots for all bases.

    Parameters
    ----------
    psi : np.ndarray
        Ground state, shape (2^n_sites,).
    n_shots : int
        Number of shots per basis.
    n_sites : int
        Number of sites.
    seeds : dict[str, np.random.Generator]
        Mapping basis → random generator.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping basis → snapshots (int8, shape (n_shots, n_sites)).
    """
    return {
        basis: generate_snapshots_for_basis(
            psi, basis, n_shots, seeds[basis], n_sites
        )
        for basis in BASIS_NAMES
    }
