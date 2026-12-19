"""Independent ED solver for EXP-02.

This module re-implements the mathematical operations of the Lanczos
eigensolver and the TFIM/XXZ Hamiltonian matvecs, without importing
anything from `exp01/src/`.

Conventions (matching EXP-01):
- Pauli operators in Z basis.
- Site ordering: bit 0 = site 0 (most significant in state index).
- Z = +1 for bit 0, Z = -1 for bit 1.
- N = 12, periodic boundary conditions (PBC).

Lanczos parameters (frozen from EXP-01):
- LANCZOS_N_ITER = 200
- LANCZOS_TOL = 1e-10
- deterministic seed (default 0)

Note on degenerate ground states:
Matching E0 alone does not establish matching ψ0. This module uses E0 as
a sanity check against the reference. It does not require element-wise
equality of ψ0.
"""

import numpy as np

__all__ = [
    "LANCZOS_N_ITER",
    "LANCZOS_TOL",
    "LANCZOS_SEED",
    "lanczos_lowest",
    "make_tfim_matvec",
    "make_xxz_matvec",
]

LANCZOS_N_ITER = 200
LANCZOS_TOL = 1e-10
LANCZOS_SEED = 0


def lanczos_lowest(
    matvec,
    dim: int,
    n_iter: int = LANCZOS_N_ITER,
    tol: float = LANCZOS_TOL,
    seed: int = LANCZOS_SEED,
) -> tuple[float, np.ndarray]:
    """Matrix-free Lanczos to find the lowest eigenvalue and eigenvector.

    Returns (E0, ψ0) where ψ0 is unit-normalized, complex128.
    """
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.complex128)
    v /= np.linalg.norm(v)

    v_prev = np.zeros_like(v)
    beta_prev = 0.0

    alphas = np.empty(n_iter, dtype=np.float64)
    betas = np.empty(n_iter, dtype=np.float64)
    V = np.empty((n_iter, dim), dtype=np.complex128)

    n_actual = n_iter

    for j in range(n_iter):
        V[j] = v
        w = matvec(v)
        if j > 0:
            w = w - beta_prev * v_prev

        alpha = float(np.vdot(v, w).real)
        alphas[j] = alpha
        w = w - alpha * v

        beta = float(np.linalg.norm(w))
        if beta < tol:
            n_actual = j + 1
            break

        betas[j] = beta
        v_prev = v
        v = w / beta
        beta_prev = beta

    alphas = alphas[:n_actual]
    betas = betas[:n_actual - 1]
    V = V[:n_actual]

    T = np.diag(alphas)
    if len(betas) > 0:
        T += np.diag(betas, k=1) + np.diag(betas, k=-1)

    evals, evecs = np.linalg.eigh(T)
    E0 = float(evals[0].real)

    coeffs = evecs[:, 0]
    psi0 = coeffs @ V
    psi0 = psi0 / np.linalg.norm(psi0)

    return E0, psi0


def make_tfim_matvec(N: int, h: float):
    """Return matvec for 1D TFIM with PBC.

    H_TFIM(h) = -Σ Z_i Z_{i+1} - h Σ X_i
    """
    dim = 2 ** N

    # Precompute Z_i Z_{i+1} diagonal (for PBC, includes bond N-1 → 0)
    zz_diag = np.zeros(dim, dtype=np.float64)
    for idx in range(dim):
        z_string = 0.0
        for i in range(N):
            bit_i = (idx >> (N - 1 - i)) & 1
            bit_j = (idx >> (N - 1 - (i + 1) % N)) & 1
            z_i = 1.0 if bit_i == 0 else -1.0
            z_j = 1.0 if bit_j == 0 else -1.0
            z_string += z_i * z_j
        zz_diag[idx] = -z_string

    # X_i flip masks
    flip_masks = [1 << (N - 1 - i) for i in range(N)]

    def matvec(v: np.ndarray) -> np.ndarray:
        result = zz_diag * v

        for mask in flip_masks:
            flipped = np.arange(dim) ^ mask
            result = result - h * v[flipped]

        return result

    return matvec


def make_xxz_matvec(N: int, delta: float):
    """Return matvec for 1D XXZ with PBC.

    H_XXZ(Δ) = Σ (X_i X_{i+1} + Y_i Y_{i+1} + Δ Z_i Z_{i+1})
    """
    dim = 2 ** N

    # Z_i Z_{i+1} diagonal
    zz_diag = np.zeros(dim, dtype=np.float64)
    for idx in range(dim):
        z_sum = 0.0
        for i in range(N):
            bit_i = (idx >> (N - 1 - i)) & 1
            bit_j = (idx >> (N - 1 - (i + 1) % N)) & 1
            z_i = 1.0 if bit_i == 0 else -1.0
            z_j = 1.0 if bit_j == 0 else -1.0
            z_sum += z_i * z_j
        zz_diag[idx] = delta * z_sum

    # X_i X_{i+1} + Y_i Y_{i+1} — flips two adjacent bits
    # XX flips both bits; YY also flips both but with a sign
    # YY |00> = -|11>, YY |11> = -|00>, YY |01> = +|10>, YY |10> = +|01>
    # Combined XX + YY:
    #   |00> ↔ |11> with amplitude +1 - 1 = 0? No:
    #   XX |00> = |11>; YY |00> = -|11>; sum = 0
    #   Actually XX |00> = |11> and YY |00> = -|11>, so total = 0 on |00> → |11>?
    #   Wait — this depends on convention. Let's use the standard:
    #   X_i X_{i+1} |ab> = |(1-a)(1-b)>
    #   Y_i Y_{i+1} |ab> = -(sign depends on parities)
    #   
    # Standard XXZ: XX + YY = (1/2)(S⁺_i S⁻_{i+1} + h.c.) * 2 → flip only if bits differ.
    # In Pauli notation, X⊗X + Y⊗Y = 2(S⁺⊗S⁻ + S⁻⊗S⁺).
    # So: X_i X_{i+1} + Y_i Y_{i+1} acts only on |01> ↔ |10> (opposite bits),
    # flipping them with amplitude 2.
    # Equivalently, it's diagonal 0 on |00>, |11>; flips |01> ↔ |10> with amplitude 2.
    #
    # Let me double-check: 
    # X = [[0,1],[1,0]], Y = [[0,-i],[i,0]]
    # X⊗X = [[0,0,0,1],[0,0,1,0],[0,1,0,0],[1,0,0,0]]
    # Y⊗Y = [[0,0,0,-1],[0,0,1,0],[0,1,0,0],[-1,0,0,0]]
    # Sum: [[0,0,0,0],[0,0,2,0],[0,2,0,0],[0,0,0,0]]
    # So: XX+YY acts on |01> ↔ |10> with amplitude 2, and 0 on |00>, |11>.
    # That's 2(S⁺S⁻ + S⁻S⁺) = X⊗X + Y⊗Y. ✓

    # Precompute flip pairs (i, i+1) and the resulting state
    flip_masks = []
    for i in range(N):
        j = (i + 1) % N
        mask_i = 1 << (N - 1 - i)
        mask_j = 1 << (N - 1 - j)
        flip_masks.append((mask_i, mask_j))

    def matvec(v: np.ndarray) -> np.ndarray:
        result = zz_diag * v

        # XY+YX part: flips bits i and i+1 only when they differ
        for mask_i, mask_j in flip_masks:
            # For each state index, check if bits differ
            # If they differ, flipping both bits gives the paired state
            arange = np.arange(dim)
            bit_i = (arange >> (N - 1 - _bit_index(mask_i, N))) & 1
            bit_j = (arange >> (N - 1 - _bit_index(mask_j, N))) & 1
            differ = (bit_i != bit_j)
            flipped = arange ^ (mask_i | mask_j)
            # Add 2 * v[flipped] where differ
            result = result + np.where(differ, 2.0 * v[flipped], 0.0)

        return result

    return matvec


def _bit_index(mask: int, N: int) -> int:
    """Return the site index corresponding to bit position mask."""
    # mask = 1 << (N - 1 - i) → i = N - 1 - log2(mask)
    pos = mask.bit_length() - 1
    return N - 1 - pos
