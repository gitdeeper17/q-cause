"""
Unit tests for run_01_generate_snapshots.py v3 (Lanczos, N ∈ {12, 16}).

Run with:
    python3 -m pytest exp01/tests/test_run_01.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from run_01_generate_snapshots import (  # noqa: E402
    DEFERRED_SIZES,
    SUPPORTED_SIZES,
    SnapshotGenError,
    apply_gauge_tfim,
    apply_gauge_xxz,
    build_tfim_hamiltonian,
    build_xxz_hamiltonian,
    compute_maf2_ref,
    compute_magnetization_z,
    compute_zz_nn_ref,
    derive_seed,
    lanczos_lowest,
    sample_snapshots,
)


# ============================================================================
# Hamiltonian matvec
# ============================================================================

def test_tfim_matvec_returns_correct_dim() -> None:
    N = 4
    matvec, dim = build_tfim_hamiltonian(N, h=1.0)
    assert dim == 16
    v = np.random.randn(dim).astype(np.complex128)
    w = matvec(v)
    assert w.shape == v.shape


def test_xxz_matvec_returns_correct_dim() -> None:
    N = 4
    matvec, dim = build_xxz_hamiltonian(N, delta=1.0)
    assert dim == 16
    v = np.random.randn(dim).astype(np.complex128)
    w = matvec(v)
    assert w.shape == v.shape


def test_tfim_matvec_hermiticity() -> None:
    """<u|H|v> == <Hu|v> (real symmetric)."""
    N = 4
    matvec, _ = build_tfim_hamiltonian(N, h=1.0)
    rng = np.random.default_rng(0)
    u = rng.normal(size=2**N) + 1j * rng.normal(size=2**N)
    v = rng.normal(size=2**N) + 1j * rng.normal(size=2**N)
    lhs = np.vdot(u, matvec(v))
    rhs = np.vdot(matvec(u), v)
    assert abs(lhs - rhs) < 1e-10


# ============================================================================
# Lanczos
# ============================================================================

def test_lanczos_tfim_small_matches_expected() -> None:
    """Lanczos on TFIM N=4, h=1 gives ground state energy in expected range."""
    N = 4
    matvec, dim = build_tfim_hamiltonian(N, h=1.0)
    E0, psi = lanczos_lowest(matvec, dim, n_iter=200, tol=1e-10, seed=0)
    # Should be negative and finite
    assert E0 < 0
    assert np.isfinite(E0)
    # Norm
    assert abs(np.linalg.norm(psi) - 1.0) < 1e-8


def test_lanczos_tfim_h_zero_is_classical() -> None:
    """h=0: ground state energy should match min over basis states."""
    N = 4
    matvec, dim = build_tfim_hamiltonian(N, h=0.0)
    E0, psi = lanczos_lowest(matvec, dim, n_iter=200, tol=1e-10, seed=0)
    # At h=0, H = -Σ Z_i Z_{i+1}. Ground state has all equal bits (all 0 or all 1).
    # Energy = -N = -4 (all aligned gives -1 per bond, N bonds).
    assert abs(E0 - (-N)) < 1e-6


def test_lanczos_xxz_small() -> None:
    N = 4
    matvec, dim = build_xxz_hamiltonian(N, delta=1.0)
    E0, psi = lanczos_lowest(matvec, dim, n_iter=200, tol=1e-10, seed=0)
    assert E0 < 0
    assert np.isfinite(E0)


def test_lanczos_deterministic() -> None:
    """Same seed → same E0."""
    N = 4
    matvec, dim = build_tfim_hamiltonian(N, h=1.0)
    E1, _ = lanczos_lowest(matvec, dim, n_iter=100, tol=1e-8, seed=42)
    E2, _ = lanczos_lowest(matvec, dim, n_iter=100, tol=1e-8, seed=42)
    assert abs(E1 - E2) < 1e-10


# ============================================================================
# Observables
# ============================================================================

def test_maf2_ref_at_least_zero() -> None:
    N = 4
    matvec, dim = build_tfim_hamiltonian(N, h=0.5)
    _, psi = lanczos_lowest(matvec, dim, n_iter=200, tol=1e-10, seed=0)
    maf2 = compute_maf2_ref(psi, N)
    assert maf2 >= -1e-10


def test_maf2_ref_bounded_by_1() -> None:
    N = 4
    matvec, dim = build_tfim_hamiltonian(N, h=0.5)
    _, psi = lanczos_lowest(matvec, dim, n_iter=200, tol=1e-10, seed=0)
    maf2 = compute_maf2_ref(psi, N)
    assert maf2 <= 1.0 + 1e-8


def test_zz_nn_ref_bounded() -> None:
    N = 4
    matvec, dim = build_tfim_hamiltonian(N, h=0.5)
    _, psi = lanczos_lowest(matvec, dim, n_iter=200, tol=1e-10, seed=0)
    zz = compute_zz_nn_ref(psi, N)
    assert -1.0 - 1e-6 <= zz <= 1.0 + 1e-6


def test_magnetization_bounded() -> None:
    N = 4
    matvec, dim = build_tfim_hamiltonian(N, h=0.5)
    _, psi = lanczos_lowest(matvec, dim, n_iter=200, tol=1e-10, seed=0)
    mag = compute_magnetization_z(psi, N)
    assert -1.0 - 1e-6 <= mag <= 1.0 + 1e-6


# ============================================================================
# Sampling
# ============================================================================

def test_sample_snapshots_shape_and_dtype() -> None:
    N = 4
    matvec, dim = build_tfim_hamiltonian(N, h=1.0)
    _, psi = lanczos_lowest(matvec, dim, n_iter=200, tol=1e-10, seed=0)
    shots = sample_snapshots(psi, N, n_shots=50, seed=0)
    assert shots.shape == (50, N)
    assert shots.dtype == np.int8
    assert set(np.unique(shots).tolist()).issubset({-1, 1})


def test_sample_snapshots_deterministic() -> None:
    N = 4
    matvec, dim = build_tfim_hamiltonian(N, h=1.0)
    _, psi = lanczos_lowest(matvec, dim, n_iter=200, tol=1e-10, seed=0)
    shots1 = sample_snapshots(psi, N, n_shots=30, seed=42)
    shots2 = sample_snapshots(psi, N, n_shots=30, seed=42)
    np.testing.assert_array_equal(shots1, shots2)


def test_sample_snapshots_different_seeds_differ() -> None:
    N = 4
    matvec, dim = build_tfim_hamiltonian(N, h=1.0)
    _, psi = lanczos_lowest(matvec, dim, n_iter=200, tol=1e-10, seed=0)
    shots1 = sample_snapshots(psi, N, n_shots=30, seed=42)
    shots2 = sample_snapshots(psi, N, n_shots=30, seed=43)
    assert not np.array_equal(shots1, shots2)


# ============================================================================
# Gauge rules
# ============================================================================

def test_gauge_tfim_flips_negative_sum() -> None:
    shots = np.array([
        [1, 1, 1, 1],
        [-1, -1, -1, -1],
        [1, -1, 1, -1],
        [1, 1, -1, -1],
    ], dtype=np.int8)
    out = apply_gauge_tfim(shots)
    sums = out.sum(axis=1)
    assert sums[0] == 4
    assert sums[1] == 4
    assert sums[2] == 0
    assert sums[3] == 0


def test_gauge_xxz_flips_negative_staggered() -> None:
    shots = np.array([
        [1, -1, 1, -1],
        [-1, 1, -1, 1],
        [1, 1, -1, -1],
    ], dtype=np.int8)
    out = apply_gauge_xxz(shots)
    alt = np.array([1, -1, 1, -1], dtype=np.int8)
    staggered = (out * alt[None, :]).sum(axis=1)
    assert staggered[0] == 4
    assert staggered[1] == 4
    assert staggered[2] == 0


def test_gauge_preserves_shape_dtype() -> None:
    shots = np.array([[1, -1, 1, -1]], dtype=np.int8)
    out = apply_gauge_tfim(shots)
    assert out.shape == shots.shape
    assert out.dtype == np.int8


# ============================================================================
# Seed derivation
# ============================================================================

def test_derive_seed_deterministic() -> None:
    s1 = derive_seed(1001, "tfim", 12, "h=1.0", "train")
    s2 = derive_seed(1001, "tfim", 12, "h=1.0", "train")
    assert s1 == s2


def test_derive_seed_differs_by_context() -> None:
    s1 = derive_seed(1001, "tfim", 12, "h=1.0", "train")
    s2 = derive_seed(1001, "tfim", 12, "h=1.0", "val")
    assert s1 != s2


# ============================================================================
# Supported/deferred sizes
# ============================================================================

def test_supported_sizes_12_16() -> None:
    assert SUPPORTED_SIZES == (12, 16)


def test_deferred_sizes_20() -> None:
    assert DEFERRED_SIZES == (20,)


def test_main_rejects_n20(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("seeds:\n  data_gen: 1001\n", encoding="utf-8")
    rc = __import__(
        "run_01_generate_snapshots"
    ).main(["--config", str(cfg), "--out-dir", str(tmp_path),
            "--sizes", "20"])
    assert rc != 0


def test_main_rejects_n8(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("seeds:\n  data_gen: 1001\n", encoding="utf-8")
    rc = __import__(
        "run_01_generate_snapshots"
    ).main(["--config", str(cfg), "--out-dir", str(tmp_path),
            "--sizes", "8"])
    assert rc != 0
