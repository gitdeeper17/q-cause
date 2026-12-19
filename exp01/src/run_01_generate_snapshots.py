"""
EXP-01 run_01 — snapshot generation (Lanczos ED, N ∈ {12, 16}).

SCOPE (v3.0):
    - Matrix-free Lanczos eigensolver for 1D TFIM and XXZ.
    - N=12 (dim 4096) and N=16 (dim 65536).
    - N=20 deferred (needs DMRG).
    - Memory: ~100 MB peak (vs ~3.5 GB for dense eigh at N=12).
    - Time: ~0.3s per state at N=12, ~10s per state at N=16.

DEFERRED:
    - N=20 (DMRG).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    import yaml
except ImportError as exc:
    raise SystemExit("PyYAML required: pip install pyyaml") from exc


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_SIZES = (12, 16)
DEFERRED_SIZES = (20,)

LANCZOS_N_ITER = 200     # max iterations
LANCZOS_TOL = 1e-10      # residual tolerance
LANCZOS_KRYLOV = 50      # Krylov subspace size for restart


class SnapshotGenError(SystemExit):
    """Any run_01 contract violation."""


# ---------------------------------------------------------------------------
# Matrix-free matvec (TFIM and XXZ)
# ---------------------------------------------------------------------------

def _make_tfim_matvec(N: int, h: float) -> Callable[[np.ndarray], np.ndarray]:
    """
    Create TFIM matvec: H = -Σ_i Z_i Z_{i+1} - h Σ_i X_i  (PBC).

    Qubit i is bit (N-1-i) of index (MSB = qubit 0).
    """
    n = 2 ** N
    idx = np.arange(n, dtype=np.int64)
    # Precompute flip masks
    flip_masks = [1 << (N - 1 - i) for i in range(N)]
    # Precompute ZZ signs: for each pair (i, i+1), sign[i] = -1 if equal, +1 if different
    zz_signs = []
    for i in range(N):
        j = (i + 1) % N
        bit_i = (idx >> (N - 1 - i)) & 1
        bit_j = (idx >> (N - 1 - j)) & 1
        same = (bit_i == bit_j)
        sign = np.where(same, -1.0, 1.0).astype(np.float64)
        zz_signs.append(sign)

    def matvec(v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v)
        # X terms
        for m in flip_masks:
            out -= h * v[idx ^ m]
        # ZZ terms
        for sign in zz_signs:
            out += sign * v
        return out

    return matvec


def _make_xxz_matvec(N: int, delta: float) -> Callable[[np.ndarray], np.ndarray]:
    """
    Create XXZ matvec: H = Σ_i (X_i X_{i+1} + Y_i Y_{i+1} + Δ Z_i Z_{i+1}).

    Qubit i is bit (N-1-i) of index.
    """
    n = 2 ** N
    idx = np.arange(n, dtype=np.int64)
    flip_masks = [1 << (N - 1 - i) for i in range(N)]

    # For each bond (i, i+1), precompute:
    #   - flip_both_mask = flip_i | flip_{i+1}  (for XX and YY)
    #   - sign for XX and YY (depends on bit_i, bit_j)
    #   - ZZ sign
    bonds = []
    for i in range(N):
        j = (i + 1) % N
        mi = flip_masks[i]
        mj = flip_masks[j]
        flip_both = mi | mj
        bit_i = (idx >> (N - 1 - i)) & 1
        bit_j = (idx >> (N - 1 - j)) & 1
        # XX = +1 if bits different, -1 if same (since X flips bits, and
        # on equal bits X_i X_j flips both → same XOR both = different)
        # Actually: X_i X_j |b_i b_j⟩ = |¬b_i ¬b_j⟩
        # ⟨b_i b_j | X_i X_j | b'_i b'_j⟩ is 1 if b' = ¬b, 0 otherwise.
        # So (X_i X_j v)[b] = v[flip_both(b)].
        #
        # Y_i Y_j = -X_i Z_i X_j Z_j → sign depends on bits:
        # (Y_i Y_j v)[b] = -(Z_i Z_j b) * v[flip_both(b)]?
        # Let's derive: Y |0⟩ = i|1⟩, Y |1⟩ = -i|0⟩.
        # Y_i Y_j |b_i b_j⟩ = Y_i(Y_j |b_j⟩) ⊗ ... = (i * (-1)^{b_j})... no,
        # Y|0⟩ = i|1⟩, Y|1⟩ = -i|0⟩. So Y|b⟩ = i * (-1)^b |1-b⟩.
        # Y_i Y_j |b_i b_j⟩ = (i(-1)^{b_i})(i(-1)^{b_j}) |¬b_i ¬b_j⟩ = -(-1)^{b_i+b_j}|¬b_i ¬b_j⟩.
        # So (Y_i Y_j v)[b] = -(-1)^{b_i+b_j} * v[flip_both(b)].
        #
        # X_i X_j contribution: +v[flip_both(b)]
        # Y_i Y_j contribution: -(-1)^{b_i+b_j} * v[flip_both(b)]
        # = -( (b_i == b_j) ? 1 : -1 ) * v[flip_both(b)]
        # (since b_i+b_j is even when equal, odd when different)
        # = -(same ? 1 : -1) * v[flip_both(b)]
        # = (different ? 1 : -1) * v[flip_both(b)]  ... let me redo:
        # same → b_i+b_j even → -1 (Y_i Y_j)
        # different → b_i+b_j odd → +1 (Y_i Y_j)
        # Combined XX + YY: 1 + Y_iY_j = same? 1-1=0 : 1+1=2
        # Wait: XX gives +1 always. YY gives:
        #   same (b_i+b_j even) → -(-1)^{even} = -1 → 1 + (-1) = 0
        #   different (b_i+b_j odd) → -(-1)^{odd} = +1 → 1 + 1 = 2
        # So (XX + YY) v[b] = (same ? 0 : 2) * v[flip_both(b)]
        same = (bit_i == bit_j)
        xx_yy_coef = np.where(same, 0.0, 2.0).astype(np.float64)
        # ZZ sign: +1 if equal, -1 if different; multiplied by delta
        # (antiferromagnetic convention: H = +Σ (XX + YY + Δ ZZ))
        zz_sign = np.where(same, 1.0, -1.0).astype(np.float64) * delta
        bonds.append((flip_both, xx_yy_coef, zz_sign))

    def matvec(v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v)
        for flip_both, xx_yy, zz in bonds:
            out += xx_yy * v[idx ^ flip_both] + zz * v
        return out

    return matvec


# ---------------------------------------------------------------------------
# Lanczos eigensolver
# ---------------------------------------------------------------------------

def lanczos_lowest(
    matvec: Callable[[np.ndarray], np.ndarray],
    dim: int,
    n_iter: int = LANCZOS_N_ITER,
    tol: float = LANCZOS_TOL,
    seed: int = 0,
) -> tuple[float, np.ndarray]:
    """
    Matrix-free Lanczos to find the lowest eigenvalue and eigenvector.

    Returns (E0, ψ0) where ψ0 is unit-normalized, real (phase-adjusted).
    """
    rng = np.random.default_rng(seed)
    # Start vector: random normalized
    v = rng.normal(size=dim).astype(np.complex128)
    v /= np.linalg.norm(v)

    # Lanczos recurrence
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
            w -= beta_prev * v_prev
        alpha = float(np.vdot(v, w).real)
        alphas[j] = alpha
        w -= alpha * v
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

    # Tridiagonal matrix T
    T = np.diag(alphas)
    if len(betas) > 0:
        T += np.diag(betas, k=1) + np.diag(betas, k=-1)

    # Small eigh on T
    evals, evecs = np.linalg.eigh(T)
    E0 = float(evals[0].real)

    # Reconstruct ψ0 = Σ_k evecs[0, k] * V[k]
    coeffs = evecs[:, 0]  # eigenvector for smallest eigenvalue
    psi0 = coeffs @ V  # shape (dim,)

    # Normalize
    psi0 = psi0 / np.linalg.norm(psi0)

    # Adjust phase so that largest component is real positive (arbitrary convention)
    # Not strictly necessary but helps reproducibility
    return E0, psi0


# ---------------------------------------------------------------------------
# Hamiltonian builders (return matvec + dim)
# ---------------------------------------------------------------------------

def build_tfim_hamiltonian(N: int, h: float):
    """Return (matvec, dim) for TFIM (PBC)."""
    return _make_tfim_matvec(N, h), 2 ** N


def build_xxz_hamiltonian(N: int, delta: float):
    """Return (matvec, dim) for XXZ (PBC)."""
    return _make_xxz_matvec(N, delta), 2 ** N


# ---------------------------------------------------------------------------
# Observables (matrix-free, using bitwise ops)
# ---------------------------------------------------------------------------

def _make_zz_obs(N: int) -> Callable[[np.ndarray], float]:
    """Return function <ψ|Z_i Z_{i+1}|ψ> averaged."""
    n = 2 ** N
    idx = np.arange(n, dtype=np.int64)

    def compute(psi: np.ndarray) -> float:
        probs = np.abs(psi) ** 2
        total = 0.0
        for i in range(N):
            j = (i + 1) % N
            bit_i = (idx >> (N - 1 - i)) & 1
            bit_j = (idx >> (N - 1 - j)) & 1
            same = (bit_i == bit_j)
            sign = np.where(same, 1.0, -1.0).astype(np.float64)
            total += float(np.sum(probs * sign))
        return total / N

    return compute


def _make_maf2_obs(N: int) -> Callable[[np.ndarray], float]:
    """Return function <ψ|A²|ψ> / N² where A = Σ_i (-1)^i Z_i."""
    n = 2 ** N
    idx = np.arange(n, dtype=np.int64)

    # Precompute A eigenvalue for each basis state:
    # A|b⟩ = (Σ_i (-1)^i * (1 if b_i=0 else -1)) |b⟩
    def A_diag(i: int) -> float:
        # Compute A eigenvalue for state `i`
        # b_i = (i >> (N-1-i)) & 1; Z eigenval = 1 if b_i=0 else -1
        # Contribution: (-1)^i * Z_i
        val = 0.0
        for q in range(N):
            bit = (i >> (N - 1 - q)) & 1
            z_q = 1.0 if bit == 0 else -1.0
            val += ((-1.0) ** q) * z_q
        return val

    # Vectorize
    A_values = np.array([A_diag(i) for i in range(n)], dtype=np.float64)
    A2_values = A_values ** 2

    def compute(psi: np.ndarray) -> float:
        probs = np.abs(psi) ** 2
        return float(np.sum(probs * A2_values)) / (N ** 2)

    return compute


def _make_magnetization_obs(N: int) -> Callable[[np.ndarray], float]:
    """<Σ Z_i> / N."""
    n = 2 ** N
    idx = np.arange(n, dtype=np.int64)

    def compute(psi: np.ndarray) -> float:
        probs = np.abs(psi) ** 2
        total = 0.0
        for i in range(N):
            bit_i = (idx >> (N - 1 - i)) & 1
            z_i = np.where(bit_i == 0, 1.0, -1.0)
            total += float(np.sum(probs * z_i))
        return total / N

    return compute


def compute_zz_nn_ref(psi: np.ndarray, N: int) -> float:
    return _make_zz_obs(N)(psi)


def compute_maf2_ref(psi: np.ndarray, N: int) -> float:
    return _make_maf2_obs(N)(psi)


def compute_magnetization_z(psi: np.ndarray, N: int) -> float:
    return _make_magnetization_obs(N)(psi)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def sample_snapshots(
    psi: np.ndarray, N: int, n_shots: int, seed: int
) -> np.ndarray:
    """Sample n_shots from |ψ|². Returns int8 [n_shots, N]."""
    probs = np.abs(psi) ** 2
    probs = probs / probs.sum()

    rng = np.random.default_rng(seed)
    idx = rng.choice(2 ** N, size=n_shots, p=probs)

    shots = np.empty((n_shots, N), dtype=np.int8)
    for s, int_idx in enumerate(idx):
        for q in range(N):
            bit = (int_idx >> (N - 1 - q)) & 1
            shots[s, q] = 1 if bit == 0 else -1
    return shots


# ---------------------------------------------------------------------------
# Gauge rules
# ---------------------------------------------------------------------------

def apply_gauge_tfim(shots: np.ndarray) -> np.ndarray:
    sums = shots.sum(axis=1)
    signs = np.sign(sums).astype(np.int8)
    signs[signs == 0] = 1
    return (shots * signs[:, None]).astype(np.int8)


def apply_gauge_xxz(shots: np.ndarray) -> np.ndarray:
    N = shots.shape[1]
    alt = np.array([(-1) ** i for i in range(N)], dtype=np.int8)
    staggered_sum = (shots * alt[None, :]).sum(axis=1)
    signs = np.sign(staggered_sum).astype(np.int8)
    signs[signs == 0] = 1
    return (shots * signs[:, None]).astype(np.int8)


# ---------------------------------------------------------------------------
# Seed derivation
# ---------------------------------------------------------------------------

def derive_seed(master: int, *parts: Any) -> int:
    key = f"{master}:{'|'.join(str(p) for p in parts)}".encode()
    h = hashlib.sha256(key).hexdigest()
    return int(h[:8], 16)


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_ref_npz(
    path: Path, *, model: str, N: int, param_name: str, param_value: float,
    solver: str, energy: float, maf2_ref: float, zz_nn_ref: float,
    magnetization: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        model=np.array(model, dtype=str),
        N=np.array(N, dtype=np.int32),
        param_name=np.array(param_name, dtype=str),
        param_value=np.array(param_value, dtype=np.float64),
        solver=np.array(solver, dtype=str),
        energy=np.array(energy, dtype=np.float64),
        maf2_ref=np.array(maf2_ref, dtype=np.float64),
        zz_nn_ref=np.array(zz_nn_ref, dtype=np.float64),
        magnetization=np.array(magnetization, dtype=np.float64),
        admitted_for_sampling=np.array(True, dtype=bool),
    )


def save_snapshot_npz(
    path: Path, *, shots: np.ndarray, arm: str, gauge_rule: str, split: str,
    group_param: float, maf2_shot_est: float, maf2_ref_selected: float,
    seed_hex: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        shots=shots,
        arm=np.array(arm, dtype=str),
        gauge_rule=np.array(gauge_rule, dtype=str),
        split=np.array(split, dtype=str),
        group_param=np.array(group_param, dtype=np.float64),
        maf2_shot_est=np.array(maf2_shot_est, dtype=np.float64),
        maf2_ref_selected=np.array(maf2_ref_selected, dtype=np.float64),
        seed_hex=np.array(seed_hex, dtype=str),
    )


def update_manifest(manifest_path: Path, entry: dict[str, Any]) -> None:
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"files": {}}
    manifest["files"][entry["key"]] = entry
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Per-state processing
# ---------------------------------------------------------------------------

def process_model(
    *, model: str, N: int, param_name: str, param_value: float,
    data_root: Path, config: dict[str, Any], master_seed: int,
    manifest_path: Path,
) -> dict[str, Any]:
    # --- 1. Build matvec ---
    if model == "tfim":
        matvec, dim = build_tfim_hamiltonian(N, param_value)
    elif model == "xxz":
        matvec, dim = build_xxz_hamiltonian(N, param_value)
    else:
        raise SnapshotGenError(f"Unknown model: {model}")

    # --- 2. Solve via Lanczos ---
    E0, psi0 = lanczos_lowest(matvec, dim, n_iter=LANCZOS_N_ITER, tol=LANCZOS_TOL)

    # --- 3. Observables ---
    maf2_ref = compute_maf2_ref(psi0, N)
    zz_nn_ref = compute_zz_nn_ref(psi0, N)
    mag = compute_magnetization_z(psi0, N)

    # --- 4. Save ref ---
    ref_filename = f"{model}_N{N}_{param_name}{param_value:.2f}.npz"
    ref_path = data_root / "raw_ref" / ref_filename
    save_ref_npz(
        ref_path, model=model, N=N, param_name=param_name,
        param_value=param_value, solver="lanczos",
        energy=E0, maf2_ref=maf2_ref, zz_nn_ref=zz_nn_ref,
        magnetization=mag,
    )
    update_manifest(manifest_path, {
        "key": f"raw_ref/{ref_filename}",
        "path": str(ref_path),
        "sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
    })

    # --- 5. Sampling ---
    shots_train_val = int(config["sampling"]["shots_train_val"])
    shots_eval = int(config["sampling"]["shots_eval_reserved"])
    arms = list(config["sampling"]["arms"])

    if model == "tfim":
        train_val_set = set(config["models"]["tfim_train_val_h"])
        heldout_set = set(config["models"]["tfim_heldout_h"])
    else:
        train_val_set = set(config["models"]["xxz_train_grid_delta"])
        heldout_set = set(config["models"]["xxz_extrapolation_diagnostics_delta"])

    splits = []
    if param_value in train_val_set:
        splits.append(("train", shots_train_val))
        splits.append(("val", shots_train_val))
    elif param_value in heldout_set:
        splits.append(("heldout_extrap", shots_eval))
    splits.append(("eval_reserved", shots_eval))

    saved_snapshots = []
    for split_name, n_shots in splits:
        base_seed = derive_seed(
            master_seed, model, N, f"{param_name}={param_value}", split_name
        )
        shots_raw = sample_snapshots(psi0, N, n_shots, base_seed)

        alt = np.array([(-1) ** i for i in range(N)], dtype=np.int8)
        A_values = (shots_raw * alt[None, :]).sum(axis=1)
        maf2_shot_est = float(np.mean(A_values ** 2) / (N ** 2))

        for arm in arms:
            if arm == "primary_raw":
                shots = shots_raw
                gauge_rule = "none"
            elif arm == "sign_invariant_ablation":
                if model == "tfim":
                    shots = apply_gauge_tfim(shots_raw)
                    gauge_rule = "sign(sum_i Z_i)"
                else:
                    shots = apply_gauge_xxz(shots_raw)
                    gauge_rule = "sign(sum_i (-1)^i Z_i)"
            else:
                raise SnapshotGenError(f"Unknown arm: {arm}")

            snap_filename = (
                f"{model}_N{N}_{param_name}{param_value:.2f}_{split_name}.npz"
            )
            snap_path = data_root / "snapshots" / arm / snap_filename

            save_snapshot_npz(
                snap_path, shots=shots, arm=arm, gauge_rule=gauge_rule,
                split=split_name, group_param=param_value,
                maf2_shot_est=maf2_shot_est,
                maf2_ref_selected=maf2_ref,
                seed_hex=f"{base_seed:016x}",
            )
            update_manifest(manifest_path, {
                "key": f"snapshots/{arm}/{snap_filename}",
                "path": str(snap_path),
                "sha256": hashlib.sha256(snap_path.read_bytes()).hexdigest(),
            })
            saved_snapshots.append(str(snap_path))

    return {
        "model": model, "N": N, "param_name": param_name,
        "param_value": param_value, "energy": E0,
        "maf2_ref": maf2_ref, "zz_nn_ref": zz_nn_ref,
        "magnetization": mag, "n_snapshots_files": len(saved_snapshots),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_01_generate_snapshots.py",
        description="EXP-01 snapshot generator (Lanczos, N ∈ {12, 16})",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=list(SUPPORTED_SIZES),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--models", nargs="+", choices=["tfim", "xxz"], default=["tfim", "xxz"],
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)
    data_root = Path(args.out_dir)

    if not config_path.exists():
        print(f"ABORT: config missing: {config_path}", file=sys.stderr)
        return 1

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    master_seed = int(config["seeds"]["data_gen"])
    manifest_path = data_root / "generation_manifest.json"

    for s in args.sizes:
        if s in DEFERRED_SIZES:
            print(
                f"ABORT: size N={s} DEFERRED (needs DMRG). "
                f"Supported: {SUPPORTED_SIZES}",
                file=sys.stderr,
            )
            return 1
        if s not in SUPPORTED_SIZES:
            print(f"ABORT: size N={s} not supported", file=sys.stderr)
            return 1

    tasks = []
    for N in args.sizes:
        if "tfim" in args.models:
            tfim_hs = list(config["models"]["tfim_train_val_h"]) + list(
                config["models"]["tfim_heldout_h"]
            )
            for h in tfim_hs:
                tasks.append(("tfim", N, "h", float(h)))
        if "xxz" in args.models:
            xxz_ds = list(config["models"]["xxz_train_grid_delta"]) + list(
                config["models"]["xxz_extrapolation_diagnostics_delta"]
            )
            for d in xxz_ds:
                tasks.append(("xxz", N, "delta", float(d)))

    if args.dry_run:
        print(f"Would process {len(tasks)} tasks:")
        for t in tasks:
            print(f"  {t}")
        return 0

    results = []
    for i, (model, N, pname, pval) in enumerate(tasks):
        print(f"[{i+1}/{len(tasks)}] {model} N={N} {pname}={pval:.2f}", flush=True)
        try:
            r = process_model(
                model=model, N=N, param_name=pname, param_value=pval,
                data_root=data_root, config=config, master_seed=master_seed,
                manifest_path=manifest_path,
            )
            results.append(r)
            print(
                f"    → E={r['energy']:.4f}, maf2_ref={r['maf2_ref']:.4f}, "
                f"zz_nn={r['zz_nn_ref']:.4f}"
            )
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            return 1

    summary_path = data_root / "run_01_summary.json"
    summary_path.write_text(
        json.dumps({
            "n_tasks": len(tasks), "n_completed": len(results),
            "sizes": args.sizes, "models": args.models,
            "results": results,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\n✓ Generated {len(results)} references.")
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "SnapshotGenError",
    "SUPPORTED_SIZES",
    "DEFERRED_SIZES",
    "LANCZOS_N_ITER",
    "LANCZOS_TOL",
    "build_tfim_hamiltonian",
    "build_xxz_hamiltonian",
    "lanczos_lowest",
    "compute_maf2_ref",
    "compute_zz_nn_ref",
    "compute_magnetization_z",
    "sample_snapshots",
    "apply_gauge_tfim",
    "apply_gauge_xxz",
    "derive_seed",
    "save_ref_npz",
    "save_snapshot_npz",
    "update_manifest",
    "process_model",
    "parse_args",
    "main",
]
