"""EXP-03 RUN-01: A1 (distribution) + A2 (effective dimension)
+ B1 (distribution across b_te) + B2 (PR across b_te)
+ C1 (PR vs MSE, condition-aware).

Read-only. No artifact modification. No new training.
"""

from __future__ import annotations

import json
import hashlib
import numpy as np
from pathlib import Path

# --- Constants (locked) ---
REPO_ROOT = Path(__file__).resolve().parents[2]
PHI_DIR = REPO_ROOT / "exp02" / "artifacts" / "phi"
MSE_PATH = REPO_ROOT / "exp02" / "artifacts" / "tau" / "mse_grid.json"
LOCKED_YAML = REPO_ROOT / "exp03" / "config" / "exp03_locked.yaml"
LOCKED_SHA256 = "b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159"

BASES = ("Z", "X", "Y", "rot")
LATENT_DIM = 8
N_SNAPSHOTS = 2000

# --- Functions ---

def load_phi(cid: str, b_tr: str, b_te: str) -> np.ndarray:
    """Load φ (2000, 8) for (config, b_tr, b_te)."""
    family = "tfim" if cid.startswith("tfim") else "xxz"
    path = PHI_DIR / b_tr / family / f"{cid}.npz"
    if not path.exists():
        raise FileNotFoundError(f"φ file not found: {path}")
    with np.load(path, allow_pickle=True) as d:
        return d[f"phi_{b_te}"].astype(np.float32)


def distribution(phi: np.ndarray) -> dict:
    """A1: mean (8,) + covariance (8, 8) + n."""
    n = int(phi.shape[0])
    mean = phi.mean(axis=0)
    # np.cov with rowvar=False: columns are variables
    cov = np.cov(phi, rowvar=False)
    return {
        "mean": mean.tolist(),
        "covariance": cov.tolist(),
        "n": n,
    }


def effective_dimension(phi: np.ndarray) -> dict:
    """A2: Participation Ratio of covariance eigenvalues.

    PR = (Σ λ_i)^2 / Σ λ_i^2

    Edge case: if all eigenvalues are zero (zero covariance),
    PR is defined to be 0.0 — not NaN and not Inf.
    """
    cov = np.cov(phi, rowvar=False)
    eigvals = np.linalg.eigvalsh(cov)
    # Numerical stability: clip negative
    eigvals = np.maximum(eigvals, 0.0)
    denom = float((eigvals ** 2).sum())
    if denom == 0.0:
        return {"PR": 0.0, "eigenvalues": eigvals.tolist()}
    pr = float((eigvals.sum() ** 2) / denom)
    return {"PR": pr, "eigenvalues": eigvals.tolist()}


def compare_distributions_across_b_te(cid: str, b_tr: str) -> dict:
    """B1: distribution for each b_te (same encoder, same config)."""
    return {
        b_te: distribution(load_phi(cid, b_tr, b_te))
        for b_te in BASES
    }


def compare_PR_across_b_te(cid: str, b_tr: str) -> dict:
    """B2: PR for each b_te (same encoder, same config)."""
    return {
        b_te: effective_dimension(load_phi(cid, b_tr, b_te))["PR"]
        for b_te in BASES
    }


# --- MSE lookup ---

def _load_mse_grid() -> dict:
    """Load MSE grid (cached read)."""
    if not MSE_PATH.exists():
        return {}
    return json.loads(MSE_PATH.read_text())


def _get_mse(cid: str, b_tr: str, b_te: str, condition: str) -> float | None:
    """Return MSE for (condition, cid, b_tr, b_te) if available, else None.

    MSE grid structure: {condition: {cid: {b_tr: {b_te: value}}}}

    IMPORTANT: condition is required — no cross-condition lookup.
    """
    mse = _load_mse_grid()
    if condition not in mse:
        return None
    configs = mse[condition]
    if cid not in configs:
        return None
    by_b_tr = configs[cid]
    if b_tr not in by_b_tr:
        return None
    by_b_te = by_b_tr[b_tr]
    if b_te not in by_b_te:
        return None
    return float(by_b_te[b_te])


def pair_PR_with_MSE(
    cid: str,
    b_tr: str,
    b_te: str,
    condition: str,
) -> dict | None:
    """C1: pair (PR, MSE) for (condition, config, b_tr, b_te) if MSE available.

    Returns None if MSE is not available for the exact tuple
    (condition, cid, b_tr, b_te). No cross-condition fallback.
    """
    mse = _get_mse(cid, b_tr, b_te, condition)
    if mse is None:
        return None
    pr = effective_dimension(load_phi(cid, b_tr, b_te))["PR"]
    return {
        "condition": condition,
        "config_id": cid,
        "b_tr": b_tr,
        "b_te": b_te,
        "PR": pr,
        "MSE": mse,
    }


# =========================================================================
# RUN-01 execution
# =========================================================================

from datetime import datetime, timezone


def _verify_protocol() -> str:
    """Verify locked protocol SHA-256. Raise on mismatch."""
    actual = hashlib.sha256(LOCKED_YAML.read_bytes()).hexdigest()
    if actual != LOCKED_SHA256:
        raise RuntimeError(
            f"exp03_locked.yaml SHA-256 mismatch\n"
            f"  expected: {LOCKED_SHA256}\n"
            f"  actual:   {actual}"
        )
    return actual


def _verify_coverage() -> list[str]:
    """Verify coverage: 16 configs × 4 b_tr × 4 b_te = 256 matrices.

    Also verifies:
    - each φ matrix shape == (2000, 8)
    - metadata (config_id, b_tr) matches file path
    Returns sorted list of 16 config IDs.
    Raises on any mismatch.
    """
    files = sorted(PHI_DIR.rglob("*.npz"))
    if len(files) != 64:
        raise RuntimeError(f"Expected 64 φ NPZ files, got {len(files)}")

    configs_seen: set[str] = set()
    b_tr_seen: set[str] = set()
    n_matrices = 0

    for f in files:
        # Path structure: .../phi/{b_tr}/{family}/{cid}.npz
        b_tr_from_path = f.parts[-3]
        cid_from_path = f.stem

        with np.load(f, allow_pickle=True) as d:
            cid_meta = str(d["config_id"].item())
            b_tr_meta = str(d["b_tr"].item())

            if cid_meta != cid_from_path:
                raise RuntimeError(
                    f"config_id mismatch in {f.name}: "
                    f"path={cid_from_path} metadata={cid_meta}"
                )
            if b_tr_meta != b_tr_from_path:
                raise RuntimeError(
                    f"b_tr mismatch in {f.name}: "
                    f"path={b_tr_from_path} metadata={b_tr_meta}"
                )

            for b_te in BASES:
                arr = d[f"phi_{b_te}"]
                if arr.shape != (N_SNAPSHOTS, LATENT_DIM):
                    raise RuntimeError(
                        f"{f.name} phi_{b_te}: expected "
                        f"({N_SNAPSHOTS}, {LATENT_DIM}), got {arr.shape}"
                    )
                n_matrices += 1

            configs_seen.add(cid_meta)
            b_tr_seen.add(b_tr_meta)

    if len(configs_seen) != 16:
        raise RuntimeError(f"Expected 16 configs, got {len(configs_seen)}")
    if len(b_tr_seen) != 4:
        raise RuntimeError(f"Expected 4 b_tr, got {len(b_tr_seen)}")
    if n_matrices != 256:
        raise RuntimeError(f"Expected 256 matrices, got {n_matrices}")

    return sorted(configs_seen)


def main() -> int:
    """RUN-01: A1 + A2 across all (config, b_tr, b_te).

    Step 1: Verify protocol SHA-256.
    Step 2: Verify coverage (16 configs × 16 = 256 matrices).
    Step 3: Compute A1 (distribution) + A2 (PR) for 256 matrices.
    Step 4: Save JSONs (distributions.json, effective_dim.json).
    Step 5: Write manifest with SHA-256 + metadata.

    IMPORTANT: No output file is written until steps 1–3 pass.
    """
    print("=" * 70)
    print("RUN-01: Characterize φ (A1 + A2)")
    print("=" * 70)

    # --- Step 1: Verify protocol ---
    protocol_sha = _verify_protocol()
    print(f"✅ Protocol SHA-256 verified: {protocol_sha[:16]}...")

    # --- Step 2: Verify coverage ---
    configs = _verify_coverage()
    print(f"✅ Coverage verified: {len(configs)} configs, 256 matrices")

    # --- Step 3: Compute (in memory — no writes yet) ---
    distributions: dict = {}
    effective_dims: dict = {}

    for cid in configs:
        distributions[cid] = {}
        effective_dims[cid] = {}
        for b_tr in BASES:
            distributions[cid][b_tr] = {}
            effective_dims[cid][b_tr] = {}
            for b_te in BASES:
                phi = load_phi(cid, b_tr, b_te)
                distributions[cid][b_tr][b_te] = distribution(phi)
                effective_dims[cid][b_tr][b_te] = effective_dimension(phi)

    n_dist = sum(
        len(distributions[c][b_tr])
        for c in configs for b_tr in BASES
    )
    n_ed = sum(
        len(effective_dims[c][b_tr])
        for c in configs for b_tr in BASES
    )
    if n_dist != 256 or n_ed != 256:
        raise RuntimeError(
            f"Computation incomplete: distributions={n_dist}, "
            f"effective_dims={n_ed} (expected 256/256)"
        )
    print(f"✅ Computation complete: {n_dist} distributions, {n_ed} PR values")

    # --- Step 4: Save JSONs (after all verification passed) ---
    OUTPUT_DIR = REPO_ROOT / "exp03" / "artifacts"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dist_path = OUTPUT_DIR / "distributions.json"
    ed_path = OUTPUT_DIR / "effective_dim.json"
    manifest_path = OUTPUT_DIR / "run_01_manifest.json"

    dist_path.write_text(json.dumps(distributions, indent=2))
    ed_path.write_text(json.dumps(effective_dims, indent=2))

    # --- Step 5: Manifest ---
    manifest = {
        "run": "RUN-01",
        "experiment": "EXP-03",
        "protocol_version": "1.0",
        "protocol_sha256": protocol_sha,
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "configs": configs,
        "n_configs": len(configs),
        "n_b_tr": 4,
        "n_b_te": 4,
        "n_matrices": 256,
        "n_distributions": n_dist,
        "n_effective_dims": n_ed,
        "n_snapshots_per_matrix": N_SNAPSHOTS,
        "latent_dim": LATENT_DIM,
        "analyses": {
            "A1": "distribution (mean + covariance + n)",
            "A2": "effective dimension (PR + eigenvalues)",
        },
        "not_included": {
            "C1": "PR vs MSE (deferred — dedicated RUN)",
        },
        "files": {
            "distributions.json": hashlib.sha256(
                dist_path.read_bytes()
            ).hexdigest(),
            "effective_dim.json": hashlib.sha256(
                ed_path.read_bytes()
            ).hexdigest(),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"✅ distributions.json: {dist_path}")
    print(f"✅ effective_dim.json: {ed_path}")
    print(f"✅ run_01_manifest.json: {manifest_path}")
    print(f"\n✅ RUN-01 complete: {len(configs)} configs, 256 matrices")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
