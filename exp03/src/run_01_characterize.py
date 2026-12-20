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
