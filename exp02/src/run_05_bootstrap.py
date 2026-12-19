"""RUN-05 — Bootstrap CIs + Bonferroni for τ (conditional measurement-sampling).

Frozen decisions:
- Resampling unit: (config, test_basis) — snapshots within each.
- Bootstrap on STORED φ (identity extract_phi) — no VAE forward.
- Ridge probes: retrained from RUN-04 α, then frozen.
- Shared indices: idx_ZZ for ZZ & bZ; idx_Zb for Zb & bb (per config).
- B = 5000.
- CI: percentile (alpha=0.05) + Bonferroni (alpha=0.05/3).
- Classification: classify_tau(ci) and classify_tau(ci_bonf).
- 60 distributions total: 5 heldout × 3 intervention bases × 4 estimands.
- No held-out in probe training (pools from RUN-04).
- No VAE retraining.

Artifacts:
- exp02/artifacts/tau/bootstrap/summary.json
- exp02/artifacts/tau/bootstrap/distributions/{cond}_{cid}_{est}_{b}.npy
- exp02/artifacts/tau/bootstrap/probes/{cond}_{b_tr}.npz
- exp02/artifacts/tau/bootstrap/run_05_manifest.json
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from exp02.src.bootstrap import (
    ALPHA_DEFAULT,
    B_DEFAULT,
    BASIS_SEED_OFFSET,
    bootstrap_indices,
    percentile_ci,
)
from exp02.src.analysis_helpers import (
    BONFERRONI_FAMILY_SIZE,
    apply_bonferroni_ci,
    classify_tau,
)
from exp02.src.mse_probe import RidgeMSEProbe, compute_mse
from exp02.src.tau_estimator import tau_test, tau_train, tau_aligned, tau_interaction
from exp02.src.run_04_ridge_mse import (
    CONDITIONS,
    BASES,
    load_phi_all,
    load_y_all,
    load_locked,
    get_condition_splits,
    select_alpha_for_cell,
    train_probe_for_cell,
    sha256_file,
)

__all__ = [
    "B",
    "SEED_MASTER",
    "derive_bootstrap_seed",
    "bootstrap_tau_pair",
    "retrain_all_probes",
    "compute_all_distributions",
    "main",
]

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

B = B_DEFAULT                                    # 5000
ALPHA = ALPHA_DEFAULT                            # 0.05
SEED_MASTER = 4005                               # from exp02_locked.yaml
ESTIMANDS = ("tau_test", "tau_train", "tau_aligned", "tau_interaction")


# -----------------------------------------------------------------------------
# Seed derivation
# -----------------------------------------------------------------------------

def derive_bootstrap_seed(config_id: str, test_basis: str) -> int:
    """Deterministic seed per (config_id, test_basis).

    Uses SHA-256 (stable across sessions, unlike Python hash()).
    Combines with BASIS_SEED_OFFSET for basis-level independence.
    """
    payload = f"{SEED_MASTER}:{config_id}:{test_basis}".encode()
    digest = hashlib.sha256(payload).digest()
    base = int.from_bytes(digest[:8], "big")
    offset = BASIS_SEED_OFFSET.get(test_basis, 0)
    return (base + offset) % (2**63)


# -----------------------------------------------------------------------------
# Bootstrap τ pair (independent resamples)
# -----------------------------------------------------------------------------

def bootstrap_tau_pair(
    phi_ref: np.ndarray,
    phi_int: np.ndarray,
    probe_ref: RidgeMSEProbe,
    probe_int: RidgeMSEProbe,
    y_ref: float,
    y_int: float,
    idx_ref: np.ndarray,
    idx_int: np.ndarray,
) -> np.ndarray:
    """Bootstrap τ = MSE_ref(idx_ref) − MSE_int(idx_int).

    Independent resamples: idx_ref and idx_int are separate (B, S) arrays.
    For paired resampling (same dataset), pass the same indices for both.

    Vectorized: inline predict + inline MSE (same formula as compute_mse).
    """
    if idx_ref.shape != idx_int.shape:
        raise ValueError(
            f"idx shape mismatch: {idx_ref.shape} vs {idx_int.shape}"
        )
    B_, S_ = idx_ref.shape
    if phi_ref.shape[0] != S_ or phi_int.shape[0] != S_:
        raise ValueError(
            f"phi shape mismatch: ref={phi_ref.shape}, int={phi_int.shape}, "
            f"indices expect {S_}"
        )
    coef_r, int_r = probe_ref.coef_, probe_ref.intercept_
    coef_i, int_i = probe_int.coef_, probe_int.intercept_
    dist = np.empty(B_, dtype=np.float64)
    for b in range(B_):
        pred_ref = phi_ref[idx_ref[b]] @ coef_r + int_r
        pred_int = phi_int[idx_int[b]] @ coef_i + int_i
        dist[b] = np.mean((y_ref - pred_ref) ** 2) - np.mean((y_int - pred_int) ** 2)
    return dist


# -----------------------------------------------------------------------------
# Probe retraining
# -----------------------------------------------------------------------------

def retrain_all_probes(
    phi_all: dict,
    y_all: dict,
    locked: dict,
    alpha_selection: dict,
    out_dir: Path,
) -> dict[tuple[str, str], RidgeMSEProbe]:
    """Retrain 12 probes using RUN-04 α. Save each to {out_dir}/{cond}_{b_tr}.npz."""
    out_dir.mkdir(parents=True, exist_ok=True)
    probes: dict[tuple[str, str], RidgeMSEProbe] = {}
    for cond in CONDITIONS:
        pool_cids, _ = get_condition_splits(locked, cond)
        for b_tr in BASES:
            alpha = alpha_selection[cond][b_tr]["alpha_best"]
            probe = train_probe_for_cell(phi_all, y_all, pool_cids, b_tr, alpha)
            probes[(cond, b_tr)] = probe
            # Save
            np.savez(
                out_dir / f"{cond}_{b_tr}.npz",
                alpha=np.array(alpha, dtype=np.float64),
                coef_=probe.coef_.astype(np.float64),
                intercept_=np.array(probe.intercept_, dtype=np.float64),
                condition=np.array(cond),
                b_tr=np.array(b_tr),
            )
    return probes


# -----------------------------------------------------------------------------
# Distributions
# -----------------------------------------------------------------------------

def compute_all_distributions(
    phi_all: dict,
    y_all: dict,
    locked: dict,
    probes: dict,
    dist_dir: Path,
    B: int = B,
) -> dict[str, dict[str, dict[str, dict[str, np.ndarray]]]]:
    """Compute all 60 bootstrap distributions.

    Returns: dists[cond][cid][estimand][b] = np.ndarray (B,)
    Also saves each to dist_dir/{cond}_{cid}_{est}_{b}.npy.
    """
    dist_dir.mkdir(parents=True, exist_ok=True)
    dists: dict = {}

    for cond in CONDITIONS:
        _, heldout_cids = get_condition_splits(locked, cond)
        dists[cond] = {}
        for cid in heldout_cids:
            dists[cond][cid] = {est: {} for est in ESTIMANDS}
            y_cid = y_all[cid]

            # ---- Build indices ONCE per config ----
            idx_ZZ = bootstrap_indices(
                2000, B=B, seed=derive_bootstrap_seed(cid, "Z")
            )

            # ---- Reference: φ(Z, cid, Z) with probe(Z) ----
            phi_ZZ = phi_all[cid]["Z"]["Z"]
            probe_Z = probes[(cond, "Z")]

            for b in ("X", "Y", "rot"):
                idx_Zb = bootstrap_indices(
                    2000, B=B, seed=derive_bootstrap_seed(cid, b)
                )
                probe_b = probes[(cond, b)]

                # ---- τ_test = MSE(Z,Z) − MSE(Z,b) ----
                phi_Zb = phi_all[cid]["Z"][b]
                dist_test = bootstrap_tau_pair(
                    phi_ref=phi_ZZ, phi_int=phi_Zb,
                    probe_ref=probe_Z, probe_int=probe_Z,
                    y_ref=y_cid, y_int=y_cid,
                    idx_ref=idx_ZZ, idx_int=idx_Zb,
                )
                dists[cond][cid]["tau_test"][b] = dist_test
                np.save(dist_dir / f"{cond}_{cid}_tau_test_{b}.npy", dist_test)

                # ---- τ_train = MSE(Z,Z) − MSE(b,Z) ----
                # SAME snapshots (Z,Z), DIFFERENT probes (Z vs b)
                # Same idx_ZZ (paired resampling — correct)
                dist_train = bootstrap_tau_pair(
                    phi_ref=phi_ZZ, phi_int=phi_ZZ,
                    probe_ref=probe_Z, probe_int=probe_b,
                    y_ref=y_cid, y_int=y_cid,
                    idx_ref=idx_ZZ, idx_int=idx_ZZ,
                )
                dists[cond][cid]["tau_train"][b] = dist_train
                np.save(dist_dir / f"{cond}_{cid}_tau_train_{b}.npy", dist_train)

                # ---- τ_aligned = MSE(Z,Z) − MSE(b,b) ----
                phi_bb = phi_all[cid][b][b]
                dist_aligned = bootstrap_tau_pair(
                    phi_ref=phi_ZZ, phi_int=phi_bb,
                    probe_ref=probe_Z, probe_int=probe_b,
                    y_ref=y_cid, y_int=y_cid,
                    idx_ref=idx_ZZ, idx_int=idx_Zb,
                )
                dists[cond][cid]["tau_aligned"][b] = dist_aligned
                np.save(dist_dir / f"{cond}_{cid}_tau_aligned_{b}.npy", dist_aligned)

                # ---- τ_interaction = MSE(Z,Z) − MSE(b,Z) − MSE(Z,b) + MSE(b,b) ----
                # Combinatorially: dist_bZ + dist_Zb − dist_ZZ − dist_bb
                # We have dist_train = MSE(Z,Z)_idx_ZZ − MSE(b,Z)_idx_ZZ
                #       dist_test  = MSE(Z,Z)_idx_ZZ − MSE(Z,b)_idx_Zb
                #       dist_aligned = MSE(Z,Z)_idx_ZZ − MSE(b,b)_idx_Zb
                # We need: MSE(b,Z)_idx_ZZ (from dist_train),
                #          MSE(Z,b)_idx_Zb (from dist_test),
                #          MSE(Z,Z)_idx_ZZ (in all),
                #          MSE(b,b)_idx_Zb (from dist_aligned)
                # Direct combination:
                #   tau_int = MSE(b,Z) + MSE(Z,b) − MSE(Z,Z) − MSE(b,b)
                #           = (MSE(b,Z) − MSE(Z,Z)) + (MSE(Z,b) − MSE(b,b))
                #           = −dist_train + (MSE(Z,b) − MSE(b,b))
                # We need MSE(Z,b) and MSE(b,b) separately.
                # Recompute directly (cheap) using the same idx arrays:
                mse_Zb = _bootstrap_mse_single(
                    phi_Zb, probe_Z, y_cid, idx_Zb
                )
                mse_bb = _bootstrap_mse_single(
                    phi_bb, probe_b, y_cid, idx_Zb
                )
                # MSE(b,Z) from dist_train + MSE(Z,Z):
                # dist_train = mse_ZZ_ZZ - mse_bZ_ZZ  →  mse_bZ_ZZ = mse_ZZ_ZZ - dist_train
                # We need mse_ZZ_ZZ:
                mse_ZZ_ZZ = _bootstrap_mse_single(phi_ZZ, probe_Z, y_cid, idx_ZZ)
                mse_bZ_ZZ = mse_ZZ_ZZ - dist_train  # exact by construction

                dist_int = mse_bZ_ZZ + mse_Zb - mse_ZZ_ZZ - mse_bb
                dists[cond][cid]["tau_interaction"][b] = dist_int
                np.save(dist_dir / f"{cond}_{cid}_tau_interaction_{b}.npy", dist_int)

    return dists


def _bootstrap_mse_single(
    phi: np.ndarray,
    probe: RidgeMSEProbe,
    y: float,
    idx: np.ndarray,
) -> np.ndarray:
    """Bootstrap MSE distribution for a single cell (vectorized)."""
    B_ = idx.shape[0]
    coef, intercept = probe.coef_, probe.intercept_
    dist = np.empty(B_, dtype=np.float64)
    for b in range(B_):
        pred = phi[idx[b]] @ coef + intercept
        dist[b] = np.mean((y - pred) ** 2)
    return dist


# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------

def build_summary(
    dists: dict,
    y_all: dict,
) -> dict:
    """Build summary.json: tau, ci, ci_bonf, classification × 2."""
    summary: dict = {}
    for cond, by_cid in dists.items():
        summary[cond] = {}
        for cid, by_est in by_cid.items():
            summary[cond][cid] = {}
            for est, by_b in by_est.items():
                summary[cond][cid][est] = {}
                for b, dist in by_b.items():
                    point = float(np.mean(dist))
                    ci = percentile_ci(dist, alpha=ALPHA)
                    ci_bonf = apply_bonferroni_ci(
                        dist, alpha=ALPHA, family_size=BONFERRONI_FAMILY_SIZE
                    )
                    summary[cond][cid][est][b] = {
                        "point": point,
                        "ci_low": float(ci[0]),
                        "ci_high": float(ci[1]),
                        "ci_low_bonf": float(ci_bonf[0]),
                        "ci_high_bonf": float(ci_bonf[1]),
                        "classification": classify_tau(ci[0], ci[1]),
                        "classification_bonf": classify_tau(
                            ci_bonf[0], ci_bonf[1]
                        ),
                    }
    return summary


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main(
    locked_path: Path = Path("exp02/config/exp02_locked.yaml"),
    phi_dir: Path = Path("exp02/artifacts/phi"),
    raw_ref_dir: Path = Path("exp01/data/raw_ref"),
    run_04_dir: Path = Path("exp02/artifacts/tau"),
    output_dir: Path = Path("exp02/artifacts/tau/bootstrap"),
) -> int:
    print("=" * 70)
    print("RUN-05 — Bootstrap CIs + Bonferroni")
    print("=" * 70)

    locked = load_locked(locked_path)
    phi_all = load_phi_all(phi_dir)
    y_all = load_y_all(raw_ref_dir)

    # Load RUN-04 alpha selection
    with open(run_04_dir / "alpha_selection.json") as f:
        alpha_selection = json.load(f)

    # ---- Retrain 12 probes ----
    print("\n--- Retraining 12 probes ---")
    probes_dir = output_dir / "probes"
    probes = retrain_all_probes(
        phi_all, y_all, locked, alpha_selection, probes_dir
    )
    print(f"  saved {len(probes)} probes to {probes_dir}")

    # ---- Bootstrap all 60 distributions ----
    print("\n--- Bootstrapping 60 distributions (B=5000) ---")
    dist_dir = output_dir / "distributions"
    dists = compute_all_distributions(
        phi_all, y_all, locked, probes, dist_dir, B=B
    )

    n_dist = sum(
        len(by_b)
        for by_cid in dists.values()
        for by_est in by_cid.values()
        for by_b in by_est.values()
    )
    print(f"  computed {n_dist} distributions")

    # ---- Summary ----
    print("\n--- Building summary ---")
    summary = build_summary(dists, y_all)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    # ---- Manifest ----
    manifest = {
        "run": "RUN-05",
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "EXP-02",
        "B": B,
        "alpha": ALPHA,
        "bonferroni_family_size": BONFERRONI_FAMILY_SIZE,
        "seed_master": SEED_MASTER,
        "n_distributions": n_dist,
        "n_probes": len(probes),
        "files": {
            "summary.json": sha256_file(summary_path),
        },
        "probes_dir": str(probes_dir),
        "distributions_dir": str(dist_dir),
    }
    manifest_path = output_dir / "run_05_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    # ---- Verification ----
    print("\n" + "=" * 70)
    print("VERIFICATION")
    print("=" * 70)
    print(f"  probes             : {len(probes)}  (expected 12)")
    print(f"  distributions      : {n_dist}  (expected 60)")
    print(f"  B                  : {B}")
    print(f"  alpha (Bonferroni) : {ALPHA / BONFERRONI_FAMILY_SIZE:.7f}")
    assert len(probes) == 12
    assert n_dist == 60
    print("\n✅ RUN-05 complete")
    print(f"   {summary_path}")
    print(f"   {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
