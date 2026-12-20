"""RUN-06 — H3 source-training-regime contrast (primary only).

Frozen decisions:
- Primary H3: Δ_source = τ_test(S_to_T) − τ_test(T_to_T).
- Configs: xxz_2.25, xxz_2.50 (shared held-out across S_to_T and T_to_T).
- Bases: X, Y, rot.
- Distributions: 6 = 2 configs × 3 bases × 1 contrast.
- Point estimate: from RUN-04 tau_point.json (NOT mean of delta_dist).
- CI: percentile_ci(delta_dist, alpha=0.05) + apply_bonferroni_ci(..., 3).
- Exploratory contrasts (S_to_S vs S_to_T, S_to_S vs T_to_T) are DEFERRED
  (disjoint held-out configurations — no overlap).
- No VAE/Ridge/bootstrap re-computation — only element-wise subtraction
  of RUN-05 distributions.

Pairing:
- Both S_to_T and T_to_T distributions for the same (cid, b_te) were
  generated in RUN-05 using the same seed (derive_bootstrap_seed does not
  depend on condition). Element-wise subtraction is therefore valid.

Artifacts:
- exp02/artifacts/tau/h3/h3_primary.json
- exp02/artifacts/tau/h3/exploratory_deferred.json
- exp02/artifacts/tau/h3/distributions/*.npy (6 files)
- exp02/artifacts/tau/h3/run_06_manifest.json
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from exp02.src.analysis_helpers import (
    BONFERRONI_FAMILY_SIZE,
    apply_bonferroni_ci,
    classify_tau,
)
from exp02.src.bootstrap import ALPHA_DEFAULT, percentile_ci
from exp02.src.run_05_bootstrap import derive_bootstrap_seed

__all__ = [
    "BASES",
    "PRIMARY_CONTRAST",
    "PRIMARY_CONFIGS",
    "EXPLORATORY_CONTRASTS",
    "load_distributions",
    "load_tau_point",
    "compute_h3_primary",
    "build_exploratory_deferred",
    "main",
]

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

BASES = ("X", "Y", "rot")
PRIMARY_CONTRAST = "S_to_T_vs_T_to_T"
PRIMARY_CONFIGS = ("xxz_2.25", "xxz_2.50")
EXPLORATORY_CONTRASTS = (
    "S_to_S_vs_S_to_T",
    "S_to_S_vs_T_to_T",
)
ALPHA = ALPHA_DEFAULT
BONFERRONI_FAMILY_SIZE = BONFERRONI_FAMILY_SIZE  # 3


# -----------------------------------------------------------------------------
# Loaders
# -----------------------------------------------------------------------------

def load_distributions(
    dist_dir: Path,
) -> dict[tuple[str, str, str], np.ndarray]:
    """Load all 60 bootstrap distributions from RUN-05.

    Returns: {(cond, cid, b): array (5000,)}
    Files: {dist_dir}/{cond}_{cid}_tau_test_{b}.npy
    """
    dist_dir = Path(dist_dir)
    out: dict[tuple[str, str, str], np.ndarray] = {}
    for cond in ("S_to_S", "S_to_T", "T_to_T"):
        for cid in ("tfim_1.50", "xxz_2.25", "xxz_2.50"):
            for b in ("X", "Y", "rot"):
                path = dist_dir / f"{cond}_{cid}_tau_test_{b}.npy"
                if path.exists():
                    out[(cond, cid, b)] = np.load(path)
    return out


def load_tau_point(tau_point_path: Path) -> dict[str, Any]:
    return json.loads(Path(tau_point_path).read_text())


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# -----------------------------------------------------------------------------
# H3 primary
# -----------------------------------------------------------------------------

def compute_h3_primary(
    dists: dict[tuple[str, str, str], np.ndarray],
    tau_point: dict,
) -> dict[str, Any]:
    """Compute H3 primary: S_to_T vs T_to_T.

    Returns nested dict: {cid: {b: {...}}}
    """
    out: dict[str, Any] = {}
    for cid in PRIMARY_CONFIGS:
        out[cid] = {}
        for b in BASES:
            key_s2t = ("S_to_T", cid, b)
            key_t2t = ("T_to_T", cid, b)
            if key_s2t not in dists:
                raise KeyError(f"Missing RUN-05 dist: {key_s2t}")
            if key_t2t not in dists:
                raise KeyError(f"Missing RUN-05 dist: {key_t2t}")

            dist_s2t = dists[key_s2t]
            dist_t2t = dists[key_t2t]
            if dist_s2t.shape != dist_t2t.shape:
                raise ValueError(
                    f"Shape mismatch: {dist_s2t.shape} vs {dist_t2t.shape}"
                )

            # Element-wise subtraction (pairing valid — same seed)
            delta_dist = dist_s2t - dist_t2t

            # Point estimate: from RUN-04 tau_point.json (NOT mean of delta_dist)
            point_s2t = tau_point["S_to_T"][cid]["tau_test_S_to_T"][b]
            point_t2t = tau_point["T_to_T"][cid]["tau_test_T_to_T"][b]
            point = float(point_s2t - point_t2t)

            # CI from delta_dist
            ci_low, ci_high = percentile_ci(delta_dist, alpha=ALPHA)
            ci_low_b, ci_high_b = apply_bonferroni_ci(
                delta_dist, alpha=ALPHA, family_size=BONFERRONI_FAMILY_SIZE
            )

            out[cid][b] = {
                "point": point,
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
                "ci_low_bonf": float(ci_low_b),
                "ci_high_bonf": float(ci_high_b),
                "classification": classify_tau(ci_low, ci_high),
                "classification_bonf": classify_tau(ci_low_b, ci_high_b),
                "delta_dist_mean": float(np.mean(delta_dist)),
                "delta_dist_std": float(np.std(delta_dist)),
                "_delta_dist": delta_dist,  # returned for saving; stripped before JSON
            }
    return out


# -----------------------------------------------------------------------------
# Exploratory deferred
# -----------------------------------------------------------------------------

def build_exploratory_deferred() -> dict[str, Any]:
    return {
        "status": "deferred",
        "reason": "disjoint heldout configurations",
        "details": {
            "S_to_S_vs_S_to_T": {
                "S_to_S_heldout": ["tfim_1.50"],
                "S_to_T_heldout": ["xxz_2.25", "xxz_2.50"],
                "shared_configs": [],
                "note": "No shared configuration between S_to_S and S_to_T "
                        "held-out sets. Pairing impossible without violating "
                        "the frozen protocol.",
            },
            "S_to_S_vs_T_to_T": {
                "S_to_S_heldout": ["tfim_1.50"],
                "T_to_T_heldout": ["xxz_2.25", "xxz_2.50"],
                "shared_configs": [],
                "note": "No shared configuration between S_to_S and T_to_T "
                        "held-out sets.",
            },
        },
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main(
    run_05_dist_dir: Path = Path("exp02/artifacts/tau/bootstrap/distributions"),
    run_04_tau_point_path: Path = Path("exp02/artifacts/tau/tau_point.json"),
    output_dir: Path = Path("exp02/artifacts/tau/h3"),
) -> int:
    print("=" * 70)
    print("RUN-06 — H3 source-training-regime contrast (primary only)")
    print("=" * 70)

    # ---- Load ----
    dists = load_distributions(run_05_dist_dir)
    tau_point = load_tau_point(run_04_tau_point_path)
    print(f"\nLoaded: {len(dists)} RUN-05 distributions")

    # ---- Compute primary ----
    print("\n--- Computing H3 primary: S_to_T vs T_to_T ---")
    primary = compute_h3_primary(dists, tau_point)

    # ---- Save distributions ----
    output_dir = Path(output_dir)
    out_dist_dir = output_dir / "distributions"
    out_dist_dir.mkdir(parents=True, exist_ok=True)

    n_saved = 0
    for cid, by_b in primary.items():
        for b, entry in by_b.items():
            delta_dist = entry.pop("_delta_dist")  # strip
            arr_path = out_dist_dir / f"{PRIMARY_CONTRAST}_{cid}_tau_test_{b}.npy"
            np.save(arr_path, delta_dist)
            n_saved += 1

    # ---- Serialize primary ----
    primary_path = output_dir / "h3_primary.json"
    primary_path.write_text(
        json.dumps({PRIMARY_CONTRAST: primary}, indent=2, default=str),
        encoding="utf-8",
    )

    # ---- Exploratory deferred ----
    exploratory = build_exploratory_deferred()
    exploratory_path = output_dir / "exploratory_deferred.json"
    exploratory_path.write_text(
        json.dumps(exploratory, indent=2), encoding="utf-8"
    )

    # ---- Manifest ----
    manifest = {
        "run": "RUN-06",
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "EXP-02",
        "primary_contrast": PRIMARY_CONTRAST,
        "primary_configs": list(PRIMARY_CONFIGS),
        "bases": list(BASES),
        "n_distributions": n_saved,
        "B": int(dists[("S_to_T", "xxz_2.25", "X")].shape[0]),
        "alpha": ALPHA,
        "bonferroni_family_size": BONFERRONI_FAMILY_SIZE,
        "n_contrasts_computed": 1,
        "n_contrasts_deferred": len(EXPLORATORY_CONTRASTS),
        "deferred_contrasts": list(EXPLORATORY_CONTRASTS),
        "files": {
            "h3_primary.json": sha256_file(primary_path),
            "exploratory_deferred.json": sha256_file(exploratory_path),
        },
    }
    manifest_path = output_dir / "run_06_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    # ---- Verification ----
    print("\n" + "=" * 70)
    print("VERIFICATION")
    print("=" * 70)
    print(f"  primary contrast       : {PRIMARY_CONTRAST}")
    print(f"  configs                : {list(PRIMARY_CONFIGS)}")
    print(f"  distributions saved    : {n_saved}  (expected 6)")
    print(f"  B                      : {manifest['B']}")
    print(f"  deferred contrasts     : {len(EXPLORATORY_CONTRASTS)}  (expected 2)")
    assert n_saved == 6
    assert manifest["B"] == 5000
    print("\n✅ RUN-06 complete")
    print(f"   {primary_path}")
    print(f"   {exploratory_path}")
    print(f"   {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
