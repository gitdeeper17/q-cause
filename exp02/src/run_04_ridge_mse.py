"""RUN-04 — Ridge + MSE grid + τ point estimates (no bootstrap, no H3).

Frozen decisions:
- Pool = vae_train ∪ vae_dev (source family).
- Held-out = heldout (or target_eval for S_to_T) (target family).
- α selection: LOO at configuration level, on phi_Z only (b_te=Z baseline).
- One Ridge probe per (condition, b_tr) → 12 probes total.
- MSE grid internal: mse_grid[condition][cid][(b_tr, b_te)] → float.
- τ computed via tau_summary (unmodified).
- No bootstrap, no CIs (that is RUN-05).
- No held-out in α selection or probe training.

Artifacts:
- exp02/artifacts/tau/mse_grid.json
- exp02/artifacts/tau/alpha_selection.json
- exp02/artifacts/tau/tau_point.json
- exp02/artifacts/tau/run_04_manifest.json
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from exp02.src.mse_probe import (
    DEFAULT_ALPHA_GRID,
    RidgeMSEProbe,
    compute_mse,
    select_alpha_loo,
)
from exp02.src.run_03_extract_phi import (
    ALL_XXZ_CONFIGS,
    ALL_TFIM_CONFIGS,
    SHOTS_PER_CONFIG_BASIS,
    config_id,
    load_maf2_ref,
)
from exp02.src.tau_estimator import tau_summary

__all__ = [
    "CONDITIONS",
    "BASES",
    "CONFIG_ID_TO_INT",
    "INT_TO_CONFIG_ID",
    "load_phi_all",
    "load_y_all",
    "load_locked",
    "get_condition_splits",
    "select_alpha_for_cell",
    "train_probe_for_cell",
    "eval_mse_for_condition",
    "compute_taus",
    "to_nested_json",
    "main",
]

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

CONDITIONS = ("S_to_S", "S_to_T", "T_to_T")
BASES = ("Z", "X", "Y", "rot")
ALPHA_GRID = DEFAULT_ALPHA_GRID

# Fixed int encoding for config_ids used inside LOO (select_alpha_loo / Ridge fit).
# Values are arbitrary but stable — TFIM in [0, 4], XXZ in [10, 20].
CONFIG_ID_TO_INT = {
    "tfim_0.50": 0,  "tfim_0.90": 1,  "tfim_1.00": 2,  "tfim_1.10": 3,  "tfim_1.50": 4,
    "xxz_0.00": 10,  "xxz_0.25": 11,  "xxz_0.50": 12,  "xxz_0.75": 13,
    "xxz_1.00": 14,  "xxz_1.25": 15,  "xxz_1.50": 16,  "xxz_1.75": 17,
    "xxz_2.00": 18,  "xxz_2.25": 19,  "xxz_2.50": 20,
}
INT_TO_CONFIG_ID = {v: k for k, v in CONFIG_ID_TO_INT.items()}


# -----------------------------------------------------------------------------
# Loaders
# -----------------------------------------------------------------------------

def load_phi_all(phi_dir: Path) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Load 64 φ NPZ → phi[cid][b_tr][b_te] = array(2000, 8)."""
    phi_dir = Path(phi_dir)
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for b_tr in BASES:
        for family_dir in (phi_dir / b_tr).iterdir():
            if not family_dir.is_dir():
                continue
            for npz_path in family_dir.glob("*.npz"):
                cid = npz_path.stem  # e.g. "tfim_0.50"
                d = np.load(npz_path, allow_pickle=True)
                out.setdefault(cid, {})[b_tr] = {
                    b_te: d[f"phi_{b_te}"].astype(np.float64)
                    for b_te in BASES
                }
    # Shape check
    for cid, by_btr in out.items():
        for b_tr, by_bte in by_btr.items():
            for b_te, arr in by_bte.items():
                if arr.shape != (SHOTS_PER_CONFIG_BASIS, 8):
                    raise ValueError(
                        f"φ shape mismatch at cid={cid} b_tr={b_tr} b_te={b_te}: "
                        f"{arr.shape} != ({SHOTS_PER_CONFIG_BASIS}, 8)"
                    )
    return out


def load_y_all(raw_ref_dir: Path) -> dict[str, float]:
    """Load maf2_ref scalars from raw_ref via load_maf2_ref."""
    refs = load_maf2_ref(Path(raw_ref_dir))
    y = {cid: float(entry["maf2_ref"]) for cid, entry in refs.items()}
    # Completeness check: exactly 16 configs
    expected = {
        config_id(fam, v)
        for fam, vals in [("tfim", ALL_TFIM_CONFIGS), ("xxz", ALL_XXZ_CONFIGS)]
        for v in vals
    }
    missing = expected - set(y.keys())
    if missing:
        raise ValueError(f"Missing maf2_ref for: {sorted(missing)}")
    extra = set(y.keys()) - expected
    if extra:
        raise ValueError(f"Unexpected maf2_ref entries: {sorted(extra)}")
    return y


def load_locked(path: Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# -----------------------------------------------------------------------------
# Splits
# -----------------------------------------------------------------------------

def get_condition_splits(
    locked: dict[str, Any], cond: str
) -> tuple[list[str], list[str]]:
    """Return (pool_cids, heldout_cids) for a condition.

    pool     = vae_train ∪ vae_dev  (source family)
    heldout  = heldout ∪ target_eval (target family)
    """
    c = locked["conditions"][cond]
    src = c["source"]
    tgt = c["target"]

    pool_vals = list(c.get("vae_train", [])) + list(c.get("vae_dev", []))
    pool_cids = [config_id(src, float(v)) for v in pool_vals]

    held_vals = list(c.get("heldout", [])) + list(c.get("target_eval", []))
    heldout_cids = [config_id(tgt, float(v)) for v in held_vals]

    # Verify disjointness (no leakage)
    overlap = set(pool_cids) & set(heldout_cids)
    if overlap:
        raise ValueError(
            f"Pool/heldout overlap in condition {cond}: {sorted(overlap)}"
        )
    return pool_cids, heldout_cids


# -----------------------------------------------------------------------------
# α selection
# -----------------------------------------------------------------------------

def _repeat_y(y_all: dict[str, float], cids: list[str]) -> np.ndarray:
    """Concat repeated scalars: for each cid, [y]*2000."""
    return np.concatenate(
        [np.full(SHOTS_PER_CONFIG_BASIS, y_all[cid], dtype=np.float64) for cid in cids]
    )


def _repeat_cid_int(cids: list[str]) -> np.ndarray:
    """Concat repeated int ids: for each cid, [id]*2000."""
    return np.concatenate(
        [np.full(SHOTS_PER_CONFIG_BASIS, CONFIG_ID_TO_INT[cid], dtype=np.int64)
         for cid in cids]
    )


def select_alpha_for_cell(
    phi_all: dict, y_all: dict[str, float], pool_cids: list[str], b_tr: str
) -> dict[str, Any]:
    """LOO-CV α selection on phi_Z only (b_te=Z)."""
    if len(pool_cids) < 2:
        raise ValueError(
            f"Need ≥2 pool configs for LOO, got {len(pool_cids)}: {pool_cids}"
        )
    phi_pool_Z = np.concatenate(
        [phi_all[cid][b_tr]["Z"] for cid in pool_cids], axis=0
    )
    y_pool = _repeat_y(y_all, pool_cids)
    cid_int_pool = _repeat_cid_int(pool_cids)

    best_alpha, scores = select_alpha_loo(
        phi=phi_pool_Z,
        y_per_snapshot=y_pool,
        config_ids=cid_int_pool,
        alpha_grid=ALPHA_GRID,
    )
    return {
        "alpha_best": float(best_alpha),
        "loo_scores": {str(k): float(v) for k, v in scores.items()},
        "n_pool_configs": len(pool_cids),
        "n_pool_snapshots": int(phi_pool_Z.shape[0]),
        "alpha_grid": list(ALPHA_GRID),
        "selection_basis": "Z",
    }


# -----------------------------------------------------------------------------
# Probe training
# -----------------------------------------------------------------------------

def train_probe_for_cell(
    phi_all: dict, y_all: dict[str, float], pool_cids: list[str], b_tr: str, alpha: float
) -> RidgeMSEProbe:
    """Fit one Ridge probe on phi(b_tr, pool, Z) vs y(pool) repeated."""
    phi_pool_Z = np.concatenate(
        [phi_all[cid][b_tr]["Z"] for cid in pool_cids], axis=0
    )
    y_pool = _repeat_y(y_all, pool_cids)
    return RidgeMSEProbe(alpha=alpha).fit(phi_pool_Z, y_pool)


# -----------------------------------------------------------------------------
# MSE grid
# -----------------------------------------------------------------------------

def eval_mse_for_condition(
    probes: dict[str, RidgeMSEProbe],
    phi_all: dict,
    y_all: dict[str, float],
    heldout_cids: list[str],
    pool_cids: list[str],
) -> dict[str, dict[tuple[str, str], float]]:
    """Evaluate MSE grid on held-out: mse_grid[cid][(b_tr, b_te)] → float."""
    if set(pool_cids) & set(heldout_cids):
        raise ValueError(
            f"Leakage: pool ∩ heldout = {sorted(set(pool_cids) & set(heldout_cids))}"
        )
    grid: dict[str, dict[tuple[str, str], float]] = {}
    for cid in heldout_cids:
        y_scalar = y_all[cid]
        per_cid: dict[tuple[str, str], float] = {}
        for b_tr in BASES:
            probe = probes[b_tr]
            for b_te in BASES:
                phi_held = phi_all[cid][b_tr][b_te]
                preds = probe.predict(phi_held)
                mse = compute_mse(y_scalar, preds)
                per_cid[(b_tr, b_te)] = float(mse)
        grid[cid] = per_cid
    return grid


# -----------------------------------------------------------------------------
# τ
# -----------------------------------------------------------------------------

def compute_taus(
    mse_grid: dict,
    heldout_cids: list[str],
    condition: str = "S_to_T",
) -> dict:
    """Direct call to tau_summary, no re-computation."""
    return tau_summary(
        mse_grid, heldout_cids, bases=BASES, condition=condition
    )


# -----------------------------------------------------------------------------
# Serialization
# -----------------------------------------------------------------------------

def to_nested_json(mse_grid: dict) -> dict:
    """Convert mse_grid[cid][(b_tr, b_te)] → mse_grid[cid][b_tr][b_te]."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for cid, by_pair in mse_grid.items():
        out[cid] = {b_tr: {} for b_tr in BASES}
        for (b_tr, b_te), val in by_pair.items():
            out[cid][b_tr][b_te] = float(val)
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main(
    locked_path: Path = Path("exp02/config/exp02_locked.yaml"),
    phi_dir: Path = Path("exp02/artifacts/phi"),
    raw_ref_dir: Path = Path("exp01/data/raw_ref"),
    output_dir: Path = Path("exp02/artifacts/tau"),
) -> int:
    print("=" * 70)
    print("RUN-04 — Ridge + MSE + τ point estimates")
    print("=" * 70)

    locked = load_locked(locked_path)
    phi_all = load_phi_all(phi_dir)
    y_all = load_y_all(raw_ref_dir)

    print(f"\nLoaded: {len(phi_all)} configs, {len(y_all)} y-values")

    all_mse: dict[str, dict] = {}
    all_alpha: dict[str, dict] = {}
    all_tau: dict[str, dict] = {}

    n_probes = 0
    n_alpha = 0

    for cond in CONDITIONS:
        print(f"\n--- {cond} ---")
        pool_cids, heldout_cids = get_condition_splits(locked, cond)
        print(f"  pool    ({len(pool_cids)}): {pool_cids}")
        print(f"  heldout ({len(heldout_cids)}): {heldout_cids}")

        all_alpha[cond] = {}
        probes: dict[str, RidgeMSEProbe] = {}

        for b_tr in BASES:
            sel = select_alpha_for_cell(phi_all, y_all, pool_cids, b_tr)
            all_alpha[cond][b_tr] = sel
            n_alpha += 1
            probe = train_probe_for_cell(
                phi_all, y_all, pool_cids, b_tr, sel["alpha_best"]
            )
            probes[b_tr] = probe
            n_probes += 1
            print(f"  b_tr={b_tr}: α*={sel['alpha_best']}  "
                  f"(LOO best over {sel['n_pool_configs']} configs)")

        mse_grid = eval_mse_for_condition(probes, phi_all, y_all, heldout_cids, pool_cids)
        all_mse[cond] = mse_grid

        all_tau[cond] = compute_taus(
            mse_grid, heldout_cids, condition=cond
        )

    # ---- Save JSONs ----
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mse_path = output_dir / "mse_grid.json"
    alpha_path = output_dir / "alpha_selection.json"
    tau_path = output_dir / "tau_point.json"
    manifest_path = output_dir / "run_04_manifest.json"

    # mse_grid: convert tuple keys → nested
    mse_serializable = {cond: to_nested_json(grid) for cond, grid in all_mse.items()}
    mse_path.write_text(
        json.dumps(mse_serializable, indent=2, default=str), encoding="utf-8"
    )

    # alpha_selection
    alpha_path.write_text(
        json.dumps(all_alpha, indent=2, default=str), encoding="utf-8"
    )

    # tau_point
    tau_path.write_text(
        json.dumps(all_tau, indent=2, default=str), encoding="utf-8"
    )

    # ---- Manifest ----
    n_mse = sum(len(v) for grid in all_mse.values() for v in grid.values())
    n_heldout = sum(len(get_condition_splits(locked, c)[1]) for c in CONDITIONS)

    manifest = {
        "run": "RUN-04",
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "EXP-02",
        "n_conditions": len(CONDITIONS),
        "n_alpha_selections": n_alpha,
        "n_probes": n_probes,
        "n_mse_values": n_mse,
        "n_heldout_configs": n_heldout,
        "files": {
            "mse_grid.json": sha256_file(mse_path),
            "alpha_selection.json": sha256_file(alpha_path),
            "tau_point.json": sha256_file(tau_path),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    # ---- Verification ----
    print("\n" + "=" * 70)
    print("VERIFICATION")
    print("=" * 70)
    print(f"  conditions         : {len(CONDITIONS)}")
    print(f"  alpha selections   : {n_alpha}  (expected 12)")
    print(f"  ridge probes       : {n_probes}  (expected 12)")
    print(f"  MSE values         : {n_mse}  (expected 80)")
    print(f"  heldout configs    : {n_heldout}  (expected 5)")
    assert n_alpha == 12
    assert n_probes == 12
    assert n_mse == 80
    assert n_heldout == 5
    print("\n✅ RUN-04 complete")
    print(f"   {mse_path}")
    print(f"   {alpha_path}")
    print(f"   {tau_path}")
    print(f"   {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
