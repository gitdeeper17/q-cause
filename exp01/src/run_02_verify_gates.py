"""
EXP-01 run_02 — verify generated data and emit gate_report.json.

Responsibilities (STRICT):
    - Read raw_ref/*.npz and snapshots/*/*.npz.
    - Verify M_AF²_shot_est vs M_AF²_ref (bootstrap CI 99%).
    - Verify splits completeness.
    - Verify seed uniqueness.
    - Verify arms symmetry (primary vs sign-invariant counts).
    - Emit gate_report.json (PASS / PASS_WITH_N20_EXCLUDED / INVALID).

DEFERRED:
    - N=16, N=20 verification (data not generated; documented as violations).
    - DMRG convergence check (not applicable to ED).

NON-responsibilities:
    - Training (run_03).
    - Analysis (run_04).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    import yaml
except ImportError as exc:
    raise SystemExit("PyYAML required: pip install pyyaml") from exc


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ADMITTED_SIZES = (12,)              # only N=12 admitted in v1.0
DEFERRED_SIZES = (16, 20)           # documented in violations
BOOTSTRAP_CI_LEVEL = 0.99           # gate confidence level
BOOTSTRAP_RESAMPLES_GATE = 5000     # from YAML gate_resamples
MAF2_GATE_ALPHA = 0.01              # from YAML maf2_gate_alpha

REQUIRED_TFIM_TRAIN_VAL_H = (0.5, 0.9, 1.0, 1.1)
REQUIRED_TFIM_HELDOUT_H = (1.5,)
REQUIRED_XXZ_TRAIN_DELTA = (
    0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0,
)
REQUIRED_XXZ_HELDOUT_DELTA = (2.25, 2.5)


class GateVerifyError(SystemExit):
    """Any run_02 contract violation."""


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_ref(path: Path) -> dict[str, Any]:
    """Load a raw_ref .npz file."""
    if not path.exists():
        raise GateVerifyError(f"Reference file missing: {path}")
    data = np.load(path, allow_pickle=False)
    try:
        return {
            "model": str(data["model"].item()),
            "N": int(data["N"].item()),
            "param_name": str(data["param_name"].item()),
            "param_value": float(data["param_value"].item()),
            "solver": str(data["solver"].item()),
            "energy": float(data["energy"].item()),
            "maf2_ref": float(data["maf2_ref"].item()),
            "zz_nn_ref": float(data["zz_nn_ref"].item()),
            "magnetization": float(data["magnetization"].item()),
            "admitted_for_sampling": bool(data["admitted_for_sampling"].item()),
        }
    finally:
        data.close()


def load_snapshot(path: Path) -> dict[str, Any]:
    """Load a snapshot .npz file."""
    if not path.exists():
        raise GateVerifyError(f"Snapshot file missing: {path}")
    data = np.load(path, allow_pickle=False)
    try:
        return {
            "shots": data["shots"],
            "arm": str(data["arm"].item()),
            "gauge_rule": str(data["gauge_rule"].item()),
            "split": str(data["split"].item()),
            "group_param": float(data["group_param"].item()),
            "maf2_shot_est": float(data["maf2_shot_est"].item()),
            "maf2_ref_selected": float(data["maf2_ref_selected"].item()),
            "seed_hex": str(data["seed_hex"].item()),
        }
    finally:
        data.close()


# ---------------------------------------------------------------------------
# M_AF² bootstrap check
# ---------------------------------------------------------------------------

def compute_maf2_bootstrap_ci(
    shots: np.ndarray,
    n_resamples: int,
    ci_level: float,
    seed: int = 0,
) -> tuple[float, float, float]:
    """
    Compute bootstrap CI for M_AF² from shots.

    Returns (point_est, ci_low, ci_high).
    """
    N = shots.shape[1]
    alt = np.array([(-1) ** i for i in range(N)], dtype=np.int8)

    # Point estimate
    A_vals = (shots * alt[None, :]).sum(axis=1)
    maf2_values = (A_vals ** 2) / (N ** 2)
    point_est = float(maf2_values.mean())

    # Bootstrap
    rng = np.random.default_rng(seed)
    n_shots = shots.shape[0]
    boot_means = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n_shots, size=n_shots)
        boot_means[b] = maf2_values[idx].mean()

    alpha = 1.0 - ci_level
    ci_low = float(np.quantile(boot_means, alpha / 2))
    ci_high = float(np.quantile(boot_means, 1 - alpha / 2))

    return point_est, ci_low, ci_high


def check_maf2_match(
    snapshot: dict[str, Any],
    n_resamples: int,
    ci_level: float,
    seed: int = 0,
) -> dict[str, Any]:
    """
    Check if maf2_ref_selected falls within bootstrap CI of maf2_shot.

    Returns dict with: passed, point_est, ci_low, ci_high, ref, diff, within_ci.
    """
    shots = snapshot["shots"]
    maf2_ref = float(snapshot["maf2_ref_selected"])

    point_est, ci_low, ci_high = compute_maf2_bootstrap_ci(
        shots, n_resamples=n_resamples, ci_level=ci_level, seed=seed
    )

    within_ci = (ci_low <= maf2_ref <= ci_high)
    passed = within_ci or abs(point_est - maf2_ref) < 1e-9  # exact match is also OK

    return {
        "passed": bool(passed),
        "point_est": point_est,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ref": maf2_ref,
        "diff": abs(point_est - maf2_ref),
        "within_ci": bool(within_ci),
    }


# ---------------------------------------------------------------------------
# Splits completeness check
# ---------------------------------------------------------------------------

def expected_splits_for(
    model: str,
    param_value: float,
    tfim_train_val_h: set[float],
    tfim_heldout_h: set[float],
    xxz_train_grid_delta: set[float],
    xxz_heldout_delta: set[float],
) -> list[str]:
    """Return the expected splits for a given (model, param_value)."""
    if model == "tfim":
        train_val = tfim_train_val_h
        heldout = tfim_heldout_h
    else:
        train_val = xxz_train_grid_delta
        heldout = xxz_heldout_delta

    splits = []
    if param_value in train_val:
        splits.extend(["train", "val"])
    elif param_value in heldout:
        splits.append("heldout_extrap")
    splits.append("eval_reserved")
    return splits


def check_splits_complete(
    snapshots_dir: Path,
    arm: str,
    model: str,
    N: int,
    param_name: str,
    param_value: float,
    expected_splits: list[str],
) -> dict[str, Any]:
    """Check that all expected splits exist for a given (model, N, param)."""
    present = []
    missing = []
    for split in expected_splits:
        filename = f"{model}_N{N}_{param_name}{param_value:.2f}_{split}.npz"
        path = snapshots_dir / arm / filename
        if path.exists():
            present.append(split)
        else:
            missing.append(split)
    return {
        "passed": len(missing) == 0,
        "present": present,
        "missing": missing,
    }


# ---------------------------------------------------------------------------
# Seed uniqueness check
# ---------------------------------------------------------------------------

def check_seed_uniqueness(snapshots_dir: Path, arm: str) -> dict[str, Any]:
    """Verify that all seed_hex values are unique across snapshots."""
    seen: dict[str, list[str]] = {}
    n_total = 0

    for path in sorted((snapshots_dir / arm).glob("*.npz")):
        n_total += 1
        data = np.load(path, allow_pickle=False)
        try:
            seed_hex = str(data["seed_hex"].item())
        finally:
            data.close()
        seen.setdefault(seed_hex, []).append(path.name)

    duplicates = {k: v for k, v in seen.items() if len(v) > 1}
    return {
        "passed": len(duplicates) == 0,
        "n_total": n_total,
        "n_unique": len(seen),
        "n_duplicates": len(duplicates),
        "duplicates": duplicates,
    }


# ---------------------------------------------------------------------------
# Arms symmetry check
# ---------------------------------------------------------------------------

def check_arms_symmetry(snapshots_dir: Path) -> dict[str, Any]:
    """Verify that both arms have the same file count."""
    primary_files = set(
        p.name for p in (snapshots_dir / "primary_raw").glob("*.npz")
    )
    sign_inv_files = set(
        p.name for p in (snapshots_dir / "sign_invariant_ablation").glob("*.npz")
    )

    only_primary = primary_files - sign_inv_files
    only_sign_inv = sign_inv_files - primary_files

    return {
        "passed": len(only_primary) == 0 and len(only_sign_inv) == 0,
        "n_primary": len(primary_files),
        "n_sign_inv": len(sign_inv_files),
        "only_primary": sorted(only_primary),
        "only_sign_inv": sorted(only_sign_inv),
    }


# ---------------------------------------------------------------------------
# Main verification orchestrator
# ---------------------------------------------------------------------------

def verify_all(
    data_root: Path,
    config: dict[str, Any],
    n_resamples: int,
    ci_level: float,
) -> dict[str, Any]:
    """
    Perform all verifications and return the gate report dict.
    """
    raw_ref_dir = data_root / "raw_ref"
    snapshots_dir = data_root / "snapshots"

    if not raw_ref_dir.exists():
        raise GateVerifyError(f"raw_ref dir missing: {raw_ref_dir}")
    if not snapshots_dir.exists():
        raise GateVerifyError(f"snapshots dir missing: {snapshots_dir}")

    # Extract required params from config
    tfim_train_val_h = set(config["models"]["tfim_train_val_h"])
    tfim_heldout_h = set(config["models"]["tfim_heldout_h"])
    xxz_train_grid_delta = set(config["models"]["xxz_train_grid_delta"])
    xxz_heldout_delta = set(config["models"]["xxz_extrapolation_diagnostics_delta"])

    violations: list[dict[str, Any]] = []

    # --- 1. Enumerate refs ---
    ref_files = sorted(raw_ref_dir.glob("*.npz"))
    refs = []
    for p in ref_files:
        try:
            refs.append({**load_ref(p), "path": str(p)})
        except Exception as exc:
            violations.append({"code": "REF_LOAD_ERROR", "path": str(p), "error": str(exc)})

    # --- 2. Check N=16, N=20 deferred ---
    admitted_sizes_found = set(r["N"] for r in refs)
    for s in DEFERRED_SIZES:
        violations.append({
            "N": s,
            "code": "SIZE_DEFERRED",
            "reason": (
                "deferred: needs sparse ED"
                if s == 16
                else "deferred: needs DMRG (not installed)"
            ),
        })

    # --- 3. Check all admitted sizes are present ---
    for s in ADMITTED_SIZES:
        if s not in admitted_sizes_found:
            violations.append({
                "code": "ADMITTED_SIZE_MISSING",
                "N": s,
            })

    # --- 4. Check M_AF² match for all snapshots ---
    maf2_checks = []
    n_maf2_passed = 0
    n_maf2_failed = 0

    for arm in config["sampling"]["arms"]:
        arm_dir = snapshots_dir / arm
        if not arm_dir.exists():
            violations.append({"code": "ARM_DIR_MISSING", "arm": arm})
            continue

        for snap_path in sorted(arm_dir.glob("*.npz")):
            try:
                snap = load_snapshot(snap_path)
            except Exception as exc:
                violations.append({
                    "code": "SNAP_LOAD_ERROR", "path": str(snap_path), "error": str(exc)
                })
                continue

            # Use deterministic seed based on snapshot filename
            file_seed = int(hashlib.sha256(snap_path.name.encode()).hexdigest()[:8], 16)
            try:
                res = check_maf2_match(
                    snap, n_resamples=n_resamples, ci_level=ci_level, seed=file_seed
                )
            except Exception as exc:
                violations.append({
                    "code": "MAF2_CHECK_ERROR",
                    "path": str(snap_path),
                    "error": str(exc),
                })
                continue

            maf2_checks.append({
                "path": snap_path.name,
                "arm": arm,
                **res,
            })

            if res["passed"]:
                n_maf2_passed += 1
            else:
                n_maf2_failed += 1
                violations.append({
                    "code": "MAF2_MISMATCH",
                    "path": str(snap_path),
                    "point_est": res["point_est"],
                    "ci_low": res["ci_low"],
                    "ci_high": res["ci_high"],
                    "ref": res["ref"],
                })

    # --- 5. Check splits completeness ---
    splits_checks = []
    for ref in refs:
        model = ref["model"]
        N = ref["N"]
        param_name = ref["param_name"]
        param_value = ref["param_value"]

        expected = expected_splits_for(
            model=model, param_value=param_value,
            tfim_train_val_h=tfim_train_val_h,
            tfim_heldout_h=tfim_heldout_h,
            xxz_train_grid_delta=xxz_train_grid_delta,
            xxz_heldout_delta=xxz_heldout_delta,
        )

        for arm in config["sampling"]["arms"]:
            result = check_splits_complete(
                snapshots_dir=snapshots_dir,
                arm=arm, model=model, N=N,
                param_name=param_name, param_value=param_value,
                expected_splits=expected,
            )
            splits_checks.append({
                "model": model, "N": N,
                "param": f"{param_name}={param_value:.2f}",
                "arm": arm,
                **result,
            })
            if not result["passed"]:
                violations.append({
                    "code": "SPLITS_INCOMPLETE",
                    "model": model, "N": N,
                    "param": f"{param_name}={param_value:.2f}",
                    "arm": arm,
                    "missing": result["missing"],
                })

    # --- 6. Seed uniqueness ---
    seed_checks = {}
    for arm in config["sampling"]["arms"]:
        arm_dir = snapshots_dir / arm
        if not arm_dir.exists():
            continue
        result = check_seed_uniqueness(snapshots_dir, arm)
        seed_checks[arm] = result
        if not result["passed"]:
            violations.append({
                "code": "SEED_DUPLICATE",
                "arm": arm,
                "n_duplicates": result["n_duplicates"],
            })

    # --- 7. Arms symmetry ---
    arms_check = check_arms_symmetry(snapshots_dir)
    if not arms_check["passed"]:
        violations.append({
            "code": "ARMS_ASYMMETRIC",
            **arms_check,
        })

    # --- 8. Determine overall status ---
    has_admitted = set(ADMITTED_SIZES).issubset(admitted_sizes_found)
    has_failures = (
        n_maf2_failed > 0
        or not arms_check["passed"]
        or any(not sc["passed"] for sc in splits_checks)
        or any(not s["passed"] for s in seed_checks.values())
        or not has_admitted
    )

    if not has_admitted:
        overall_status = "INVALID"
    elif has_failures:
        overall_status = "INVALID"
    else:
        overall_status = "PASS_WITH_N20_EXCLUDED"

    return {
        "overall_status": overall_status,
        "admitted_sizes": sorted(s for s in ADMITTED_SIZES if s in admitted_sizes_found),
        "violations": violations,
        "checks": {
            "maf2_match": {
                "n_checked": len(maf2_checks),
                "n_passed": n_maf2_passed,
                "n_failed": n_maf2_failed,
            },
            "splits_complete": {
                "n_checked": len(splits_checks),
                "n_passed": sum(1 for sc in splits_checks if sc["passed"]),
            },
            "seed_uniqueness": seed_checks,
            "arms_symmetry": arms_check,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_02_verify_gates.py",
        description="EXP-01 data verification and gate_report generation",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES_GATE
    )
    parser.add_argument("--ci-level", type=float, default=BOOTSTRAP_CI_LEVEL)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)
    data_root = Path(args.data_dir)
    out_path = Path(args.out)

    if not config_path.exists():
        print(f"ABORT: config missing: {config_path}", file=sys.stderr)
        return 1

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    try:
        report = verify_all(
            data_root=data_root,
            config=config,
            n_resamples=args.bootstrap_resamples,
            ci_level=args.ci_level,
        )
    except GateVerifyError as exc:
        print(f"ABORT: {exc}", file=sys.stderr)
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"overall_status: {report['overall_status']}")
    print(f"admitted_sizes: {report['admitted_sizes']}")
    print(f"violations: {len(report['violations'])}")
    print(f"maf2: {report['checks']['maf2_match']['n_passed']}/"
          f"{report['checks']['maf2_match']['n_checked']} passed")
    print(f"splits: {report['checks']['splits_complete']['n_passed']}/"
          f"{report['checks']['splits_complete']['n_checked']} passed")
    print(f"gate_report written to: {out_path}")

    # Return 0 for PASS or PASS_WITH_N20_EXCLUDED, non-zero otherwise
    return 0 if report["overall_status"] in ("PASS", "PASS_WITH_N20_EXCLUDED") else 1


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "GateVerifyError",
    "ADMITTED_SIZES",
    "DEFERRED_SIZES",
    "BOOTSTRAP_CI_LEVEL",
    "BOOTSTRAP_RESAMPLES_GATE",
    "load_ref",
    "load_snapshot",
    "compute_maf2_bootstrap_ci",
    "check_maf2_match",
    "expected_splits_for",
    "check_splits_complete",
    "check_seed_uniqueness",
    "check_arms_symmetry",
    "verify_all",
    "parse_args",
    "main",
]
