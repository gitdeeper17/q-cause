"""
EXP-01 run_04 — analysis orchestrator.

Responsibilities:
    - Parse CLI (uses exp01_checks.parse_04_cli_args — rejects overrides).
    - Verify gate_report (uses exp01_checks.load_and_verify_gate_report).
    - Load bootstrap CSV predictions from out-dir.
    - Validate: paired bootstrap_idx, prediction tuple uniqueness.
    - Compute per-model Δ-level predictions & R² (8 primary deltas).
    - Compute per-iteration ΔR² distributions → L_m, U_m quantiles.
    - Classify outcome (Positive / Strong negative / Inconclusive).
    - Compute summary metrics (SST, MAE, RMSE, range, std).
    - Emit summary_{arm}_N{N}.json, error_vectors, exp01_final_verdict.json.

NON-responsibilities:
    - Training models (run_03).
    - Resampling / bootstrap generation (bootstrap.py).
    - Any .fit() or np.random.choice (forbidden — checked by C02).

CSV input format (from bootstrap.py save_bootstrap_csv):
    arm, N, delta, model, bootstrap_iteration, bootstrap_seed,
    maf2_pred, maf2_ref_selected, n_training_samples, model_fit_attempted
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Import shared helpers
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from exp01_checks import (  # noqa: E402
    Exp01CheckError,
    load_and_verify_gate_report,
    load_locked_config,
    parse_04_cli_args,
)

from analysis_helpers import (  # noqa: E402
    AnalysisError,
    COMPARISON_FAMILY,
    CRITICAL_POINT_DELTA,
    LOWER_QUANTILE,
    R2_FLOOR,
    STRONG_NEGATIVE_R2_CEILING,
    UPPER_QUANTILE,
    classify_outcome,
    classify_outcome_v2,
    classify_outcome_detailed,
    compute_primary_r2,
    compute_quantiles,
    compute_summary_metrics,
    get_applicable_comparisons,
    overall_verdict,
    split_primary_diagnostic_deltas,
    verify_admitted_sizes,
    verify_bootstrap_idx_paired,
    verify_prediction_tuple_uniqueness,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Load training manifest (Amendment 001)
# ---------------------------------------------------------------------------

def load_bootstrap_status_from_manifest(
    manifest_path: Path,
) -> dict[str, str]:
    """
    Load bootstrap_status for each model from training_manifest_{arm}_N{N}.json.

    Returns dict[model_name, status] where status is "APPLICABLE" or "NOT_APPLICABLE".
    """
    if not manifest_path.exists():
        raise AnalysisError(f"Training manifest missing: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AnalysisError(f"Corrupted manifest: {manifest_path}: {exc}") from exc

    provenance = manifest.get("model_provenance", {})
    if not provenance:
        raise AnalysisError(
            f"Manifest missing 'model_provenance': {manifest_path}"
        )

    status_by_model = {}
    for model_name, model_info in provenance.items():
        status = model_info.get("bootstrap_status")
        if status not in ("APPLICABLE", "NOT_APPLICABLE"):
            raise AnalysisError(
                f"Invalid bootstrap_status for '{model_name}' in {manifest_path}: "
                f"{status!r}"
            )
        status_by_model[model_name] = status

    return status_by_model


def parse_args(argv: list[str] | None = None) -> Any:
    """Parse CLI args via exp01_checks.parse_04_cli_args."""
    if argv is None:
        argv = sys.argv[1:]
    return parse_04_cli_args(argv)


# ---------------------------------------------------------------------------
# Gate report validation
# ---------------------------------------------------------------------------

def verify_gate(config_path: Path, gate_report_path: Path) -> dict[str, Any]:
    """Verify gate_report authorizes analysis."""
    if not config_path.exists():
        raise AnalysisError(f"config missing: {config_path}")
    if not gate_report_path.exists():
        raise AnalysisError(f"gate_report missing: {gate_report_path}")
    try:
        cfg = load_locked_config(config_path)
        report = load_and_verify_gate_report(gate_report_path, cfg)
    except Exp01CheckError as exc:
        raise AnalysisError(f"gate_report check failed: {exc}") from exc
    return report


# ---------------------------------------------------------------------------
# Load predictions
# ---------------------------------------------------------------------------

@dataclass
class PredictionsBundle:
    """Bundle of loaded bootstrap predictions."""
    df: Any  # pandas DataFrame
    arm: str
    N: int
    n_models: int
    n_deltas: int
    B: int
    models: list[str]
    deltas: list[float]


def load_predictions_csv(path: Path) -> PredictionsBundle:
    """
    Load a bootstrap predictions CSV.

    Expected columns:
        arm, N, delta, model, bootstrap_iteration, bootstrap_seed,
        maf2_pred, maf2_ref_selected, n_training_samples, model_fit_attempted
    """
    try:
        import pandas as pd
    except ImportError:
        raise AnalysisError("pandas required for run_04")

    if not path.exists():
        raise AnalysisError(f"Predictions CSV missing: {path}")

    df = pd.read_csv(path)

    required_cols = {
        "arm", "N", "delta", "model", "bootstrap_iteration",
        "bootstrap_seed", "maf2_pred", "maf2_ref_selected",
        "n_training_samples", "model_fit_attempted",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise AnalysisError(f"CSV missing required columns: {sorted(missing)}")

    # C14: prediction tuple uniqueness
    verify_prediction_tuple_uniqueness(df)

    arm = df["arm"].iloc[0]
    N = int(df["N"].iloc[0])
    models = sorted(df["model"].unique().tolist())
    deltas = sorted(df["delta"].unique().tolist())
    B = int(df["bootstrap_iteration"].nunique())

    return PredictionsBundle(
        df=df,
        arm=arm,
        N=N,
        n_models=len(models),
        n_deltas=len(deltas),
        B=B,
        models=models,
        deltas=deltas,
    )


# ---------------------------------------------------------------------------
# Per-model statistics
# ---------------------------------------------------------------------------

def compute_delta_predictions(
    df: Any,
    model_name: str,
) -> dict[float, float]:
    """
    For a given model, compute the delta-level prediction for each delta.

    delta_pred(delta) = mean over bootstrap_iterations of maf2_pred.
    """
    sub = df[df["model"] == model_name]
    if sub.empty:
        raise AnalysisError(f"No rows for model '{model_name}'")

    delta_preds = {}
    for delta, group in sub.groupby("delta"):
        delta_preds[float(delta)] = float(group["maf2_pred"].mean())
    return delta_preds


def compute_refs_by_delta(df: Any) -> dict[float, float]:
    """Extract the reference M_AF² per delta (constant across rows)."""
    refs = {}
    for delta, group in df.groupby("delta"):
        # maf2_ref_selected is constant per delta
        values = group["maf2_ref_selected"].unique()
        if len(values) != 1:
            raise AnalysisError(
                f"Non-unique reference for delta={delta}: {values}"
            )
        refs[float(delta)] = float(values[0])
    return refs


def compute_per_iteration_r2(
    df: Any,
    deltas_primary: list[float],
    refs: dict[float, float],
) -> dict[str, np.ndarray]:
    """
    VECTORIZED version — for each model, compute R² per bootstrap iteration
    across primary deltas.

    Uses pandas pivot_table + numpy broadcasting: ~100x faster than the
    original pandas-filter loop.

    For each model m and each bootstrap_iteration b:
        R²_m_b = 1 - SS_res / SS_tot over the 8 primary deltas.

    Returns dict[model_name, array_of_R²_per_iteration (B,)].
    """
    models = sorted(df["model"].unique().tolist())
    refs_arr = np.array([refs[d] for d in deltas_primary], dtype=np.float64)
    mean_ref = float(refs_arr.mean())
    ss_tot = float(np.sum((refs_arr - mean_ref) ** 2))
    if ss_tot == 0.0:
        raise AnalysisError("SS_tot = 0")

    result: dict[str, np.ndarray] = {}

    for model_name in models:
        sub = df[df["model"] == model_name]
        pivot = sub.pivot_table(
            index="bootstrap_iteration",
            columns="delta",
            values="maf2_pred",
            aggfunc="first",
        )

        # Align to deltas_primary; check missing columns
        missing = [d for d in deltas_primary if d not in pivot.columns]
        if missing:
            raise AnalysisError(
                f"Missing prediction: model={model_name} deltas={missing}"
            )
        # Reorder columns to match deltas_primary
        preds_arr = pivot[deltas_primary].values  # (B, n_deltas)

        # Check for NaN
        if np.any(np.isnan(preds_arr)):
            raise AnalysisError(
                f"NaN in predictions for model={model_name}"
            )

        ss_res = np.sum(
            (refs_arr[None, :] - preds_arr) ** 2, axis=1
        )  # (B,)
        r2_per_iter = 1.0 - ss_res / ss_tot  # (B,)

        result[model_name] = r2_per_iter

    return result


# ---------------------------------------------------------------------------
# Full analysis for one (arm, N)
# ---------------------------------------------------------------------------

@dataclass
class AnalysisResult:
    arm: str
    N: int
    r2_per_model: dict[str, float]
    L_m: dict[str, float]  # quantile 0.003333 of ΔR²_phi - ΔR²_m
    U_m: dict[str, float]  # quantile 0.996667 of ΔR²_phi - ΔR²_m
    r2_phi_upper_quantile: float
    r2_primary_phi: float
    summary_metrics: dict[str, Any]
    classification: str
    classification_detailed: dict[str, bool]
    B: int
    n_primary_deltas: int
    n_diagnostic_deltas: int
    per_iteration_r2: dict[str, np.ndarray]


def analyze_bundle(
    bundle: PredictionsBundle,
    bootstrap_status_by_model: dict[str, str] | None = None,
) -> AnalysisResult:
    """
    Full analysis for one (arm, N):
        1. Extract refs per delta.
        2. Split primary/diagnostic deltas.
        3. Compute R² per bootstrap iteration per model.
        4. Compute point-estimate R² per model (using mean predictions).
        5. Compute ΔR² per iteration = R²_phi_b - R²_m_b.
        6. Compute L_m, U_m quantiles.
        7. Classify.
        8. Compute summary metrics.
    """
    df = bundle.df

    # 1. Refs
    refs = compute_refs_by_delta(df)

    # 2. Split
    primary_deltas, diagnostic_deltas = split_primary_diagnostic_deltas(
        bundle.deltas
    )
    if len(primary_deltas) != 8:
        raise AnalysisError(
            f"Expected 8 primary deltas; got {len(primary_deltas)}"
        )

    # 3. Per-iteration R²
    per_iteration_r2 = compute_per_iteration_r2(df, primary_deltas, refs)

    if "phi" not in per_iteration_r2:
        raise AnalysisError("Model 'phi' not found in predictions")

    r2_phi_per_iter = per_iteration_r2["phi"]

    # 4. Point-estimate R² per model (from mean predictions)
    r2_per_model: dict[str, float] = {}
    for model_name in bundle.models:
        delta_preds = compute_delta_predictions(df, model_name)
        # Use delta_preds as "the" prediction per delta
        r2, _, _ = compute_primary_r2(
            bundle.deltas, delta_preds, refs
        )
        r2_per_model[model_name] = r2

    # 5. ΔR² per iteration = R²_phi_b - R²_m_b
    delta_r2_per_iter: dict[str, np.ndarray] = {}
    for m in COMPARISON_FAMILY:
        if m not in per_iteration_r2:
            raise AnalysisError(
                f"Comparison model '{m}' missing from predictions"
            )
        delta_r2_per_iter[m] = r2_phi_per_iter - per_iteration_r2[m]

    # 6. L_m, U_m quantiles
    L_m: dict[str, float] = {}
    U_m: dict[str, float] = {}
    for m in COMPARISON_FAMILY:
        L, U = compute_quantiles(delta_r2_per_iter[m])
        L_m[m] = L
        U_m[m] = U

    # r2_phi_upper_quantile = Q_0.996667(R²_phi_b)
    _, r2_phi_upper = compute_quantiles(r2_phi_per_iter)

    # 7. Classification (Amendment 001: pass bootstrap_status)
    r2_primary_phi = r2_per_model["phi"]
    classification_detailed = {}
    if bootstrap_status_by_model is not None:
        classification_detailed = classify_outcome_detailed(
            L_m, U_m, r2_primary_phi, r2_phi_upper,
            bootstrap_status_by_model,
        )
        if classification_detailed["positive"]:
            classification = "Positive"
        elif (classification_detailed["strong_negative_abs"]
              or classification_detailed["strong_negative_and"]):
            classification = "Strong negative"
        else:
            classification = "Inconclusive"
    else:
        # Fallback to v1 if manifest not provided (for backward compatibility)
        classification = classify_outcome(
            L_m, U_m, r2_primary_phi, r2_phi_upper
        )

    # 8. Summary metrics
    # Compute SST, MAE, RMSE using delta-level predictions of phi
    phi_delta_preds = compute_delta_predictions(df, "phi")
    y_true_arr = np.array([refs[d] for d in primary_deltas])
    y_pred_arr = np.array([phi_delta_preds[d] for d in primary_deltas])
    summary_metrics = compute_summary_metrics(y_true_arr, y_pred_arr)

    return AnalysisResult(
        arm=bundle.arm,
        N=bundle.N,
        r2_per_model=r2_per_model,
        L_m=L_m,
        U_m=U_m,
        r2_phi_upper_quantile=r2_phi_upper,
        r2_primary_phi=r2_primary_phi,
        summary_metrics=summary_metrics,
        classification=classification,
        classification_detailed=classification_detailed,
        B=bundle.B,
        n_primary_deltas=len(primary_deltas),
        n_diagnostic_deltas=len(diagnostic_deltas),
        per_iteration_r2=per_iteration_r2,
    )


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------

def write_summary_json(
    result: AnalysisResult,
    out_path: Path,
    config_sha256: str,
    bootstrap_status_by_model: dict[str, str] | None = None,
) -> None:
    """C06, C07: write summary_{arm}_N{N}.json."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "arm": result.arm,
        "N": result.N,
        "config_sha256": config_sha256,
        "B": result.B,
        "n_primary_deltas": result.n_primary_deltas,
        "n_diagnostic_deltas": result.n_diagnostic_deltas,
        "r2_per_model": result.r2_per_model,
        "L_m": result.L_m,
        "U_m": result.U_m,
        "r2_phi_upper_quantile": result.r2_phi_upper_quantile,
        "r2_primary_phi": result.r2_primary_phi,
        "summary_metrics": result.summary_metrics,
        "classification": result.classification,
        "classification_detailed": result.classification_detailed,
        "bootstrap_status_by_model": bootstrap_status_by_model,
        "amendment_001": "symmetry_structure NOT_APPLICABLE for bootstrap classification",
        "snapshot_level_diagnostics": {
            "diagnostic_only": True,
            "note": "snapshot-level metrics not available in current pipeline",
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_error_vectors_csv(
    result: AnalysisResult,
    out_path: Path,
) -> None:
    """Write per-iteration R² vectors for all models."""
    try:
        import pandas as pd
    except ImportError:
        raise AnalysisError("pandas required")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    B = result.B
    for model_name, r2_arr in result.per_iteration_r2.items():
        for b in range(B):
            rows.append({
                "arm": result.arm,
                "N": result.N,
                "model": model_name,
                "bootstrap_iteration": b,
                "r2": float(r2_arr[b]),
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)


def compute_overall_verdict(
    per_size_results: dict[int, str],
    admitted_sizes: list[int],
) -> str:
    """C11, C15: overall verdict."""
    verify_admitted_sizes(admitted_sizes)
    return overall_verdict(per_size_results, admitted_sizes)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)
    gate_report_path = Path(args.gate_report)
    out_dir = Path(args.out_dir)

    # 1. Verify gate
    try:
        gate = verify_gate(config_path, gate_report_path)
    except AnalysisError as exc:
        print(f"ABORT (gate): {exc}", file=sys.stderr)
        return 1

    admitted_sizes = gate.get("admitted_sizes", [])
    if not admitted_sizes:
        print("ABORT: no admitted sizes", file=sys.stderr)
        return 1

    # Config hash for summary
    import hashlib
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()

    # 2. Find all bootstrap CSV files.
    # Search in out_dir directly first, then in out_dir/probes/.
    csv_files = sorted(out_dir.glob("loo_predictions_*.csv"))
    if not csv_files:
        probes_dir = out_dir / "probes"
        if probes_dir.exists():
            csv_files = sorted(probes_dir.glob("loo_predictions_*.csv"))
    if not csv_files:
        print(
            f"ABORT: no prediction CSVs in {out_dir} or {out_dir / 'probes'}",
            file=sys.stderr,
        )
        return 1

    # 3. Group by (arm, N)
    per_arm_N_results: dict[tuple[str, int], AnalysisResult] = {}

    for csv_path in csv_files:
        try:
            bundle = load_predictions_csv(csv_path)
            # C04: B must be 5000
            if bundle.B != 5000:
                raise AnalysisError(
                    f"C04: B={bundle.B}, expected 5000 (in {csv_path.name})"
                )
            # C08: family == 3 fixed names
            for m in COMPARISON_FAMILY:
                if m not in bundle.models:
                    raise AnalysisError(
                        f"C08: comparison '{m}' missing from predictions"
                    )

            # Amendment 001: load bootstrap_status from manifest
            manifest_path = csv_path.parent / (
                f"training_manifest_{bundle.arm}_N{bundle.N}.json"
            )
            bootstrap_status = load_bootstrap_status_from_manifest(manifest_path)

            result = analyze_bundle(bundle, bootstrap_status_by_model=bootstrap_status)
            per_arm_N_results[(bundle.arm, bundle.N)] = result
        except AnalysisError as exc:
            print(f"ABORT ({csv_path.name}): {exc}", file=sys.stderr)
            return 1

    # 4. Write per-(arm, N) outputs
    final_reports_dir = out_dir / "final_reports"
    for (arm, N), result in per_arm_N_results.items():
        summary_path = final_reports_dir / f"summary_{arm}_N{N}.json"
        # Retrieve bootstrap_status from manifest again
        manifest_path = out_dir / "probes" / (
            f"training_manifest_{arm}_N{N}.json"
        )
        try:
            bs = load_bootstrap_status_from_manifest(manifest_path)
        except AnalysisError:
            bs = None
        write_summary_json(result, summary_path, config_sha256, bs)

        errors_path = final_reports_dir / f"error_vectors_{arm}_N{N}.csv"
        write_error_vectors_csv(result, errors_path)

    # 5. Overall verdict per arm across admitted sizes
    final_verdict: dict[str, Any] = {
        "config_sha256": config_sha256,
        "admitted_sizes": admitted_sizes,
        "per_arm_N": {},
        "overall_by_arm": {},
    }

    arms_seen = set(arm for (arm, _) in per_arm_N_results.keys())
    for arm in sorted(arms_seen):
        per_size_verdicts = {}
        per_size_details = {}
        for size in admitted_sizes:
            if (arm, size) in per_arm_N_results:
                r = per_arm_N_results[(arm, size)]
                per_size_verdicts[size] = r.classification
                per_size_details[size] = {
                    "r2_primary_phi": r.r2_primary_phi,
                    "classification": r.classification,
            "classification_detailed": r.classification_detailed,
                }

        if not per_size_verdicts:
            continue

        # Overall verdict across admitted sizes
        overall = compute_overall_verdict(per_size_verdicts, admitted_sizes)
        final_verdict["per_arm_N"][arm] = per_size_details
        final_verdict["overall_by_arm"][arm] = overall

    # 6. Write final verdict
    verdict_path = final_reports_dir / "exp01_final_verdict.json"
    verdict_path.write_text(
        json.dumps(final_verdict, indent=2), encoding="utf-8"
    )

    # 7. Print summary
    for arm, overall in final_verdict["overall_by_arm"].items():
        print(f"arm={arm}: overall={overall}")

    return 0


if __name__ == "__main__":
    sys.exit(main())


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

__all__ = [
    "parse_args",
    "verify_gate",
    "PredictionsBundle",
    "load_predictions_csv",
    "compute_delta_predictions",
    "compute_refs_by_delta",
    "compute_per_iteration_r2",
    "AnalysisResult",
    "analyze_bundle",
    "write_summary_json",
    "write_error_vectors_csv",
    "compute_overall_verdict",
    "main",
]
