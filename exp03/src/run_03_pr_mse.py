"""
EXP-03 / RUN-03 — C1: PR vs MSE (diagnostic descriptive association).

Reads frozen artifacts from EXP-02 (mse_grid.json) and EXP-03 (effective_dim.json).
Joins on (config, b_tr, b_te). Retains `condition` from mse_grid.json verbatim.

No recomputation of PR or MSE.
No statistical inference.
No p-values, no significance, no causal claims.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXP03 = REPO / "exp03"
MSE_GRID = REPO / "exp02" / "artifacts" / "tau" / "mse_grid.json"
EFF_DIM = EXP03 / "artifacts" / "effective_dim.json"
PROTOCOL = EXP03 / "config" / "exp03_locked.yaml"

OUT_JSON = EXP03 / "artifacts" / "c1_pr_mse_pairs.json"
OUT_CSV = EXP03 / "artifacts" / "c1_pr_mse_pairs.csv"
OUT_MANIFEST = EXP03 / "artifacts" / "run_03_manifest.json"

PROTOCOL_SHA256_EXPECTED = (
    "b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159"
)
MSE_GRID_SHA256_EXPECTED = (
    "224404b0cfbe22b24f26e79d1b65dd2bcb657d260403d2771e8ab5c9caa94292"
)
EFF_DIM_SHA256_EXPECTED = (
    "73e37652b0851fef025faac6866e45f82af1d705ab6df151ec2d216e9769e089"
)

B_TR_VALUES = ("Z", "X", "Y", "rot")
B_TE_VALUES = ("Z", "X", "Y", "rot")

ALLOWED_PAIR_FIELDS = {
    "pair_index", "condition", "config", "b_tr", "b_te",
    "pr", "mse", "is_unique_config",
}
ALLOWED_META_FIELDS = {
    "run", "experiment", "analysis",
    "protocol_version", "protocol_sha256",
    "sources",
    "n_pairs", "n_unique_configs", "n_condition_config_pairs",
    "n_unique_config_btr_bte",
    "conditions", "configs_unique",
    "note",
}
FORBIDDEN_TOKENS = [
    "p_value", "pval", "p_adj", "pval_adj",
    "ci_low", "ci_high", "confidence_interval", "credible_interval",
    "correlation", "pearson", "spearman", "kendall",
    "r_squared", "r2",
    "significant", "significance",
    "effect_size", "cohens_d", "eta_squared",
    "causal", "causal_claim", "causal_effect",
    "bonferroni", "fdr", "multiple_comparison",
    "threshold",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs() -> None:
    for path, expected, name in [
        (PROTOCOL, PROTOCOL_SHA256_EXPECTED, "protocol"),
        (MSE_GRID, MSE_GRID_SHA256_EXPECTED, "mse_grid"),
        (EFF_DIM, EFF_DIM_SHA256_EXPECTED, "effective_dim"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"missing input: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"{name} SHA-256 mismatch: expected={expected} actual={actual}"
            )


def build_pairs() -> dict:
    mse_grid = json.loads(MSE_GRID.read_text())
    eff_dim = json.loads(EFF_DIM.read_text())

    conditions = sorted(mse_grid.keys())
    configs_per_condition = {c: sorted(mse_grid[c].keys()) for c in conditions}
    unique_configs = sorted({cfg for c in conditions for cfg in configs_per_condition[c]})
    condition_config_pairs = sum(len(v) for v in configs_per_condition.values())

    pairs = []
    pair_index = 0
    unique_config_btr_bte = set()

    for condition in conditions:
        for config in configs_per_condition[condition]:
            if config not in eff_dim:
                raise KeyError(f"config {config} missing from effective_dim.json")
            for b_tr in B_TR_VALUES:
                if b_tr not in mse_grid[condition][config]:
                    raise KeyError(f"missing b_tr {b_tr} for {condition}/{config}")
                if b_tr not in eff_dim[config]:
                    raise KeyError(f"missing b_tr {b_tr} for {config}")
                for b_te in B_TE_VALUES:
                    if b_te not in mse_grid[condition][config][b_tr]:
                        raise KeyError(
                            f"missing b_te {b_te} for {condition}/{config}/{b_tr}"
                        )
                    if b_te not in eff_dim[config][b_tr]:
                        raise KeyError(f"missing b_te {b_te} for {config}/{b_tr}")

                    mse_val = mse_grid[condition][config][b_tr][b_te]
                    pr_val = eff_dim[config][b_tr][b_te]["PR"]

                    if not isinstance(mse_val, (int, float)):
                        raise TypeError(f"MSE not numeric at {condition}/{config}/{b_tr}/{b_te}")
                    if not isinstance(pr_val, (int, float)):
                        raise TypeError(f"PR not numeric at {config}/{b_tr}/{b_te}")

                    unique_config_btr_bte.add((config, b_tr, b_te))

                    pairs.append({
                        "pair_index": pair_index,
                        "condition": condition,
                        "config": config,
                        "b_tr": b_tr,
                        "b_te": b_te,
                        "pr": pr_val,
                        "mse": mse_val,
                        "is_unique_config": (
                            sum(1 for c in conditions if config in configs_per_condition[c]) == 1
                        ),
                    })
                    pair_index += 1

    metadata = {
        "run": "RUN-03",
        "experiment": "EXP-03",
        "analysis": "C1",
        "protocol_version": "1.0",
        "protocol_sha256": PROTOCOL_SHA256_EXPECTED,
        "sources": {
            "mse_grid.json": {
                "path": "exp02/artifacts/tau/mse_grid.json",
                "sha256": MSE_GRID_SHA256_EXPECTED,
            },
            "effective_dim.json": {
                "path": "exp03/artifacts/effective_dim.json",
                "sha256": EFF_DIM_SHA256_EXPECTED,
            },
        },
        "n_pairs": len(pairs),
        "n_unique_configs": len(unique_configs),
        "n_condition_config_pairs": condition_config_pairs,
        "n_unique_config_btr_bte": len(unique_config_btr_bte),
        "conditions": conditions,
        "configs_unique": unique_configs,
        "note": (
            "PR is shared per (config, b_tr, b_te) across conditions. "
            "5 condition/config pairs yield 80 rows but only 48 unique "
            "(config, b_tr, b_te) tuples. n=80 rows != n=80 independent "
            "observations. No statistical inference."
        ),
    }

    return {"metadata": metadata, "pairs": pairs}


def validate_schema(payload: dict) -> None:
    meta = payload["metadata"]
    extra_meta = set(meta.keys()) - ALLOWED_META_FIELDS
    if extra_meta:
        raise AssertionError(f"extra metadata fields: {extra_meta}")

    for p in payload["pairs"]:
        extra = set(p.keys()) - ALLOWED_PAIR_FIELDS
        if extra:
            raise AssertionError(f"extra pair fields: {extra} at pair_index={p['pair_index']}")

    text = json.dumps(payload).lower()
    for token in FORBIDDEN_TOKENS:
        if token in text:
            raise AssertionError(f"forbidden token present in JSON: {token}")


def write_json(payload: dict, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False))
    return sha256_file(path)


def write_csv(payload: dict, path: Path) -> str:
    fieldnames = [
        "pair_index", "condition", "config", "b_tr", "b_te",
        "pr", "mse", "is_unique_config",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for p in payload["pairs"]:
            w.writerow(p)
    return sha256_file(path)


def write_manifest(json_sha: str, csv_sha: str) -> None:
    manifest = {
        "run": "RUN-03",
        "experiment": "EXP-03",
        "protocol_version": "1.0",
        "protocol_sha256": PROTOCOL_SHA256_EXPECTED,
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "analysis": "C1",
        "method": "descriptive co-variation; PR read from effective_dim.json; MSE read from mse_grid.json; join on (config, b_tr, b_te)",
        "n_pairs": 80,
        "n_unique_configs": 3,
        "n_condition_config_pairs": 5,
        "n_unique_config_btr_bte": 48,
        "conditions": ["S_to_S", "S_to_T", "T_to_T"],
        "configs_unique": ["tfim_1.50", "xxz_2.25", "xxz_2.50"],
        "files": {
            "c1_pr_mse_pairs.json": json_sha,
            "c1_pr_mse_pairs.csv": csv_sha,
        },
        "inputs": {
            "mse_grid.json": MSE_GRID_SHA256_EXPECTED,
            "effective_dim.json": EFF_DIM_SHA256_EXPECTED,
            "exp03_locked.yaml": PROTOCOL_SHA256_EXPECTED,
        },
        "non_commitments": [
            "no p-values",
            "no significance claims",
            "no causal claims",
            "no predictive claims",
            "no thresholds",
            "no pooling across conditions",
            "no recomputation of PR",
            "no recomputation of MSE",
            "no modification of EXP-01/EXP-02 frozen artifacts",
        ],
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=False))


def main() -> None:
    verify_inputs()
    payload = build_pairs()
    validate_schema(payload)
    json_sha = write_json(payload, OUT_JSON)
    csv_sha = write_csv(payload, OUT_CSV)
    write_manifest(json_sha, csv_sha)
    print(f"c1_pr_mse_pairs.json  SHA-256 = {json_sha}")
    print(f"c1_pr_mse_pairs.csv   SHA-256 = {csv_sha}")
    print(f"run_03_manifest.json  SHA-256 = {sha256_file(OUT_MANIFEST)}")
    print(f"n_pairs = {len(payload['pairs'])}")


if __name__ == "__main__":
    main()
