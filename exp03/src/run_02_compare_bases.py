"""EXP-03 RUN-02: B1 + B2 — recomputation + cross-validation.

Recomputed from φ (original) using compare_* functions from RUN-01.
Cross-validated against RUN-01 artifacts (distributions.json,
effective_dim.json) with np.allclose.
"""

from __future__ import annotations

import json
import hashlib
import numpy as np
from pathlib import Path
from datetime import datetime, timezone

from exp03.src.run_01_characterize import (
    compare_distributions_across_b_te,
    compare_PR_across_b_te,
    LOCKED_YAML,
    LOCKED_SHA256,
    BASES,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DIST_PATH = REPO_ROOT / "exp03" / "artifacts" / "distributions.json"
ED_PATH = REPO_ROOT / "exp03" / "artifacts" / "effective_dim.json"
OUTPUT_DIR = REPO_ROOT / "exp03" / "artifacts"

# Tolerance for cross-validation
ATOL = 1e-6


def _verify_protocol() -> str:
    """Verify locked protocol SHA-256."""
    actual = hashlib.sha256(LOCKED_YAML.read_bytes()).hexdigest()
    if actual != LOCKED_SHA256:
        raise RuntimeError(
            f"exp03_locked.yaml SHA-256 mismatch\n"
            f"  expected: {LOCKED_SHA256}\n"
            f"  actual:   {actual}"
        )
    return actual


def _verify_inputs() -> tuple[dict, dict, list[str]]:
    """Load RUN-01 artifacts + verify coverage. Raise on mismatch."""
    if not DIST_PATH.exists():
        raise FileNotFoundError(f"Missing RUN-01 distributions.json: {DIST_PATH}")
    if not ED_PATH.exists():
        raise FileNotFoundError(f"Missing RUN-01 effective_dim.json: {ED_PATH}")

    dist = json.loads(DIST_PATH.read_text())
    ed = json.loads(ED_PATH.read_text())

    configs = sorted(dist.keys())
    if len(configs) != 16:
        raise RuntimeError(f"Expected 16 configs, got {len(configs)}")
    if set(dist.keys()) != set(ed.keys()):
        raise RuntimeError("dist and ed config keys mismatch")

    for cid in configs:
        if len(dist[cid]) != 4:
            raise RuntimeError(f"{cid}: expected 4 b_tr, got {len(dist[cid])}")
        for b_tr in BASES:
            if b_tr not in dist[cid]:
                raise RuntimeError(f"{cid}/{b_tr}: missing b_tr")
            if len(dist[cid][b_tr]) != 4:
                raise RuntimeError(
                    f"{cid}/{b_tr}: expected 4 b_te, got {len(dist[cid][b_tr])}"
                )

    return dist, ed, configs


def main() -> int:
    """RUN-02: B1 + B2 cross-b_te (recompute + cross-validate).

    Step 1: Verify protocol SHA-256.
    Step 2: Verify RUN-01 inputs (16 configs × 4 b_tr × 4 b_te = 256).
    Step 3: Recompute B1 + B2 (from φ).
    Step 4: Cross-validate against RUN-01 artifacts (np.allclose, atol=1e-6).
    Step 5: Save JSONs.
    Step 6: Write manifest.

    IMPORTANT: No output file is written until steps 1-4 pass.
    """
    print("=" * 70)
    print("RUN-02: B1 + B2 cross-b_te (recompute + cross-validate)")
    print("=" * 70)

    # Step 1
    protocol_sha = _verify_protocol()
    print(f"✅ Protocol SHA-256 verified: {protocol_sha[:16]}...")

    # Step 2
    dist_ref, ed_ref, configs = _verify_inputs()
    print(f"✅ RUN-01 artifacts verified: {len(configs)} configs")

    # Step 3: recompute (in memory — no writes yet)
    b1 = {}
    b2 = {}
    n_b1 = 0
    n_b2 = 0
    for cid in configs:
        b1[cid] = {}
        b2[cid] = {}
        for b_tr in BASES:
            d = compare_distributions_across_b_te(cid, b_tr)
            p = compare_PR_across_b_te(cid, b_tr)
            b1[cid][b_tr] = d
            b2[cid][b_tr] = p
            n_b1 += len(d)
            n_b2 += len(p)

    if n_b1 != 256 or n_b2 != 256:
        raise RuntimeError(
            f"Recompute incomplete: B1={n_b1}, B2={n_b2} (expected 256/256)"
        )
    print(f"✅ Recompute complete: B1={n_b1}, B2={n_b2}")

    # Step 4: cross-validate
    mismatches = 0
    for cid in configs:
        for b_tr in BASES:
            for b_te in BASES:
                m_ref = np.array(dist_ref[cid][b_tr][b_te]["mean"])
                m_new = np.array(b1[cid][b_tr][b_te]["mean"])
                if not np.allclose(m_ref, m_new, atol=ATOL):
                    mismatches += 1
                c_ref = np.array(dist_ref[cid][b_tr][b_te]["covariance"])
                c_new = np.array(b1[cid][b_tr][b_te]["covariance"])
                if not np.allclose(c_ref, c_new, atol=ATOL):
                    mismatches += 1
                if dist_ref[cid][b_tr][b_te]["n"] != b1[cid][b_tr][b_te]["n"]:
                    mismatches += 1
                pr_ref = ed_ref[cid][b_tr][b_te]["PR"]
                pr_new = b2[cid][b_tr][b_te]
                if not np.isclose(pr_ref, pr_new, atol=ATOL):
                    mismatches += 1

    if mismatches > 0:
        raise RuntimeError(f"Cross-validation FAILED: {mismatches} mismatches")
    print(f"✅ Cross-validation PASSED: 0 mismatches (atol={ATOL})")

    # Step 5: save (only after all verification passed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    b1_path = OUTPUT_DIR / "b1_comparison.json"
    b2_path = OUTPUT_DIR / "b2_pr_comparison.json"
    manifest_path = OUTPUT_DIR / "run_02_manifest.json"

    b1_path.write_text(json.dumps(b1, indent=2))
    b2_path.write_text(json.dumps(b2, indent=2))

    # Step 6: manifest
    manifest = {
        "run": "RUN-02",
        "experiment": "EXP-03",
        "protocol_version": "1.0",
        "protocol_sha256": protocol_sha,
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "method": "recomputed from φ + cross-validated against RUN-01 artifacts",
        "configs": configs,
        "n_configs": len(configs),
        "n_b_tr": 4,
        "n_b_te": 4,
        "n_groups": 64,
        "n_b1": n_b1,
        "n_b2": n_b2,
        "cross_validation": {
            "b1_vs_distributions_json": {"atol": ATOL, "mismatches": 0},
            "b2_vs_effective_dim_json": {"atol": ATOL, "mismatches": 0},
        },
        "files": {
            "b1_comparison.json": hashlib.sha256(b1_path.read_bytes()).hexdigest(),
            "b2_pr_comparison.json": hashlib.sha256(b2_path.read_bytes()).hexdigest(),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"✅ b1_comparison.json: {b1_path}")
    print(f"✅ b2_pr_comparison.json: {b2_path}")
    print(f"✅ run_02_manifest.json: {manifest_path}")
    print(f"\n✅ RUN-02 complete: 64 groups, B1=256, B2=256")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
