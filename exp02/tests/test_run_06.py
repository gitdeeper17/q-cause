"""Tests for run_06 — H3 source-training-regime contrast (primary only)."""

from pathlib import Path

import numpy as np
import pytest

from exp02.src.run_06_h3 import (
    ALPHA,
    BASES,
    BONFERRONI_FAMILY_SIZE,
    EXPLORATORY_CONTRASTS,
    PRIMARY_CONFIGS,
    PRIMARY_CONTRAST,
    build_exploratory_deferred,
    compute_h3_primary,
    load_distributions,
    load_tau_point,
)
from exp02.src.run_05_bootstrap import derive_bootstrap_seed
from exp02.src.bootstrap import ALPHA_DEFAULT, B_DEFAULT
from exp02.src.analysis_helpers import (
    apply_bonferroni_ci,
    classify_tau,
)
from exp02.src.bootstrap import percentile_ci


RUN05_DIST = Path("exp02/artifacts/tau/bootstrap/distributions")
RUN04_TAU = Path("exp02/artifacts/tau/tau_point.json")


# -----------------------------------------------------------------------------
# Unit tests — constants
# -----------------------------------------------------------------------------

def test_constants():
    assert PRIMARY_CONTRAST == "S_to_T_vs_T_to_T"
    assert PRIMARY_CONFIGS == ("xxz_2.25", "xxz_2.50")
    assert BASES == ("X", "Y", "rot")
    assert EXPLORATORY_CONTRASTS == ("S_to_S_vs_S_to_T", "S_to_S_vs_T_to_T")
    assert ALPHA == ALPHA_DEFAULT
    assert BONFERRONI_FAMILY_SIZE == 3


# -----------------------------------------------------------------------------
# Seed pairing invariant
# -----------------------------------------------------------------------------

def test_same_seed_across_conditions():
    """S_to_T and T_to_T use the same seed per (cid, b) — pairing valid."""
    for cid in ("xxz_2.25", "xxz_2.50"):
        for b in ("X", "Y", "rot"):
            seed = derive_bootstrap_seed(cid, b)
            # derive_bootstrap_seed doesn't depend on condition — verify
            # (just sanity check the value is stable)
            seed2 = derive_bootstrap_seed(cid, b)
            assert seed == seed2
    # Explicit check: seed for S_to_T and T_to_T would be identical
    # because the function signature has no condition argument.
    # The pairing invariant is guaranteed by construction.


# -----------------------------------------------------------------------------
# Distribution loading
# -----------------------------------------------------------------------------

def test_load_distributions_15_tau_test():
    """load_distributions loads only tau_test dists (15 = 5 heldout × 3 b).

    RUN-06 uses only tau_test for H3. The other 3 estimands (tau_train,
    tau_aligned, tau_interaction) are not needed.
    """
    dists = load_distributions(RUN05_DIST)
    # 3 conditions: S_to_S (1 heldout) + S_to_T (2) + T_to_T (2) = 5 heldout
    # 5 heldout × 3 bases (X, Y, rot) = 15 tau_test dists
    assert len(dists) == 15, f"expected 15 tau_test dists, got {len(dists)}"
    for key, arr in dists.items():
        assert arr.shape == (5000,), f"{key}: {arr.shape}"
    # Check S_to_T and T_to_T exist for xxz_2.25 and xxz_2.50
    for cid in ("xxz_2.25", "xxz_2.50"):
        for b in ("X", "Y", "rot"):
            assert ("S_to_T", cid, b) in dists
            assert ("T_to_T", cid, b) in dists
    # Check S_to_S has tfim_1.50
    for b in ("X", "Y", "rot"):
        assert ("S_to_S", "tfim_1.50", b) in dists


def test_load_tau_point():
    tp = load_tau_point(RUN04_TAU)
    assert "S_to_S" in tp
    assert "S_to_T" in tp
    assert "T_to_T" in tp
    # Sample value
    assert "tau_test_S_to_T" in tp["S_to_T"]["xxz_2.25"]
    assert "tau_test_T_to_T" in tp["T_to_T"]["xxz_2.25"]


# -----------------------------------------------------------------------------
# H3 primary — pairing and computation
# -----------------------------------------------------------------------------

def test_h3_primary_shape():
    dists = load_distributions(RUN05_DIST)
    tp = load_tau_point(RUN04_TAU)
    primary = compute_h3_primary(dists, tp)
    assert set(primary.keys()) == set(PRIMARY_CONFIGS)
    for cid in PRIMARY_CONFIGS:
        assert set(primary[cid].keys()) == set(BASES)
        for b in BASES:
            entry = primary[cid][b]
            assert "_delta_dist" in entry
            assert entry["_delta_dist"].shape == (5000,)


def test_h3_primary_elementwise_subtraction():
    """Verify delta_dist = dist_S_to_T − dist_T_to_T (element-wise)."""
    dists = load_distributions(RUN05_DIST)
    tp = load_tau_point(RUN04_TAU)
    primary = compute_h3_primary(dists, tp)

    for cid in PRIMARY_CONFIGS:
        for b in BASES:
            expected = (
                dists[("S_to_T", cid, b)] - dists[("T_to_T", cid, b)]
            )
            actual = primary[cid][b]["_delta_dist"]
            assert np.array_equal(actual, expected), \
                f"element-wise subtraction mismatch at {cid} {b}"


def test_h3_primary_point_from_tau_point():
    """Point estimate from tau_point.json (NOT mean of delta_dist)."""
    dists = load_distributions(RUN05_DIST)
    tp = load_tau_point(RUN04_TAU)
    primary = compute_h3_primary(dists, tp)

    for cid in PRIMARY_CONFIGS:
        for b in BASES:
            expected = (
                tp["S_to_T"][cid]["tau_test_S_to_T"][b]
                - tp["T_to_T"][cid]["tau_test_T_to_T"][b]
            )
            actual = primary[cid][b]["point"]
            assert actual == pytest.approx(expected, abs=1e-15)


def test_h3_primary_ci_from_delta_dist():
    """CI computed from delta_dist, not from input dists."""
    dists = load_distributions(RUN05_DIST)
    tp = load_tau_point(RUN04_TAU)
    primary = compute_h3_primary(dists, tp)

    for cid in PRIMARY_CONFIGS:
        for b in BASES:
            delta_dist = primary[cid][b]["_delta_dist"]
            ci = percentile_ci(delta_dist, alpha=ALPHA)
            ci_b = apply_bonferroni_ci(
                delta_dist, alpha=ALPHA, family_size=BONFERRONI_FAMILY_SIZE
            )
            entry = primary[cid][b]
            assert entry["ci_low"] == pytest.approx(ci[0])
            assert entry["ci_high"] == pytest.approx(ci[1])
            assert entry["ci_low_bonf"] == pytest.approx(ci_b[0])
            assert entry["ci_high_bonf"] == pytest.approx(ci_b[1])


def test_h3_primary_classification():
    """Classification from CI (both unadjusted and Bonferroni)."""
    dists = load_distributions(RUN05_DIST)
    tp = load_tau_point(RUN04_TAU)
    primary = compute_h3_primary(dists, tp)

    for cid in PRIMARY_CONFIGS:
        for b in BASES:
            entry = primary[cid][b]
            assert entry["classification"] == classify_tau(
                entry["ci_low"], entry["ci_high"]
            )
            assert entry["classification_bonf"] == classify_tau(
                entry["ci_low_bonf"], entry["ci_high_bonf"]
            )
            assert entry["classification"] in ("Positive", "Negative", "Inconclusive")
            assert entry["classification_bonf"] in ("Positive", "Negative", "Inconclusive")


def test_h3_primary_delta_dist_stats():
    """delta_dist_mean and delta_dist_std match np.mean / np.std."""
    dists = load_distributions(RUN05_DIST)
    tp = load_tau_point(RUN04_TAU)
    primary = compute_h3_primary(dists, tp)

    for cid in PRIMARY_CONFIGS:
        for b in BASES:
            entry = primary[cid][b]
            dd = entry["_delta_dist"]
            assert entry["delta_dist_mean"] == pytest.approx(float(np.mean(dd)))
            assert entry["delta_dist_std"] == pytest.approx(float(np.std(dd)))


# -----------------------------------------------------------------------------
# Exploratory deferred
# -----------------------------------------------------------------------------

def test_exploratory_deferred_structure():
    ex = build_exploratory_deferred()
    assert ex["status"] == "deferred"
    assert "disjoint" in ex["reason"].lower()
    assert "details" in ex
    for name in EXPLORATORY_CONTRASTS:
        assert name in ex["details"]
        d = ex["details"][name]
        assert d["shared_configs"] == []
        assert "note" in d


def test_exploratory_deferred_heldout_lists():
    ex = build_exploratory_deferred()
    assert ex["details"]["S_to_S_vs_S_to_T"]["S_to_S_heldout"] == ["tfim_1.50"]
    assert ex["details"]["S_to_S_vs_S_to_T"]["S_to_T_heldout"] == [
        "xxz_2.25", "xxz_2.50"
    ]
    assert ex["details"]["S_to_S_vs_T_to_T"]["S_to_S_heldout"] == ["tfim_1.50"]
    assert ex["details"]["S_to_S_vs_T_to_T"]["T_to_T_heldout"] == [
        "xxz_2.25", "xxz_2.50"
    ]


# -----------------------------------------------------------------------------
# End-to-end
# -----------------------------------------------------------------------------

def test_run_06_end_to_end(tmp_path):
    """Run full RUN-06 into tmp_path; verify 6 dists + manifest."""
    from exp02.src import run_06_h3 as r6

    rc = r6.main(
        run_05_dist_dir=RUN05_DIST,
        run_04_tau_point_path=RUN04_TAU,
        output_dir=tmp_path,
    )
    assert rc == 0

    # Files exist
    assert (tmp_path / "h3_primary.json").exists()
    assert (tmp_path / "exploratory_deferred.json").exists()
    assert (tmp_path / "run_06_manifest.json").exists()
    dist_dir = tmp_path / "distributions"
    assert dist_dir.is_dir()
    npy = list(dist_dir.glob("*.npy"))
    assert len(npy) == 6

    # Verify shapes
    for f in npy:
        arr = np.load(f)
        assert arr.shape == (5000,), f"{f.name}: {arr.shape}"

    # Manifest
    import json
    manifest = json.loads((tmp_path / "run_06_manifest.json").read_text())
    assert manifest["n_distributions"] == 6
    assert manifest["B"] == 5000
    assert manifest["n_contrasts_computed"] == 1
    assert manifest["n_contrasts_deferred"] == 2
    assert manifest["primary_contrast"] == PRIMARY_CONTRAST
    assert set(manifest["files"].keys()) == {
        "h3_primary.json", "exploratory_deferred.json"
    }

    # Primary JSON structure
    primary = json.loads((tmp_path / "h3_primary.json").read_text())
    assert PRIMARY_CONTRAST in primary
    for cid in PRIMARY_CONFIGS:
        assert cid in primary[PRIMARY_CONTRAST]
        for b in BASES:
            entry = primary[PRIMARY_CONTRAST][cid][b]
            assert set(entry.keys()) == {
                "point", "ci_low", "ci_high",
                "ci_low_bonf", "ci_high_bonf",
                "classification", "classification_bonf",
                "delta_dist_mean", "delta_dist_std",
            }
            # _delta_dist must be stripped
            assert "_delta_dist" not in entry

    # Exploratory
    ex = json.loads((tmp_path / "exploratory_deferred.json").read_text())
    assert ex["status"] == "deferred"


def test_h3_primary_npy_filenames(tmp_path):
    """Filenames follow {contrast}_{cid}_tau_test_{b}.npy."""
    from exp02.src import run_06_h3 as r6
    rc = r6.main(
        run_05_dist_dir=RUN05_DIST,
        run_04_tau_point_path=RUN04_TAU,
        output_dir=tmp_path,
    )
    assert rc == 0
    dist_dir = tmp_path / "distributions"
    expected = {
        f"{PRIMARY_CONTRAST}_{cid}_tau_test_{b}.npy"
        for cid in PRIMARY_CONFIGS for b in BASES
    }
    actual = {p.name for p in dist_dir.glob("*.npy")}
    assert actual == expected


# -----------------------------------------------------------------------------
# Manifest SHA-256 integrity
# -----------------------------------------------------------------------------

def test_manifest_sha256_files(tmp_path):
    """Manifest SHA-256 matches actual files."""
    import hashlib, json
    from exp02.src import run_06_h3 as r6
    rc = r6.main(
        run_05_dist_dir=RUN05_DIST,
        run_04_tau_point_path=RUN04_TAU,
        output_dir=tmp_path,
    )
    assert rc == 0
    manifest = json.loads((tmp_path / "run_06_manifest.json").read_text())
    for fn, expected in manifest["files"].items():
        actual = hashlib.sha256((tmp_path / fn).read_bytes()).hexdigest()
        assert actual == expected, f"SHA mismatch for {fn}"
