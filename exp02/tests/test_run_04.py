"""Tests for run_04 — Ridge + MSE + τ point estimates."""

from pathlib import Path

import numpy as np
import pytest

from exp02.src.run_04_ridge_mse import (
    ALPHA_GRID,
    BASES,
    CONDITIONS,
    CONFIG_ID_TO_INT,
    INT_TO_CONFIG_ID,
    compute_taus,
    eval_mse_for_condition,
    get_condition_splits,
    load_locked,
    load_phi_all,
    load_y_all,
    select_alpha_for_cell,
    to_nested_json,
    train_probe_for_cell,
)
from exp02.src.run_03_extract_phi import (
    ALL_TFIM_CONFIGS,
    ALL_XXZ_CONFIGS,
    config_id,
)
from exp02.src.mse_probe import RidgeMSEProbe


LOCKED = Path("exp02/config/exp02_locked.yaml")
PHI_DIR = Path("exp02/artifacts/phi")
RAW_REF = Path("exp01/data/raw_ref")


# -----------------------------------------------------------------------------
# Unit tests
# -----------------------------------------------------------------------------

def test_constants():
    assert CONDITIONS == ("S_to_S", "S_to_T", "T_to_T")
    assert BASES == ("Z", "X", "Y", "rot")
    assert len(ALPHA_GRID) == 6
    assert 0.001 in ALPHA_GRID


def test_config_id_to_int_16_entries():
    assert len(CONFIG_ID_TO_INT) == 16
    # TFIM in [0, 4], XXZ in [10, 20]
    tfim_ids = [CONFIG_ID_TO_INT[config_id("tfim", v)] for v in ALL_TFIM_CONFIGS]
    xxz_ids = [CONFIG_ID_TO_INT[config_id("xxz", v)] for v in ALL_XXZ_CONFIGS]
    assert all(0 <= i <= 4 for i in tfim_ids)
    assert all(10 <= i <= 20 for i in xxz_ids)


def test_config_id_to_int_bijection():
    assert len(set(CONFIG_ID_TO_INT.values())) == 16
    for cid, i in CONFIG_ID_TO_INT.items():
        assert INT_TO_CONFIG_ID[i] == cid
    for i, cid in INT_TO_CONFIG_ID.items():
        assert CONFIG_ID_TO_INT[cid] == i


# -----------------------------------------------------------------------------
# Integration tests — loading
# -----------------------------------------------------------------------------

def test_load_phi_all_64_configs():
    phi = load_phi_all(PHI_DIR)
    # 16 configs, 4 b_tr each, 4 b_te each
    assert len(phi) == 16
    for cid, by_btr in phi.items():
        assert set(by_btr.keys()) == set(BASES)
        for b_tr, by_bte in by_btr.items():
            assert set(by_bte.keys()) == set(BASES)


def test_load_phi_all_shapes():
    phi = load_phi_all(PHI_DIR)
    cid0 = next(iter(phi))
    for b_tr in BASES:
        for b_te in BASES:
            arr = phi[cid0][b_tr][b_te]
            assert arr.shape == (2000, 8)
            assert arr.dtype == np.float64


def test_load_y_all_16_complete():
    y = load_y_all(RAW_REF)
    assert len(y) == 16
    expected = {
        config_id(f, v)
        for f, vals in [("tfim", ALL_TFIM_CONFIGS), ("xxz", ALL_XXZ_CONFIGS)]
        for v in vals
    }
    assert set(y.keys()) == expected


def test_load_y_all_values_finite():
    y = load_y_all(RAW_REF)
    for cid, val in y.items():
        assert np.isfinite(val), f"{cid}: {val}"
    # Spot-check values from earlier sessions
    assert y["tfim_0.50"] == pytest.approx(0.005241520038232406)
    assert y["xxz_2.50"] == pytest.approx(0.7327696166384402)


# -----------------------------------------------------------------------------
# Integration tests — splits
# -----------------------------------------------------------------------------

def test_get_splits_S_to_S():
    locked = load_locked(LOCKED)
    pool, held = get_condition_splits(locked, "S_to_S")
    assert set(pool) == {"tfim_0.50", "tfim_0.90", "tfim_1.00", "tfim_1.10"}
    assert set(held) == {"tfim_1.50"}
    assert len(pool) == 4 and len(held) == 1


def test_get_splits_S_to_T():
    locked = load_locked(LOCKED)
    pool, held = get_condition_splits(locked, "S_to_T")
    assert set(pool) == {"tfim_0.50", "tfim_0.90", "tfim_1.00", "tfim_1.10"}
    assert set(held) == {"xxz_2.25", "xxz_2.50"}
    assert len(pool) == 4 and len(held) == 2


def test_get_splits_T_to_T():
    locked = load_locked(LOCKED)
    pool, held = get_condition_splits(locked, "T_to_T")
    assert len(pool) == 9
    assert len(held) == 2
    assert set(held) == {"xxz_2.25", "xxz_2.50"}
    assert "xxz_2.25" not in pool and "xxz_2.50" not in pool


def test_get_splits_disjoint_all_conditions():
    locked = load_locked(LOCKED)
    for cond in CONDITIONS:
        pool, held = get_condition_splits(locked, cond)
        assert set(pool) & set(held) == set(), f"Overlap in {cond}"


# -----------------------------------------------------------------------------
# Integration tests — α selection
# -----------------------------------------------------------------------------

def test_select_alpha_returns_valid():
    locked = load_locked(LOCKED)
    phi_all = load_phi_all(PHI_DIR)
    y_all = load_y_all(RAW_REF)
    pool, _ = get_condition_splits(locked, "S_to_S")
    sel = select_alpha_for_cell(phi_all, y_all, pool, "Z")
    assert sel["alpha_best"] in ALPHA_GRID
    assert len(sel["loo_scores"]) == len(ALPHA_GRID)
    assert sel["selection_basis"] == "Z"
    assert sel["n_pool_configs"] == 4
    assert sel["n_pool_snapshots"] == 4 * 2000


def test_select_alpha_deterministic():
    """Same input → same alpha (closed-form Ridge, no RNG)."""
    locked = load_locked(LOCKED)
    phi_all = load_phi_all(PHI_DIR)
    y_all = load_y_all(RAW_REF)
    pool, _ = get_condition_splits(locked, "S_to_S")
    s1 = select_alpha_for_cell(phi_all, y_all, pool, "Z")
    s2 = select_alpha_for_cell(phi_all, y_all, pool, "Z")
    assert s1["alpha_best"] == s2["alpha_best"]
    assert s1["loo_scores"] == s2["loo_scores"]


# -----------------------------------------------------------------------------
# Integration tests — probe training
# -----------------------------------------------------------------------------

def test_probe_fit_deterministic():
    """Two fits with same α + same data → identical coefficients."""
    locked = load_locked(LOCKED)
    phi_all = load_phi_all(PHI_DIR)
    y_all = load_y_all(RAW_REF)
    pool, _ = get_condition_splits(locked, "S_to_S")
    p1 = train_probe_for_cell(phi_all, y_all, pool, "Z", alpha=1.0)
    p2 = train_probe_for_cell(phi_all, y_all, pool, "Z", alpha=1.0)
    assert np.allclose(p1.coef_, p2.coef_)
    assert p1.intercept_ == pytest.approx(p2.intercept_)


# -----------------------------------------------------------------------------
# Integration tests — MSE grid
# -----------------------------------------------------------------------------

def test_eval_mse_shape_16_keys():
    locked = load_locked(LOCKED)
    phi_all = load_phi_all(PHI_DIR)
    y_all = load_y_all(RAW_REF)
    pool, held = get_condition_splits(locked, "S_to_S")
    probes = {b_tr: train_probe_for_cell(phi_all, y_all, pool, b_tr, 1.0)
              for b_tr in BASES}
    grid = eval_mse_for_condition(probes, phi_all, y_all, held, pool)
    assert len(grid) == len(held)
    cid0 = held[0]
    assert len(grid[cid0]) == 16
    for b_tr in BASES:
        for b_te in BASES:
            assert (b_tr, b_te) in grid[cid0]


def test_mse_values_non_negative():
    locked = load_locked(LOCKED)
    phi_all = load_phi_all(PHI_DIR)
    y_all = load_y_all(RAW_REF)
    pool, held = get_condition_splits(locked, "S_to_S")
    probes = {b_tr: train_probe_for_cell(phi_all, y_all, pool, b_tr, 1.0)
              for b_tr in BASES}
    grid = eval_mse_for_condition(probes, phi_all, y_all, held, pool)
    for cid, by_pair in grid.items():
        for key, val in by_pair.items():
            assert val >= 0, f"{cid} {key}: {val}"


# -----------------------------------------------------------------------------
# Integration tests — τ
# -----------------------------------------------------------------------------

def test_tau_summary_shape():
    locked = load_locked(LOCKED)
    phi_all = load_phi_all(PHI_DIR)
    y_all = load_y_all(RAW_REF)
    pool, held = get_condition_splits(locked, "S_to_S")
    probes = {b_tr: train_probe_for_cell(phi_all, y_all, pool, b_tr, 1.0)
              for b_tr in BASES}
    grid = eval_mse_for_condition(probes, phi_all, y_all, held, pool)
    tau = compute_taus(grid, held, condition="S_to_S")
    assert set(tau.keys()) == set(held)
    cid0 = held[0]
    assert set(tau[cid0].keys()) == {
        "tau_test_S_to_S", "tau_train_S_to_T", "tau_aligned", "tau_interaction"
    }
    for est in ("tau_test_S_to_S", "tau_train_S_to_T", "tau_aligned", "tau_interaction"):
        assert set(tau[cid0][est].keys()) == {"X", "Y", "rot"}


def test_tau_sign_convention():
    """τ_test(Z→X) = MSE(Z,Z) − MSE(Z,X) — check direct formula."""
    locked = load_locked(LOCKED)
    phi_all = load_phi_all(PHI_DIR)
    y_all = load_y_all(RAW_REF)
    pool, held = get_condition_splits(locked, "S_to_S")
    probes = {b_tr: train_probe_for_cell(phi_all, y_all, pool, b_tr, 1.0)
              for b_tr in BASES}
    grid = eval_mse_for_condition(probes, phi_all, y_all, held, pool)
    tau = compute_taus(grid, held, condition="S_to_S")
    cid0 = held[0]
    expected = grid[cid0][("Z", "Z")] - grid[cid0][("Z", "X")]
    assert tau[cid0]["tau_test_S_to_S"]["X"] == pytest.approx(expected)


# -----------------------------------------------------------------------------
# Integration tests — to_nested_json
# -----------------------------------------------------------------------------

def test_to_nested_json():
    grid = {
        "tfim_1.50": {("Z", "Z"): 0.01, ("Z", "X"): 0.02, ("X", "Z"): 0.03,
                      ("X", "X"): 0.04, ("Z", "Y"): 0.05, ("Y", "Z"): 0.06,
                      ("Y", "Y"): 0.07, ("Z", "rot"): 0.08, ("rot", "Z"): 0.09,
                      ("rot", "rot"): 0.10, ("X", "Y"): 0.11, ("X", "rot"): 0.12,
                      ("Y", "X"): 0.13, ("Y", "rot"): 0.14, ("rot", "X"): 0.15,
                      ("rot", "Y"): 0.16}
    }
    nested = to_nested_json(grid)
    assert nested["tfim_1.50"]["Z"]["Z"] == 0.01
    assert nested["tfim_1.50"]["Z"]["X"] == 0.02
    assert nested["tfim_1.50"]["X"]["X"] == 0.04
    assert nested["tfim_1.50"]["rot"]["Y"] == 0.16
    # 16 entries preserved
    assert sum(len(by_bte) for by_bte in nested["tfim_1.50"].values()) == 16


# -----------------------------------------------------------------------------
# End-to-end test — the decisive one
# -----------------------------------------------------------------------------

def test_run_04_end_to_end_80_mse(tmp_path):
    """Run the full pipeline into tmp_path; verify 12/12/80/5."""
    import sys
    from exp02.src import run_04_ridge_mse as r4

    rc = r4.main(
        locked_path=LOCKED,
        phi_dir=PHI_DIR,
        raw_ref_dir=RAW_REF,
        output_dir=tmp_path,
    )
    assert rc == 0

    # Files exist
    for fn in ("mse_grid.json", "alpha_selection.json",
               "tau_point.json", "run_04_manifest.json"):
        assert (tmp_path / fn).exists(), f"missing {fn}"

    # Counts
    import json
    mse = json.loads((tmp_path / "mse_grid.json").read_text())
    alpha = json.loads((tmp_path / "alpha_selection.json").read_text())
    tau = json.loads((tmp_path / "tau_point.json").read_text())
    manifest = json.loads((tmp_path / "run_04_manifest.json").read_text())

    # 80 MSE values: S_to_S 1×16 + S_to_T 2×16 + T_to_T 2×16
    total_mse = sum(
        len(by_bte)
        for cond_grid in mse.values()
        for cid_grid in cond_grid.values()
        for by_bte in cid_grid.values()
    )
    assert total_mse == 80, f"expected 80 MSE, got {total_mse}"

    # 12 alpha selections
    assert sum(len(v) for v in alpha.values()) == 12

    # 5 heldout configs
    total_held = sum(len(v) for v in mse.values())
    assert total_held == 5

    # manifest matches
    assert manifest["n_mse_values"] == 80
    assert manifest["n_probes"] == 12
    assert manifest["n_alpha_selections"] == 12
    assert manifest["n_heldout_configs"] == 5
    assert manifest["n_conditions"] == 3
    assert set(manifest["files"].keys()) == {
        "mse_grid.json", "alpha_selection.json", "tau_point.json"
    }

    # tau_point has a condition-specific test estimand key.
    test_keys = {
        "S_to_S": "tau_test_S_to_S",
        "S_to_T": "tau_test_S_to_T",
        "T_to_T": "tau_test_T_to_T",
    }
    for cond, by_cid in tau.items():
        for cid, ests in by_cid.items():
            assert set(ests.keys()) == {
                test_keys[cond], "tau_train_S_to_T",
                "tau_aligned", "tau_interaction"
            }
