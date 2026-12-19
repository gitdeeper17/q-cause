"""Tests for run_02 — train 8 VAEs (EXP-02)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from exp02.src.run_02_train_vaes import (
    VAE_TRAIN_TFIM,
    VAE_TRAIN_XXZ,
    MASTER_SEED,
    N_SITES,
    BASES,
    derive_seed,
    config_id,
    load_snapshots_for_configs,
    train_vae_for_cell,
    save_vae_weights,
    update_training_manifest,
)


def test_constants():
    assert VAE_TRAIN_TFIM == (0.5, 0.9, 1.1)
    assert VAE_TRAIN_XXZ == (0.0, 0.25, 0.5, 0.75, 1.25, 1.5, 1.75)
    assert MASTER_SEED == 20261219
    assert N_SITES == 12
    assert set(BASES) == {"Z", "X", "Y", "rot"}


def test_derive_seed_deterministic():
    s1 = derive_seed(MASTER_SEED, "tfim", "Z")
    s2 = derive_seed(MASTER_SEED, "tfim", "Z")
    assert s1 == s2


def test_derive_seed_different_inputs():
    s1 = derive_seed(MASTER_SEED, "tfim", "Z")
    s2 = derive_seed(MASTER_SEED, "tfim", "X")
    s3 = derive_seed(MASTER_SEED, "xxz", "Z")
    assert s1 != s2
    assert s1 != s3
    assert s2 != s3


def test_derive_seed_stable_across_calls():
    for _ in range(10):
        assert derive_seed(MASTER_SEED, "tfim", "Z") == \
               derive_seed(MASTER_SEED, "tfim", "Z")


def test_config_id_format():
    assert config_id("tfim", 0.5) == "tfim_0.50"
    assert config_id("xxz", 0.0) == "xxz_0.00"
    assert config_id("xxz", 1.25) == "xxz_1.25"


def test_load_snapshots_for_configs_basic():
    """Load snapshots for tfim_0.50 only (1 config)."""
    all_s, meta = load_snapshots_for_configs(
        Path("exp02/data/snapshots"), "Z", "tfim", (0.5,)
    )
    assert all_s.shape == (2000, 12)
    assert all_s.dtype == np.int8
    assert len(meta) == 1
    assert meta[0]["config_id"] == "tfim_0.50"
    assert meta[0]["n_shots"] == 2000


def test_load_snapshots_for_configs_tfim_train():
    """Load TFIM vae_train (3 configs × 2000 = 6000)."""
    all_s, meta = load_snapshots_for_configs(
        Path("exp02/data/snapshots"), "Z", "tfim", VAE_TRAIN_TFIM
    )
    assert all_s.shape == (6000, 12)
    assert len(meta) == 3
    # Check metadata preserves config identity
    config_ids = [m["config_id"] for m in meta]
    assert "tfim_0.50" in config_ids
    assert "tfim_0.90" in config_ids
    assert "tfim_1.10" in config_ids


def test_load_snapshots_for_configs_xxz_train():
    """Load XXZ vae_train (7 configs × 2000 = 14000)."""
    all_s, meta = load_snapshots_for_configs(
        Path("exp02/data/snapshots"), "Z", "xxz", VAE_TRAIN_XXZ
    )
    assert all_s.shape == (14000, 12)
    assert len(meta) == 7


def test_load_snapshots_excludes_heldout_tfim():
    """TFIM vae_train does NOT include h=1.0 (dev) or h=1.5 (heldout)."""
    all_s, meta = load_snapshots_for_configs(
        Path("exp02/data/snapshots"), "Z", "tfim", VAE_TRAIN_TFIM
    )
    config_ids = [m["config_id"] for m in meta]
    assert "tfim_1.00" not in config_ids
    assert "tfim_1.50" not in config_ids


def test_load_snapshots_excludes_heldout_xxz():
    """XXZ vae_train does NOT include delta=1.0, 2.0 (dev) or 2.25, 2.5 (heldout)."""
    all_s, meta = load_snapshots_for_configs(
        Path("exp02/data/snapshots"), "Z", "xxz", VAE_TRAIN_XXZ
    )
    config_ids = [m["config_id"] for m in meta]
    assert "xxz_1.00" not in config_ids
    assert "xxz_2.00" not in config_ids
    assert "xxz_2.25" not in config_ids
    assert "xxz_2.50" not in config_ids


def test_load_snapshots_order_independence():
    """Order of train_params does not change concatenation."""
    s1, m1 = load_snapshots_for_configs(
        Path("exp02/data/snapshots"), "Z", "tfim", (0.5, 0.9, 1.1)
    )
    s2, m2 = load_snapshots_for_configs(
        Path("exp02/data/snapshots"), "Z", "tfim", (1.1, 0.5, 0.9)
    )
    assert np.array_equal(s1, s2)
    assert [m["config_id"] for m in m1] == [m["config_id"] for m in m2]


def test_load_snapshots_missing_raises():
    """Non-existent config raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_snapshots_for_configs(
            Path("exp02/data/snapshots"), "Z", "tfim", (99.0,)
        )


def test_train_vae_for_cell_runs():
    """VAE training completes for a single cell."""
    all_s, _ = load_snapshots_for_configs(
        Path("exp02/data/snapshots"), "Z", "tfim", (0.5,)
    )
    # Use small epochs for test speed
    model, seed = train_vae_for_cell(all_s, "tfim", "Z")
    assert model is not None
    assert seed > 0


def test_train_vae_for_cell_seed_matches_derive():
    """Seed used by train_vae_for_cell matches derive_seed."""
    all_s, _ = load_snapshots_for_configs(
        Path("exp02/data/snapshots"), "Z", "tfim", (0.5,)
    )
    _, seed = train_vae_for_cell(all_s, "tfim", "Z")
    assert seed == derive_seed(MASTER_SEED, "tfim", "Z")


def test_save_vae_weights(tmp_path):
    """save_vae_weights produces a .pt file with expected contents."""
    all_s, _ = load_snapshots_for_configs(
        Path("exp02/data/snapshots"), "Z", "tfim", (0.5,)
    )
    model, seed = train_vae_for_cell(all_s, "tfim", "Z")
    path = save_vae_weights(model, "tfim", "Z", seed, tmp_path)
    assert path.exists()

    # Load and verify
    loaded = torch.load(path, weights_only=False)
    assert "encoder_state_dict" in loaded
    assert "decoder_state_dict" in loaded
    assert loaded["family"] == "tfim"
    assert loaded["basis"] == "Z"
    assert loaded["seed"] == seed
    assert loaded["n_sites"] == 12
    assert loaded["latent_dim"] == 8


def test_save_vae_weights_loadable_independently(tmp_path):
    """encoder_state_dict and decoder_state_dict can be loaded separately."""
    all_s, _ = load_snapshots_for_configs(
        Path("exp02/data/snapshots"), "Z", "tfim", (0.5,)
    )
    model, seed = train_vae_for_cell(all_s, "tfim", "Z")
    path = save_vae_weights(model, "tfim", "Z", seed, tmp_path)

    loaded = torch.load(path, weights_only=False)
    enc_sd = loaded["encoder_state_dict"]
    dec_sd = loaded["decoder_state_dict"]

    # Verify they are state_dicts (dict of tensors)
    assert isinstance(enc_sd, dict)
    assert isinstance(dec_sd, dict)
    assert all(isinstance(v, torch.Tensor) for v in enc_sd.values())
    assert all(isinstance(v, torch.Tensor) for v in dec_sd.values())


def test_update_training_manifest(tmp_path):
    """training_manifest.json has expected structure."""
    entries = [
        {
            "family": "tfim", "basis": "Z", "seed": 123,
            "path": "a.pt", "n_configs": 3, "n_snapshots": 6000,
            "configs": [],
        },
        {
            "family": "xxz", "basis": "Z", "seed": 456,
            "path": "b.pt", "n_configs": 7, "n_snapshots": 14000,
            "configs": [],
        },
    ]
    manifest_path = tmp_path / "training_manifest.json"
    update_training_manifest(manifest_path, entries)

    assert manifest_path.exists()
    import json
    loaded = json.loads(manifest_path.read_text())
    assert loaded["experiment"] == "EXP-02"
    assert loaded["master_seed"] == MASTER_SEED
    assert len(loaded["training_entries"]) == 2
    assert loaded["training_entries"][0]["family"] == "tfim"
    assert loaded["training_entries"][1]["family"] == "xxz"
