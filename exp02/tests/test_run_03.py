"""Tests for run_03 — extract φ (EXP-02)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from exp02.src.run_03_extract_phi import (
    BASES,
    N_SITES,
    SHOTS_PER_CONFIG_BASIS,
    ALL_TFIM_CONFIGS,
    ALL_XXZ_CONFIGS,
    config_id,
    load_vae_for_cell,
    load_maf2_ref,
    extract_phi_all_bases,
    save_phi_file,
    update_phi_manifest,
)


def test_constants():
    assert set(BASES) == {"Z", "X", "Y", "rot"}
    assert N_SITES == 12
    assert SHOTS_PER_CONFIG_BASIS == 2000
    assert len(ALL_TFIM_CONFIGS) == 5
    assert len(ALL_XXZ_CONFIGS) == 11


def test_config_id_format():
    assert config_id("tfim", 0.5) == "tfim_0.50"
    assert config_id("xxz", 1.25) == "xxz_1.25"


def test_load_vae_for_cell_z_tfim():
    """Load a trained VAE (Z_tfim) from .pt — no retraining."""
    vae = load_vae_for_cell("Z", "tfim", Path("exp02/artifacts/vae_phi"))
    assert vae is not None
    # Encoder must be in eval mode
    assert not vae.encoder.training


def test_load_vae_missing_raises():
    """Missing .pt file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_vae_for_cell("nonexistent", "tfim", Path("exp02/artifacts/vae_phi"))


def test_load_maf2_ref():
    """load_maf2_ref loads all 16 configs."""
    refs = load_maf2_ref(Path("exp01/data/raw_ref"))
    assert len(refs) == 16
    assert "tfim_0.50" in refs
    assert "xxz_2.50" in refs
    # Check maf2_ref values
    assert refs["tfim_0.50"]["maf2_ref"] == pytest.approx(0.005241520038232406)
    assert refs["xxz_2.50"]["maf2_ref"] == pytest.approx(0.7327696166384402)


def test_extract_phi_all_bases_shape():
    """extract_phi_all_bases returns 4 φ matrices of shape (2000, 8)."""
    vae = load_vae_for_cell("Z", "tfim", Path("exp02/artifacts/vae_phi"))
    phi_dict = extract_phi_all_bases(
        vae,
        Path("exp02/data/snapshots"),
        "Z", "tfim", "tfim_0.50",
    )
    assert set(phi_dict.keys()) == {"Z", "X", "Y", "rot"}
    for b_te in BASES:
        assert phi_dict[b_te].shape == (2000, 8)
        assert phi_dict[b_te].dtype == np.float32


def test_extract_phi_deterministic():
    """Same VAE + same snapshots → same φ."""
    vae = load_vae_for_cell("Z", "tfim", Path("exp02/artifacts/vae_phi"))
    p1 = extract_phi_all_bases(vae, Path("exp02/data/snapshots"), "Z", "tfim", "tfim_0.50")
    p2 = extract_phi_all_bases(vae, Path("exp02/data/snapshots"), "Z", "tfim", "tfim_0.50")
    for b_te in BASES:
        assert np.array_equal(p1[b_te], p2[b_te])


def test_extract_phi_no_training_updates():
    """Encoder weights must not change after extraction."""
    vae = load_vae_for_cell("Z", "tfim", Path("exp02/artifacts/vae_phi"))
    weights_before = [p.clone() for p in vae.encoder.parameters()]
    _ = extract_phi_all_bases(vae, Path("exp02/data/snapshots"), "Z", "tfim", "tfim_0.50")
    for wb, wa in zip(weights_before, vae.encoder.parameters()):
        assert torch.equal(wb, wa), "Encoder weights changed during extraction!"


def test_save_phi_file(tmp_path):
    """save_phi_file produces a .npz with expected keys."""
    vae = load_vae_for_cell("Z", "tfim", Path("exp02/artifacts/vae_phi"))
    phi_dict = extract_phi_all_bases(vae, Path("exp02/data/snapshots"), "Z", "tfim", "tfim_0.50")
    output = tmp_path / "Z" / "tfim" / "tfim_0.50.npz"
    save_phi_file(phi_dict, "Z", "tfim", "tfim_0.50", 12345, output)
    assert output.exists()

    d = np.load(output, allow_pickle=True)
    assert "phi_Z" in d
    assert "phi_X" in d
    assert "phi_Y" in d
    assert "phi_rot" in d
    assert d["phi_Z"].shape == (2000, 8)
    assert str(d["b_tr"]) == "Z"
    assert str(d["family"]) == "tfim"
    assert str(d["config_id"]) == "tfim_0.50"
    assert int(d["seed"]) == 12345
    assert int(d["n_snapshots"]) == 2000
    assert int(d["latent_dim"]) == 8
    assert str(d["source_vae"]) == "Z_tfim.pt"


def test_update_phi_manifest(tmp_path):
    """update_phi_manifest writes valid JSON."""
    entries = [
        {"b_tr": "Z", "family": "tfim", "config_id": "tfim_0.50",
         "seed": 123, "path": "a.npz", "n_snapshots": 2000,
         "latent_dim": 8, "source_vae": "Z_tfim.pt"},
    ]
    manifest_path = tmp_path / "phi_manifest.json"
    update_phi_manifest(manifest_path, entries)
    assert manifest_path.exists()
    import json
    loaded = json.loads(manifest_path.read_text())
    assert loaded["experiment"] == "EXP-02"
    assert loaded["n_entries"] == 1
    assert loaded["entries"][0]["b_tr"] == "Z"


def test_tfim_total_files():
    """All TFIM configs: 4 bases × 5 configs = 20 files."""
    assert len(ALL_TFIM_CONFIGS) == 5
    assert 5 * 4 == 20


def test_xxz_total_files():
    """All XXZ configs: 4 bases × 11 configs = 44 files."""
    assert len(ALL_XXZ_CONFIGS) == 11
    assert 11 * 4 == 44


def test_total_phi_files():
    """Total φ files: TFIM (20) + XXZ (44) = 64 files."""
    n_tfim = len(ALL_TFIM_CONFIGS) * 4
    n_xxz = len(ALL_XXZ_CONFIGS) * 4
    total = n_tfim + n_xxz
    assert total == 64, f"Expected 64 files, got {total}"
    # Each file has 4 φ matrices
    n_phi_matrices = total * 4
    assert n_phi_matrices == 256
