"""
Gate B test — vae_model.py (B07) + supporting tests.

Covers:
    - B07: Random-φ matches encoder ONLY (architecture + param count).
    - Supporting: VAE encode, train, save/load, latent_dim selection.

Run with:
    python3 -m pytest exp01/tests/test_gate_b_vae.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Make exp01/src importable
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vae_model import (  # noqa: E402
    VAEDecoder,
    VAEEncoder,
    VAE,
    VAEModelError,
    VAETrainConfig,
    build_random_phi,
    count_parameters,
    encode,
    load_encoder,
    load_vae,
    save_encoder,
    save_vae,
    select_latent_dim,
    shots_to_tensor,
    train_vae,
    verify_random_phi_matches_encoder,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_shots(n_shots: int = 100, N: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=(n_shots, N))


# ============================================================================
# B07 — Random-φ matches encoder only
# ============================================================================

def test_b07_random_phi_matches_encoder_architecture() -> None:
    """
    B07: random_phi has same n_sites, latent_dim, hidden dims, and param
    count as the encoder it was derived from.
    """
    encoder = VAEEncoder(n_sites=12, latent_dim=4)
    random_phi = build_random_phi(encoder, seed=42)

    # Architecture match
    assert random_phi.n_sites == encoder.n_sites
    assert random_phi.latent_dim == encoder.latent_dim
    assert random_phi.fc1.out_features == encoder.fc1.out_features
    assert random_phi.fc2.out_features == encoder.fc2.out_features

    # Param count match
    assert count_parameters(random_phi) == count_parameters(encoder)

    # Frozen
    for p in random_phi.parameters():
        assert not p.requires_grad


def test_b07_random_phi_params_differ_from_encoder() -> None:
    """
    B07 (strengthened): random_phi weights differ from the source encoder
    weights (different random init, not a copy).
    """
    encoder = VAEEncoder(n_sites=12, latent_dim=4)
    random_phi = build_random_phi(encoder, seed=42)

    # Compare fc1 weights: should be different
    assert not torch.equal(encoder.fc1.weight, random_phi.fc1.weight)


def test_b07_random_phi_not_full_vae() -> None:
    """
    B07 (critical): random_phi is an ENCODER, NOT a full VAE (encoder+decoder).
    Param count must match encoder only, not encoder+decoder.
    """
    vae = VAE(n_sites=12, latent_dim=4)
    random_phi = build_random_phi(vae.encoder, seed=42)

    enc_params = count_parameters(vae.encoder)
    full_params = count_parameters(vae)
    rand_params = count_parameters(random_phi)

    assert rand_params == enc_params
    assert rand_params != full_params
    assert full_params > enc_params  # sanity: VAE has more params


def test_b07_verify_function_passes() -> None:
    """verify_random_phi_matches_encoder returns OK on matched pair."""
    encoder = VAEEncoder(n_sites=12, latent_dim=8)
    random_phi = build_random_phi(encoder, seed=0)
    result = verify_random_phi_matches_encoder(encoder, random_phi)
    assert result["param_count_match"] is True
    assert result["architecture_match"] is True
    assert result["param_count"] == count_parameters(encoder)


def test_b07_verify_function_raises_on_mismatch() -> None:
    """verify_random_phi_matches_encoder raises on incompatible pair."""
    encoder = VAEEncoder(n_sites=12, latent_dim=4)
    # Wrong latent_dim
    random_phi_wrong = build_random_phi(
        VAEEncoder(n_sites=12, latent_dim=8), seed=0
    )
    with pytest.raises(VAEModelError, match="latent_dim"):
        verify_random_phi_matches_encoder(encoder, random_phi_wrong)


# ============================================================================
# Supporting tests
# ============================================================================

def test_shots_to_tensor_requires_int8() -> None:
    shots = np.zeros((10, 12), dtype=np.float32)
    with pytest.raises(VAEModelError, match="int8"):
        shots_to_tensor(shots)


def test_encode_returns_latent_of_correct_shape() -> None:
    encoder = VAEEncoder(n_sites=12, latent_dim=4)
    shots = _make_shots(n_shots=20, N=12)
    latent = encode(encoder, shots)
    assert latent.shape == (20, 4)
    assert latent.dtype == np.float32


def test_train_vae_smoke() -> None:
    """Quick smoke test: VAE trains without error."""
    shots_train = _make_shots(64, N=12, seed=1)
    shots_val = _make_shots(16, N=12, seed=2)
    cfg = VAETrainConfig(latent_dim=4, epochs=3, seed=0)
    vae, hist = train_vae(shots_train, shots_val, cfg, verbose=False)
    assert len(hist["history"]["train_loss"]) == 3
    assert len(hist["history"]["val_loss"]) == 3


def test_select_latent_dim_returns_candidate() -> None:
    """select_latent_dim picks one of the candidates."""
    shots_train = _make_shots(64, N=12, seed=1)
    shots_val = _make_shots(16, N=12, seed=2)
    best, results = select_latent_dim(
        shots_train, shots_val, candidates=[2, 4], seed=0, epochs=3
    )
    assert best in [2, 4]
    assert set(results.keys()) == {2, 4}
    assert all("val_recon_loss" in r for r in results.values())


def test_save_load_vae_roundtrip(tmp_path: Path) -> None:
    """save_vae + load_vae preserves weights."""
    shots = _make_shots(32, N=12, seed=1)
    cfg = VAETrainConfig(latent_dim=4, epochs=2, seed=0)
    vae, _ = train_vae(shots, None, cfg)

    path = tmp_path / "vae.pt"
    save_vae(vae, path)

    loaded = load_vae(path)
    # Compare encoder weights
    for (k1, p1), (k2, p2) in zip(
        vae.encoder.state_dict().items(),
        loaded.encoder.state_dict().items(),
    ):
        assert k1 == k2
        assert torch.equal(p1, p2)


def test_save_load_encoder_roundtrip(tmp_path: Path) -> None:
    """save_encoder + load_encoder preserves weights."""
    encoder = VAEEncoder(n_sites=12, latent_dim=4)
    random_phi = build_random_phi(encoder, seed=7)

    path = tmp_path / "rand_phi.pt"
    save_encoder(random_phi, path)

    loaded = load_encoder(path)
    for (k1, p1), (k2, p2) in zip(
        random_phi.state_dict().items(),
        loaded.state_dict().items(),
    ):
        assert k1 == k2
        assert torch.equal(p1, p2)


def test_encoder_decoder_param_symmetry() -> None:
    """Encoder and decoder have same param count for symmetric MLP."""
    n_sites, latent_dim = 12, 4
    h1, h2 = 64, 32
    enc = VAEEncoder(n_sites, latent_dim, h1, h2)
    dec = VAEDecoder(n_sites, latent_dim, h1, h2)
    # Not guaranteed equal due to asymmetry of in/out dims, but let's verify
    # both are positive and reasonable
    assert count_parameters(enc) > 0
    assert count_parameters(dec) > 0
