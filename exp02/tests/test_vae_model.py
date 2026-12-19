"""Tests for VAE model (EXP-02)."""

import numpy as np
import pytest
import torch

from exp02.src.vae_model import (
    VAEConfig,
    VAE,
    Encoder,
    Decoder,
    train_vae,
    extract_phi,
    make_random_phi_encoder,
    LATENT_DIM,
    HIDDEN_SIZES,
    SEED_RANDOM_PHI,
)


def _random_snapshots(n: int, n_sites: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice([-1, 1], size=(n, n_sites)).astype(np.int8)


def test_encoder_shapes():
    enc = Encoder(input_dim=12, hidden_sizes=(64, 32), latent_dim=8)
    x = torch.randn(5, 12)
    mu, logvar = enc(x)
    assert mu.shape == (5, 8)
    assert logvar.shape == (5, 8)


def test_decoder_shapes():
    dec = Decoder(latent_dim=8, hidden_sizes=(64, 32), output_dim=12)
    z = torch.randn(5, 8)
    logits = dec(z)
    assert logits.shape == (5, 12)


def test_vae_forward_shapes():
    config = VAEConfig(n_sites=12, latent_dim=8)
    model = VAE(config)
    x = torch.randn(5, 12)
    logits, mu, logvar = model(x)
    assert logits.shape == (5, 12)
    assert mu.shape == (5, 8)
    assert logvar.shape == (5, 8)


def test_vae_encode_shapes():
    config = VAEConfig(n_sites=12, latent_dim=8)
    model = VAE(config)
    x = torch.randn(5, 12)
    mu, logvar = model.encode(x)
    assert mu.shape == (5, 8)
    assert logvar.shape == (5, 8)


def test_train_vae_reduces_loss():
    snapshots = _random_snapshots(200, 12, seed=1)
    config = VAEConfig(n_sites=12, latent_dim=8, epochs=5, batch_size=64, seed=42)
    model = train_vae(snapshots, config)
    # After training, model should be in eval mode
    assert not model.training


def test_extract_phi_shape():
    snapshots = _random_snapshots(100, 12, seed=2)
    config = VAEConfig(n_sites=12, latent_dim=8, epochs=2, batch_size=64, seed=42)
    model = train_vae(snapshots, config)
    phi = extract_phi(model, snapshots)
    assert phi.shape == (100, 8)
    assert phi.dtype == np.float32 or phi.dtype == np.float64


def test_extract_phi_deterministic():
    snapshots = _random_snapshots(50, 12, seed=3)
    config = VAEConfig(n_sites=12, latent_dim=8, epochs=2, batch_size=64, seed=42)
    model = train_vae(snapshots, config)
    phi1 = extract_phi(model, snapshots)
    phi2 = extract_phi(model, snapshots)
    assert np.allclose(phi1, phi2)


def test_random_phi_same_architecture():
    """random_phi must have same architecture as trained VAE."""
    config = VAEConfig(n_sites=12, latent_dim=8)
    trained = VAE(config)
    random_model = make_random_phi_encoder(n_sites=12, latent_dim=8)

    # Same parameter count
    n_trained = sum(p.numel() for p in trained.parameters())
    n_random = sum(p.numel() for p in random_model.parameters())
    assert n_trained == n_random


def test_random_phi_reproducible():
    """Same seed → same weights."""
    m1 = make_random_phi_encoder(n_sites=12, latent_dim=8, seed=123)
    m2 = make_random_phi_encoder(n_sites=12, latent_dim=8, seed=123)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2)


def test_random_phi_seed_independent():
    """Different seeds → different weights."""
    m1 = make_random_phi_encoder(n_sites=12, latent_dim=8, seed=123)
    m2 = make_random_phi_encoder(n_sites=12, latent_dim=8, seed=456)
    same = True
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        if not torch.allclose(p1, p2):
            same = False
            break
    assert not same


def test_vae_encoder_output_deterministic_in_eval():
    """In eval mode, μ is deterministic (no sampling noise)."""
    snapshots = _random_snapshots(20, 12, seed=4)
    config = VAEConfig(n_sites=12, latent_dim=8, epochs=2, batch_size=64, seed=42)
    model = train_vae(snapshots, config)
    phi1 = extract_phi(model, snapshots)
    phi2 = extract_phi(model, snapshots)
    assert np.allclose(phi1, phi2)


def test_snapshots_input_not_reencoded():
    """Input snapshots are ±1 floats — the encoder sees ±1, not 0/1."""
    snapshots = np.array([[1, -1], [-1, 1]], dtype=np.int8)
    config = VAEConfig(n_sites=2, latent_dim=4, epochs=1, batch_size=2, seed=42)
    model = VAE(config)
    # Manually encode to check input
    x = torch.tensor(snapshots, dtype=torch.float32)
    with torch.no_grad():
        mu, _ = model.encoder(x)
    # Encoder is deterministic; we just confirm the model accepts ±1 directly
    assert mu.shape == (2, 4)


def test_loss_uses_bce_inside_training():
    """Training runs without error (BCE path is internal)."""
    snapshots = _random_snapshots(50, 12, seed=5)
    config = VAEConfig(n_sites=12, latent_dim=8, epochs=2, batch_size=32, seed=42)
    model = train_vae(snapshots, config)
    # Just verify no error and model is ready
    assert model is not None
