"""VAE model for EXP-02 (fixed architecture from EXP-01).

Frozen decisions (from exp02_locked.yaml):
- Architecture: 2-layer MLP (64, 32)
- Latent dimension: d = 8
- Optimizer: Adam, lr=1e-3
- Epochs: 50
- Batch size: 128
- Loss: BCE on snapshots (input ±1 → [0,1] for loss only)
- Input: ±1 float to encoder (no re-encoding)
- Save: encoder + decoder during training; encoder-only for φ(s)
- random_phi: independent control, same architecture, no training,
  fixed seed
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "VAEConfig",
    "VAE",
    "Encoder",
    "Decoder",
    "train_vae",
    "extract_phi",
    "make_random_phi_encoder",
]

LATENT_DIM = 8
HIDDEN_SIZES = (64, 32)
N_SITES_DEFAULT = 12
SEED_RANDOM_PHI = 424242


class Encoder(nn.Module):
    """2-layer MLP encoder → (mu, logvar) with latent dimension d."""

    def __init__(self, input_dim: int, hidden_sizes: tuple[int, int], latent_dim: int):
        super().__init__()
        h1, h2 = hidden_sizes
        self.fc1 = nn.Linear(input_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc_mu = nn.Linear(h2, latent_dim)
        self.fc_logvar = nn.Linear(h2, latent_dim)

    def forward(self, x: torch.Tensor):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class Decoder(nn.Module):
    """2-layer MLP decoder → logits over input dim."""

    def __init__(self, latent_dim: int, hidden_sizes: tuple[int, int], output_dim: int):
        super().__init__()
        h1, h2 = hidden_sizes
        self.fc1 = nn.Linear(latent_dim, h2)
        self.fc2 = nn.Linear(h2, h1)
        self.fc_out = nn.Linear(h1, output_dim)

    def forward(self, z: torch.Tensor):
        h = F.relu(self.fc1(z))
        h = F.relu(self.fc2(h))
        logits = self.fc_out(h)
        return logits


class VAEConfig:
    """Configuration for VAE model + training."""

    def __init__(
        self,
        n_sites: int = N_SITES_DEFAULT,
        latent_dim: int = LATENT_DIM,
        hidden_sizes: tuple[int, int] = HIDDEN_SIZES,
        lr: float = 1e-3,
        epochs: int = 50,
        batch_size: int = 128,
        seed: int | None = None,
    ):
        self.n_sites = n_sites
        self.latent_dim = latent_dim
        self.hidden_sizes = hidden_sizes
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed


class VAE(nn.Module):
    """Variational Autoencoder with MLP encoder and decoder."""

    def __init__(self, config: VAEConfig):
        super().__init__()
        self.config = config
        input_dim = config.n_sites
        self.encoder = Encoder(
            input_dim=input_dim,
            hidden_sizes=config.hidden_sizes,
            latent_dim=config.latent_dim,
        )
        self.decoder = Decoder(
            latent_dim=config.latent_dim,
            hidden_sizes=config.hidden_sizes,
            output_dim=input_dim,
        )

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decoder(z)
        return logits, mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def encode(self, x: torch.Tensor):
        return self.encoder(x)


def _snapshots_to_logits_target(snapshots: np.ndarray) -> np.ndarray:
    """Convert ±1 snapshots to [0,1] targets for BCE (loss only)."""
    return (snapshots + 1.0) / 2.0


def train_vae(
    snapshots: np.ndarray,
    config: VAEConfig,
) -> VAE:
    """Train a VAE on ±1 float snapshots.

    Input snapshots are ±1 float (NOT re-encoded). The loss is BCE against
    (snapshots + 1) / 2, computed only inside the loss path.

    Parameters
    ----------
    snapshots : np.ndarray
        int8 or float array, shape (n, n_sites), entries ±1.
    config : VAEConfig

    Returns
    -------
    VAE
        Trained model (encoder + decoder).
    """
    if config.seed is not None:
        torch.manual_seed(config.seed)
        # NumPy legacy RNG (np.random.seed) requires a 32-bit unsigned int.
        # Our derive_seed() returns a 64-bit int (SHA-256 prefix).
        # PyTorch keeps the full 64-bit seed; NumPy uses the low 32 bits.
        np.random.seed(config.seed & 0xFFFFFFFF)

    x = torch.tensor(snapshots, dtype=torch.float32)
    x_target = torch.tensor(_snapshots_to_logits_target(snapshots), dtype=torch.float32)

    model = VAE(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    n = x.shape[0]
    for epoch in range(config.epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, config.batch_size):
            idx = perm[start:start + config.batch_size]
            xb = x[idx]
            yb = x_target[idx]

            logits, mu, logvar = model(xb)
            recon_loss = F.binary_cross_entropy_with_logits(logits, yb, reduction="sum") / xb.size(0)
            kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
            loss = recon_loss + kl

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    return model


def extract_phi(model: VAE, snapshots: np.ndarray) -> np.ndarray:
    """Extract φ(s) = encoder mu from a trained VAE.

    Parameters
    ----------
    model : VAE
        Trained (or random-phi) VAE.
    snapshots : np.ndarray
        ±1 snapshots, shape (n, n_sites).

    Returns
    -------
    np.ndarray
        φ(s) of shape (n, latent_dim).
    """
    model.eval()
    x = torch.tensor(snapshots, dtype=torch.float32)
    with torch.no_grad():
        mu, _ = model.encoder(x)
    return mu.cpu().numpy()


def make_random_phi_encoder(
    n_sites: int = N_SITES_DEFAULT,
    latent_dim: int = LATENT_DIM,
    hidden_sizes: tuple[int, int] = HIDDEN_SIZES,
    seed: int = SEED_RANDOM_PHI,
) -> VAE:
    """Create a random-phi VAE with the same architecture, no training.

    The encoder is initialized with a fixed seed for reproducibility.
    """
    torch.manual_seed(seed)
    config = VAEConfig(n_sites=n_sites, latent_dim=latent_dim,
                       hidden_sizes=hidden_sizes, seed=seed)
    return VAE(config)
