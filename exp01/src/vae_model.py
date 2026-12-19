"""
PyTorch VAE for EXP-01 representation φ.

Responsibilities (STRICT):
    - Define VAE encoder and decoder as torch.nn.Module.
    - Provide functions to train φ on TFIM train snapshots.
    - Provide select_latent_dim() using TFIM val reconstruction only.
    - Provide build_random_phi() matching encoder architecture + param count.
    - Provide encode() to extract φ(s) from snapshots.
    - Provide save/load weights via torch.save/load.

NON-responsibilities:
    - Loading snapshots (that is snapshots_reader.py).
    - Linear probe (that is linear_probe.py).
    - Any access to maf2_ref_selected or maf2_shot_est.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------

class VAEModelError(SystemExit):
    """Any VAE contract violation. Exit != 0 by construction."""


# ---------------------------------------------------------------------------
# Architecture constants (can be overridden by kwargs but defaults are frozen)
# ---------------------------------------------------------------------------

DEFAULT_HIDDEN_1 = 64
DEFAULT_HIDDEN_2 = 32
DEFAULT_EPOCHS = 200
DEFAULT_LR = 1e-3
DEFAULT_BATCH_SIZE = 128


# ---------------------------------------------------------------------------
# Encoder — φ
# ---------------------------------------------------------------------------

class VAEEncoder(nn.Module):
    """
    Encoder: shots (flattened to [B, N]) → latent (μ, logσ²) with dim d each.

    Architecture:
        Linear(N, hidden_1) → ReLU
        Linear(hidden_1, hidden_2) → ReLU
        Linear(hidden_2, 2*d) → split into (μ, logσ²)
    """

    def __init__(
        self,
        n_sites: int,
        latent_dim: int,
        hidden_1: int = DEFAULT_HIDDEN_1,
        hidden_2: int = DEFAULT_HIDDEN_2,
    ) -> None:
        super().__init__()
        if latent_dim <= 0:
            raise VAEModelError(f"latent_dim must be positive; got {latent_dim}")
        if n_sites <= 0:
            raise VAEModelError(f"n_sites must be positive; got {n_sites}")
        self.n_sites = n_sites
        self.latent_dim = latent_dim
        self.fc1 = nn.Linear(n_sites, hidden_1)
        self.fc2 = nn.Linear(hidden_1, hidden_2)
        self.fc_mu = nn.Linear(hidden_2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_2, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class VAEDecoder(nn.Module):
    """
    Decoder: latent z (dim d) → reconstructed shots (flattened, dim N).

    Architecture (mirror of encoder):
        Linear(d, hidden_2) → ReLU
        Linear(hidden_2, hidden_1) → ReLU
        Linear(hidden_1, N) → output
    """

    def __init__(
        self,
        n_sites: int,
        latent_dim: int,
        hidden_1: int = DEFAULT_HIDDEN_1,
        hidden_2: int = DEFAULT_HIDDEN_2,
    ) -> None:
        super().__init__()
        self.n_sites = n_sites
        self.latent_dim = latent_dim
        self.fc1 = nn.Linear(latent_dim, hidden_2)
        self.fc2 = nn.Linear(hidden_2, hidden_1)
        self.fc_out = nn.Linear(hidden_1, n_sites)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(z))
        h = F.relu(self.fc2(h))
        return self.fc_out(h)


# ---------------------------------------------------------------------------
# Combined VAE
# ---------------------------------------------------------------------------

class VAE(nn.Module):
    """Encoder + decoder combined."""

    def __init__(
        self,
        n_sites: int,
        latent_dim: int,
        hidden_1: int = DEFAULT_HIDDEN_1,
        hidden_2: int = DEFAULT_HIDDEN_2,
    ) -> None:
        super().__init__()
        self.encoder = VAEEncoder(n_sites, latent_dim, hidden_1, hidden_2)
        self.decoder = VAEDecoder(n_sites, latent_dim, hidden_1, hidden_2)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = reparameterize(mu, logvar)
        x_hat = self.decoder(z)
        return x_hat, mu, logvar


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Reparameterization trick: z = μ + σ * ε."""
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def vae_loss(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute VAE loss = reconstruction + KL.

    reconstruction: MSE over shots (treated as continuous targets).
    KL: -0.5 * Σ(1 + logvar - μ² - exp(logvar)).

    Returns (total, recon, kl).
    """
    recon = F.mse_loss(x_hat, x, reduction="mean")
    kl = -0.5 * torch.mean(
        1 + logvar - mu.pow(2) - logvar.exp()
    )
    return recon + kl, recon, kl


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def count_parameters(module: nn.Module) -> int:
    """
    Total number of parameters in a module (trainable AND frozen).

    This is an architectural measure, not a training measure.
    Used for B07 (Random-φ matches encoder param count) — random_phi
    is frozen (requires_grad=False), but its architecture must match
    the encoder, so we count all parameters regardless of requires_grad.
    """
    return sum(p.numel() for p in module.parameters())


def shots_to_tensor(shots: np.ndarray) -> torch.Tensor:
    """Convert np.int8 shots [M, N] to torch.float32 tensor [M, N]."""
    if shots.dtype != np.int8:
        raise VAEModelError(f"shots must be int8; got {shots.dtype}")
    if shots.ndim != 2:
        raise VAEModelError(f"shots must be 2D; got shape {shots.shape}")
    return torch.from_numpy(shots.astype(np.float32))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class VAETrainConfig:
    latent_dim: int
    epochs: int = DEFAULT_EPOCHS
    lr: float = DEFAULT_LR
    batch_size: int = DEFAULT_BATCH_SIZE
    seed: int = 0


def train_vae(
    train_shots: np.ndarray,
    val_shots: np.ndarray | None,
    config: VAETrainConfig,
    verbose: bool = False,
) -> tuple[VAE, dict[str, Any]]:
    """
    Train a VAE on TFIM train_shots.

    Parameters:
        train_shots: np.int8 array [M_train, N].
        val_shots: optional np.int8 array [M_val, N] for validation tracking.
                   Validation is used for convergence monitoring only.
        config: VAETrainConfig.

    Returns:
        (vae, history) where history contains per-epoch train/val loss.

    Note: This function does NOT select latent_dim; see select_latent_dim().
    """
    if train_shots.ndim != 2:
        raise VAEModelError(
            f"train_shots must be 2D; got shape {train_shots.shape}"
        )
    n_sites = int(train_shots.shape[1])
    torch.manual_seed(config.seed)

    vae = VAE(n_sites, config.latent_dim)
    optimizer = torch.optim.Adam(vae.parameters(), lr=config.lr)

    x_train = shots_to_tensor(train_shots)
    x_val = shots_to_tensor(val_shots) if val_shots is not None else None

    n_train = x_train.shape[0]
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    vae.train()
    for epoch in range(config.epochs):
        # Shuffle
        perm = torch.randperm(n_train)
        x_shuffled = x_train[perm]

        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_train, config.batch_size):
            batch = x_shuffled[start : start + config.batch_size]
            optimizer.zero_grad()
            x_hat, mu, logvar = vae(batch)
            loss, _, _ = vae_loss(batch, x_hat, mu, logvar)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        train_loss = epoch_loss / max(n_batches, 1)
        history["train_loss"].append(train_loss)

        if x_val is not None:
            vae.eval()
            with torch.no_grad():
                x_hat, mu, logvar = vae(x_val)
                vloss, _, _ = vae_loss(x_val, x_hat, mu, logvar)
                history["val_loss"].append(vloss.item())
            vae.train()

        if verbose and (epoch + 1) % 50 == 0:
            msg = f"epoch {epoch+1}: train={train_loss:.6f}"
            if history["val_loss"]:
                msg += f" val={history['val_loss'][-1]:.6f}"
            print(msg)

    vae.eval()
    return vae, {"history": history}


# ---------------------------------------------------------------------------
# Latent dim selection (TFIM val only)
# ---------------------------------------------------------------------------

def select_latent_dim(
    train_shots: np.ndarray,
    val_shots: np.ndarray,
    candidates: list[int],
    seed: int = 0,
    epochs: int = DEFAULT_EPOCHS,
) -> tuple[int, dict[int, dict[str, Any]]]:
    """
    Train a VAE for each candidate latent_dim on train_shots and select
    the best based on validation reconstruction loss (val_shots only).

    NEVER uses any XXZ data — this selection is TFIM-only by design.

    Returns:
        (best_latent_dim, results_by_dim) where results_by_dim maps
        latent_dim -> {"val_recon_loss": float, "train_loss_curve": [...], ...}.
    """
    if not candidates:
        raise VAEModelError("candidates must be non-empty")
    if val_shots is None or val_shots.shape[0] == 0:
        raise VAEModelError(
            "val_shots must be non-empty for latent_dim selection"
        )

    results: dict[int, dict[str, Any]] = {}
    best_dim = None
    best_val = float("inf")

    for d in candidates:
        cfg = VAETrainConfig(latent_dim=d, epochs=epochs, seed=seed)
        vae, hist = train_vae(train_shots, val_shots, cfg, verbose=False)

        # Final validation reconstruction loss (MSE only)
        vae.eval()
        with torch.no_grad():
            x_val = shots_to_tensor(val_shots)
            x_hat, mu, logvar = vae(x_val)
            val_recon = F.mse_loss(x_hat, x_val, reduction="mean").item()

        results[d] = {
            "val_recon_loss": float(val_recon),
            "final_train_loss": float(hist["history"]["train_loss"][-1]),
            "final_val_loss": float(hist["history"]["val_loss"][-1]),
            "n_params": count_parameters(vae),
        }
        if val_recon < best_val:
            best_val = val_recon
            best_dim = d

    if best_dim is None:
        raise VAEModelError("No candidate produced a valid selection")

    return best_dim, results


# ---------------------------------------------------------------------------
# Random-φ (matched encoder)
# ---------------------------------------------------------------------------

def build_random_phi(
    encoder_template: VAEEncoder,
    seed: int = 0,
) -> VAEEncoder:
    """
    Build a random encoder with the SAME ARCHITECTURE and PARAM COUNT as
    `encoder_template`, initialized with random weights (not trained).

    The result:
        - Same layer types and dimensions as the template.
        - Same total parameter count.
        - Fresh random weights (unrelated to template's trained weights).
        - Frozen (requires_grad=False).

    This is the reference for the Random-φ baseline (B07).
    """
    torch.manual_seed(seed)
    random_phi = VAEEncoder(
        n_sites=encoder_template.n_sites,
        latent_dim=encoder_template.latent_dim,
        hidden_1=encoder_template.fc1.out_features,
        hidden_2=encoder_template.fc2.out_features,
    )
    for p in random_phi.parameters():
        p.requires_grad = False
    random_phi.eval()
    return random_phi


def verify_random_phi_matches_encoder(
    encoder: VAEEncoder,
    random_phi: VAEEncoder,
) -> dict[str, Any]:
    """
    Verify that random_phi matches encoder architecture and param count.

    Returns a dict with keys: param_count_match, architecture_match, details.
    Raises VAEModelError if any mismatch.
    """
    # Check architecture FIRST (more informative error messages)
    if encoder.n_sites != random_phi.n_sites:
        raise VAEModelError(
            f"n_sites mismatch: encoder={encoder.n_sites}, "
            f"random_phi={random_phi.n_sites}"
        )
    if encoder.latent_dim != random_phi.latent_dim:
        raise VAEModelError(
            f"latent_dim mismatch: encoder={encoder.latent_dim}, "
            f"random_phi={random_phi.latent_dim}"
        )
    if encoder.fc1.out_features != random_phi.fc1.out_features:
        raise VAEModelError(
            f"fc1 hidden dim mismatch: encoder={encoder.fc1.out_features}, "
            f"random_phi={random_phi.fc1.out_features}"
        )
    if encoder.fc2.out_features != random_phi.fc2.out_features:
        raise VAEModelError(
            f"fc2 hidden dim mismatch: encoder={encoder.fc2.out_features}, "
            f"random_phi={random_phi.fc2.out_features}"
        )

    # Check param count (after architecture)
    enc_params = count_parameters(encoder)
    rand_params = count_parameters(random_phi)
    if enc_params != rand_params:
        raise VAEModelError(
            f"Random-φ param count mismatch: encoder={enc_params}, "
            f"random_phi={rand_params}"
        )

    return {
        "param_count_match": True,
        "architecture_match": True,
        "param_count": enc_params,
        "n_sites": encoder.n_sites,
        "latent_dim": encoder.latent_dim,
    }


# ---------------------------------------------------------------------------
# Encoding: extract φ(s)
# ---------------------------------------------------------------------------

def encode(
    encoder: VAEEncoder,
    shots: np.ndarray,
) -> np.ndarray:
    """
    Encode shots into latent representations φ(s) = μ (mean of q(z|x)).

    Returns np.float32 array [M, d].
    """
    encoder.eval()
    with torch.no_grad():
        x = shots_to_tensor(shots)
        mu, _ = encoder(x)
        return mu.numpy()


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

def save_vae(vae: VAE, path: Path) -> None:
    """Save VAE weights (encoder + decoder) to a .pt file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "n_sites": vae.encoder.n_sites,
            "latent_dim": vae.encoder.latent_dim,
            "hidden_1": vae.encoder.fc1.out_features,
            "hidden_2": vae.encoder.fc2.out_features,
            "encoder_state": vae.encoder.state_dict(),
            "decoder_state": vae.decoder.state_dict(),
        },
        path,
    )


def load_vae(path: Path) -> VAE:
    """Load a VAE from a .pt file."""
    if not path.exists():
        raise VAEModelError(f"VAE weights file missing: {path}")
    ckpt = torch.load(path, weights_only=False)
    vae = VAE(
        n_sites=ckpt["n_sites"],
        latent_dim=ckpt["latent_dim"],
        hidden_1=ckpt["hidden_1"],
        hidden_2=ckpt["hidden_2"],
    )
    vae.encoder.load_state_dict(ckpt["encoder_state"])
    vae.decoder.load_state_dict(ckpt["decoder_state"])
    vae.eval()
    return vae


def save_encoder(encoder: VAEEncoder, path: Path) -> None:
    """Save a standalone encoder (e.g. random_phi) to a .pt file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "n_sites": encoder.n_sites,
            "latent_dim": encoder.latent_dim,
            "hidden_1": encoder.fc1.out_features,
            "hidden_2": encoder.fc2.out_features,
            "state": encoder.state_dict(),
        },
        path,
    )


def load_encoder(path: Path) -> VAEEncoder:
    """Load a standalone encoder from a .pt file."""
    if not path.exists():
        raise VAEModelError(f"Encoder weights file missing: {path}")
    ckpt = torch.load(path, weights_only=False)
    enc = VAEEncoder(
        n_sites=ckpt["n_sites"],
        latent_dim=ckpt["latent_dim"],
        hidden_1=ckpt["hidden_1"],
        hidden_2=ckpt["hidden_2"],
    )
    enc.load_state_dict(ckpt["state"])
    enc.eval()
    return enc


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

__all__ = [
    "VAEModelError",
    "VAEEncoder",
    "VAEDecoder",
    "VAE",
    "VAETrainConfig",
    "reparameterize",
    "vae_loss",
    "count_parameters",
    "shots_to_tensor",
    "train_vae",
    "select_latent_dim",
    "build_random_phi",
    "verify_random_phi_matches_encoder",
    "encode",
    "save_vae",
    "load_vae",
    "save_encoder",
    "load_encoder",
]
