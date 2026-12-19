"""Bootstrap module for EXP-02 (Option B).

Frozen decisions (from splits_table_v0.4.md):
- B = 5000
- Resampling unit: (config, test_basis)
- Pairing: shared indices across training_basis (within (config, test_basis))
- CI method: two-sided percentile, [2.5%, 97.5%] (alpha = 0.05)
- CI type: conditional measurement-sampling

Methodology:
- Bootstrap resamples snapshots within each (config, test_basis) dataset.
- The same resampled indices are applied to every training_basis cell
  that reuses that dataset.
- The encoder (VAE) is FROZEN — no VAE retraining.
- The Ridge probe is FROZEN — no Ridge retraining.
- The bootstrap gives conditional measurement-sampling CIs, not overall
  model uncertainty CIs.

This module does NOT retrain VAE or Ridge.
"""

import numpy as np

from exp02.src.mse_probe import compute_mse

__all__ = [
    "B_DEFAULT",
    "ALPHA_DEFAULT",
    "bootstrap_indices",
    "bootstrap_tau_for_dataset",
    "bootstrap_tau_test",
    "percentile_ci",
]

B_DEFAULT = 5000
ALPHA_DEFAULT = 0.05

# Explicit, deterministic seed offsets per intervention basis.
# NOT using hash(b) — hash() of strings is not stable across
# Python sessions/versions (PYTHONHASHSEED).
BASIS_SEED_OFFSET = {
    "X": 1000,
    "Y": 2000,
    "rot": 3000,
}


def bootstrap_indices(
    n_snapshots: int,
    B: int = B_DEFAULT,
    seed: int | None = None,
) -> np.ndarray:
    """Generate bootstrap indices for a (config, test_basis) dataset.

    Parameters
    ----------
    n_snapshots : int
        Number of snapshots (S) in the dataset.
    B : int
        Number of bootstrap replicates.
    seed : int or None
        Seed for the random generator.

    Returns
    -------
    np.ndarray
        int array of shape (B, S), each row is a resample with replacement.
    """
    if n_snapshots <= 0:
        raise ValueError(f"n_snapshots must be > 0, got {n_snapshots}")
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_snapshots, size=(B, n_snapshots))


def percentile_ci(
    distribution: np.ndarray,
    alpha: float = ALPHA_DEFAULT,
) -> tuple[float, float]:
    """Two-sided percentile CI.

    Parameters
    ----------
    distribution : np.ndarray
        Bootstrap distribution (B,).
    alpha : float
        Significance level. Default 0.05 → 95% CI.

    Returns
    -------
    (lower, upper) : tuple[float, float]
        Percentile CI at [alpha/2, 1-alpha/2].
    """
    dist = np.asarray(distribution, dtype=np.float64)
    if dist.ndim != 1:
        raise ValueError(f"distribution must be 1D, got shape {dist.shape}")
    if dist.size == 0:
        raise ValueError("distribution must be non-empty")
    lo = np.percentile(dist, alpha / 2 * 100)
    hi = np.percentile(dist, (1 - alpha / 2) * 100)
    return float(lo), float(hi)


def _resample_snapshots(snapshots: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Resample snapshots by indices (one replicate)."""
    return snapshots[indices]


def bootstrap_tau_for_dataset(
    snapshots_ref: np.ndarray,
    snapshots_intervention: np.ndarray,
    extract_phi,
    probe_ref,
    probe_intervention,
    y_ref: float,
    y_intervention: float,
    indices: np.ndarray,
) -> np.ndarray:
    """Bootstrap τ for a single comparison on a shared (config, test_basis) dataset.

    The same `indices` are applied to both ref and intervention snapshots,
    and to all training_basis cells that reuse this dataset.

    Parameters
    ----------
    snapshots_ref : np.ndarray
        Snapshots for the reference cell (Z, Z), shape (S, n_sites).
    snapshots_intervention : np.ndarray
        Snapshots for the intervention cell (Z, b), shape (S, n_sites).
    extract_phi : callable
        Function that maps snapshots → φ (via FROZEN encoder).
        Signature: extract_phi(snapshots) -> np.ndarray of shape (n, d).
    probe_ref : callable
        FROZEN Ridge probe for the reference cell.
        Signature: probe_ref(phi) -> np.ndarray of shape (n,).
    probe_intervention : callable
        FROZEN Ridge probe for the intervention cell.
    y_ref : float
        Reference target value (M_AF² from ED) for this configuration.
    y_intervention : float
        Target value for the intervention cell (same configuration).
    indices : np.ndarray
        Bootstrap indices (B, S), from bootstrap_indices().

    Returns
    -------
    np.ndarray
        τ distribution of shape (B,).
    """
    if indices.ndim != 2:
        raise ValueError(f"indices must be 2D, got shape {indices.shape}")
    B = indices.shape[0]
    S = indices.shape[1]

    # Validate snapshots_ref
    if snapshots_ref.ndim != 2:
        raise ValueError(
            f"snapshots_ref must be 2D, got shape {snapshots_ref.shape}"
        )
    if snapshots_ref.shape[0] != S:
        raise ValueError(
            f"snapshots_ref has {snapshots_ref.shape[0]} rows; "
            f"indices expects {S}"
        )

    # Validate snapshots_intervention — must match snapshots_ref
    if snapshots_intervention.ndim != 2:
        raise ValueError(
            f"snapshots_intervention must be 2D, "
            f"got shape {snapshots_intervention.shape}"
        )
    if snapshots_intervention.shape[0] != S:
        raise ValueError(
            f"snapshots_intervention has {snapshots_intervention.shape[0]} rows; "
            f"expected {S} (same as snapshots_ref)"
        )

    # Validate indices are within [0, S)
    if indices.size > 0:
        idx_min = int(indices.min())
        idx_max = int(indices.max())
        if idx_min < 0:
            raise ValueError(
                f"indices contains negative values: min={idx_min}"
            )
        if idx_max >= S:
            raise ValueError(
                f"indices contains out-of-range values: max={idx_max}, "
                f"but S={S}"
            )

    tau_dist = np.empty(B, dtype=np.float64)

    for b in range(B):
        idx = indices[b]
        sn_ref = _resample_snapshots(snapshots_ref, idx)
        sn_int = _resample_snapshots(snapshots_intervention, idx)

        phi_ref = extract_phi(sn_ref)
        phi_int = extract_phi(sn_int)

        pred_ref = probe_ref(phi_ref)
        pred_int = probe_intervention(phi_int)

        mse_ref = compute_mse(y_ref, pred_ref)
        mse_int = compute_mse(y_intervention, pred_int)

        tau_dist[b] = mse_ref - mse_int

    return tau_dist


def bootstrap_tau_test(
    snapshots_by_cell: dict,
    extract_phi,
    probe_by_cell: dict,
    y_by_config: dict,
    config_id,
    bases: tuple = ("Z", "X", "Y", "rot"),
    B: int = B_DEFAULT,
    seed: int | None = None,
    alpha: float = ALPHA_DEFAULT,
) -> dict:
    """Bootstrap τ_test for all intervention bases against Z.

    Parameters
    ----------
    snapshots_by_cell : dict
        Nested dict: snapshots_by_cell[config_id][(b_tr, b_te)] = snapshots
        (shape (S, n_sites)). Only (Z, Z) and (Z, b) are needed for τ_test.
    extract_phi : callable
        FROZEN encoder.
    probe_by_cell : dict
        Nested dict: probe_by_cell[config_id][(b_tr, b_te)] = frozen probe
        (callable).
    y_by_config : dict
        {config_id: y_m} — target value (M_AF² from ED).
    config_id : the held-out config id.
    bases : tuple
        Basis names. Reference is "Z".
    B : int
        Bootstrap replicates.
    seed : int or None
        Seed for bootstrap indices.
    alpha : float
        CI level. Default 0.05 → 95%.

    Returns
    -------
    dict
        {b: {"tau": float, "ci_low": float, "ci_high": float,
             "distribution": np.ndarray}} for b in {X, Y, rot}.

    Notes
    -----
    - Same bootstrap indices are used across all training_basis cells
      that share the (config, test_basis) dataset.
    - Here, for τ_test, the reference cell is (Z, Z) and the intervention
      cell is (Z, b). The snapshots for (Z, Z) and (Z, b) are different
      datasets (different test bases), so different indices are used for
      each — but the indices for (Z, Z) are shared across all cells
      that reuse (config, test_basis=Z).
    """
    ref_basis = "Z"
    intervention_bases = [b for b in bases if b != ref_basis]
    y_m = y_by_config[config_id]

    # Bootstrap indices for (Z, Z) dataset — shared across all cells that
    # reuse (config, test_basis=Z)
    sn_zz = snapshots_by_cell[config_id][(ref_basis, ref_basis)]
    idx_zz = bootstrap_indices(sn_zz.shape[0], B=B, seed=seed)

    results: dict = {}

    for b in intervention_bases:
        # Bootstrap indices for (Z, b) dataset — new seed for each basis
        sn_zb = snapshots_by_cell[config_id][(ref_basis, b)]
        if seed is None:
            idx_zb = bootstrap_indices(sn_zb.shape[0], B=B, seed=None)
        else:
            offset = BASIS_SEED_OFFSET.get(b)
            if offset is None:
                raise ValueError(
                    f"No seed offset defined for basis {b!r}; "
                    f"add it to BASIS_SEED_OFFSET"
                )
            idx_zb = bootstrap_indices(
                sn_zb.shape[0], B=B, seed=seed + offset
            )

        tau_dist = np.empty(B, dtype=np.float64)

        for i in range(B):
            # Resample ref cell
            sn_ref_i = _resample_snapshots(sn_zz, idx_zz[i])
            phi_ref_i = extract_phi(sn_ref_i)
            pred_ref_i = probe_by_cell[config_id][(ref_basis, ref_basis)](phi_ref_i)
            mse_ref_i = compute_mse(y_m, pred_ref_i)

            # Resample intervention cell
            sn_int_i = _resample_snapshots(sn_zb, idx_zb[i])
            phi_int_i = extract_phi(sn_int_i)
            pred_int_i = probe_by_cell[config_id][(ref_basis, b)](phi_int_i)
            mse_int_i = compute_mse(y_m, pred_int_i)

            tau_dist[i] = mse_ref_i - mse_int_i

        lo, hi = percentile_ci(tau_dist, alpha=alpha)
        results[b] = {
            "tau": float(np.mean(tau_dist)),
            "ci_low": lo,
            "ci_high": hi,
            "distribution": tau_dist,
        }

    return results
