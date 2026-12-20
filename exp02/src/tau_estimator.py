"""τ (tau) estimator for EXP-02.

Frozen decisions (from splits_table_v0.4.md):
- τ = MSE(ref) - MSE(intervention)
- Sign convention:
    τ > 0  →  intervention is better (lower MSE than ref)
    τ < 0  →  intervention is worse (higher MSE than ref)
    τ = 0  →  no effect

Estimands (from splits_table_v0.4.md):
- τ_test(S→T, b; m) = MSE_m(Z, Z) - MSE_m(Z, b)          [PRIMARY]
- τ_train(S→T, b; m) = MSE_m(Z, Z) - MSE_m(b, Z)          [secondary]
- τ_aligned(S→T, b; m) = MSE_m(Z, Z) - MSE_m(b, b)        [secondary]
- τ_interaction(S→T, b; m) = MSE_m(b, Z) + MSE_m(Z, b)
                                - MSE_m(Z, Z) - MSE_m(b, b) [secondary]

Multiplicity:
- Bonferroni = 3 per configuration (X, Y, rot vs Z)
- Primary family: H1-B (τ_test, S→T)
- Secondary families: H1-A (τ_train), τ_test(S→S), τ_test(T→T),
  τ_aligned, τ_interaction
- Exploratory: H3 interactions
"""

import numpy as np

__all__ = [
    "tau_test",
    "tau_train",
    "tau_aligned",
    "tau_interaction",
    "tau_summary",
    "PRIMARY_ESTIMAND",
    "SECONDARY_ESTIMANDS",
    "EXPLORATORY_ESTIMANDS",
]

# Frozen classification (from splits_table_v0.4.md)
PRIMARY_ESTIMAND = "tau_test_S_to_T"

SECONDARY_ESTIMANDS = [
    "tau_train_S_to_T",
    "tau_test_S_to_S",
    "tau_test_T_to_T",
    "tau_aligned",
    "tau_interaction",
]
EXPLORATORY_ESTIMANDS = [
    "H3_S_to_T_vs_T_to_T",
    "H3_S_to_S_vs_S_to_T",
    "H3_S_to_S_vs_T_to_T",
]


def tau_test(mse_ref: float, mse_intervention: float) -> float:
    """τ_test = MSE(ref) - MSE(intervention).

    Parameters
    ----------
    mse_ref : float
        MSE of the reference cell (Z, Z).
    mse_intervention : float
        MSE of the intervention cell (Z, b) — changing test basis.

    Returns
    -------
    float
        τ_test. Positive means intervention is better (lower MSE).
    """
    return float(mse_ref - mse_intervention)


def tau_train(mse_ref: float, mse_train: float) -> float:
    """τ_train = MSE(ref) - MSE(b, Z).

    Parameters
    ----------
    mse_ref : float
        MSE of reference cell (Z, Z).
    mse_train : float
        MSE of (b, Z) — changing training basis.

    Returns
    -------
    float
        τ_train.
    """
    return float(mse_ref - mse_train)


def tau_aligned(mse_ref: float, mse_aligned: float) -> float:
    """τ_aligned = MSE(ref) - MSE(b, b).

    Parameters
    ----------
    mse_ref : float
        MSE of reference cell (Z, Z).
    mse_aligned : float
        MSE of (b, b) — changing both training and test bases.

    Returns
    -------
    float
        τ_aligned.
    """
    return float(mse_ref - mse_aligned)


def tau_interaction(
    mse_ref: float,
    mse_train_intervention: float,
    mse_test_intervention: float,
    mse_aligned: float,
) -> float:
    """τ_interaction = MSE(b,Z) + MSE(Z,b) - MSE(Z,Z) - MSE(b,b).

    This is the interaction between training-basis and test-basis
    interventions.

    Parameters
    ----------
    mse_ref : float
        MSE(Z, Z).
    mse_train_intervention : float
        MSE(b, Z).
    mse_test_intervention : float
        MSE(Z, b).
    mse_aligned : float
        MSE(b, b).

    Returns
    -------
    float
        τ_interaction.

    Sign convention:
      τ_int > 0  →  aligned is better than additive expectation
                    (positive interaction)
      τ_int < 0  →  aligned is worse than additive expectation
                    (negative interaction)
      τ_int = 0  →  no interaction
    """
    return float(
        mse_train_intervention + mse_test_intervention
        - mse_ref - mse_aligned
    )


def tau_summary(
    mse_grid: dict,
    heldout_configs: list,
    bases: tuple = ("Z", "X", "Y", "rot"),
    condition: str = "S_to_T",
) -> dict:
    """Summarize τ for all cells in the I4 grid.

    Parameters
    ----------
    mse_grid : dict
        Nested dict: mse_grid[config_id][(b_tr, b_te)] = MSE.
        b_tr, b_te ∈ {"Z", "X", "Y", "rot"}.
    heldout_configs : list
        List of held-out configuration ids (e.g., [2.25, 2.5]).
    bases : tuple
        Basis names.
    condition : str
        One of S_to_S, S_to_T, or T_to_T.
        Defaults to S_to_T for legacy callers.
    Returns
    -------
    dict
        Nested dict: summary[config_id][estimand][basis] = τ.

        - For each config_id in heldout_configs:
            - condition-specific tau_test key: dict {b: τ_test for b in X, Y, rot}
            - tau_train_S_to_T: dict {b: τ_train for b in X, Y, rot}
            - tau_aligned: dict {b: τ_aligned for b in X, Y, rot}
            - tau_interaction: dict {b: τ_interaction for b in X, Y, rot}

    Notes
    -----
    - b ∈ {"X", "Y", "rot"} — Z is the reference.
    - For each basis b, four τ values are computed:
        τ_test       = MSE(Z,Z) - MSE(Z,b)
        τ_train      = MSE(Z,Z) - MSE(b,Z)
        τ_aligned    = MSE(Z,Z) - MSE(b,b)
            τ_interaction = MSE(b,Z) + MSE(Z,b) - MSE(Z,Z) - MSE(b,b)
    """
    test_estimands = {
        "S_to_S": "tau_test_S_to_S",
        "S_to_T": "tau_test_S_to_T",
        "T_to_T": "tau_test_T_to_T",
    }
    if condition not in test_estimands:
        raise ValueError(
            f"Unknown condition {condition!r}; "
            f"expected one of {tuple(test_estimands)}"
        )
    test_estimand = test_estimands[condition]

    ref_basis = "Z"
    intervention_bases = [b for b in bases if b != ref_basis]

    summary: dict = {}

    for cid in heldout_configs:
        grid = mse_grid[cid]
        ref_key = (ref_basis, ref_basis)
        mse_ref = grid[ref_key]

        tau_t: dict = {}
        tau_tr: dict = {}
        tau_al: dict = {}
        tau_int: dict = {}

        for b in intervention_bases:
            mse_test_int = grid[(ref_basis, b)]
            mse_train_int = grid[(b, ref_basis)]
            mse_aligned = grid[(b, b)]

            tau_t[b] = tau_test(mse_ref, mse_test_int)
            tau_tr[b] = tau_train(mse_ref, mse_train_int)
            tau_al[b] = tau_aligned(mse_ref, mse_aligned)
            tau_int[b] = tau_interaction(
                mse_ref, mse_train_int, mse_test_int, mse_aligned
            )

        summary[cid] = {
            test_estimand: tau_t,
            "tau_train_S_to_T": tau_tr,
            "tau_aligned": tau_al,
            "tau_interaction": tau_int,
        }

    return summary
