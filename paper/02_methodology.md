# 2. The Q-CAUSE Research Framework

Q-CAUSE (**Quantum Causal Attribution Under Shifting Environments**) studies whether AI systems can discover physically meaningful structures from quantum measurement data and transfer them across distinct Hamiltonian families, under explicitly controlled symmetry conditions.

The framework is organised into experiments:

- **EXP-01** (current, complete): bounded internal-extrapolation test on 1D XXZ using a frozen representation learned unsupervised from 1D TFIM snapshots.
- **EXP-02** (planned): phase discrimination across the Néel–Gapless transition with a held-out Gapless point.
- **EXP-03** (planned): zero-shot observable transfer, once a Hamiltonian pair with matched target observables is defined.

**What Q-CAUSE does NOT claim (at framework level, yet):**

- Detection of a "genuine" quantum noise-mechanism shift.
- Discovery of a new order parameter.
- General transferability across the XXZ parameter space.
- Zero-shot transfer of a discovered order parameter.

These claims are explicitly deferred to EXP-02 and EXP-03.

# 3. EXP-01 Experimental Design

## 3.1 Hamiltonians and reference states

We work with two 1D quantum spin-1/2 Hamiltonians under periodic boundary conditions (PBC), with N = 12 sites:

$$H_{\mathrm{TFIM}}(h) = -\sum_{i=1}^{N} Z_i Z_{i+1} - h \sum_{i=1}^{N} X_i$$

$$H_{\mathrm{XXZ}}(\Delta) = \sum_{i=1}^{N} \left( X_i X_{i+1} + Y_i Y_{i+1} + \Delta Z_i Z_{i+1} \right)$$

where $X_i, Y_i, Z_i$ are Pauli operators on site $i$, and indices are taken mod N.

The TFIM uses 5 field values $h \in \{0.5, 0.9, 1.0, 1.1, 1.5\}$. The XXZ uses 11 anisotropy values $\Delta \in \{0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5\}$.

Reference ground states are computed by matrix-free Lanczos diagonalisation (~0.3 s per state at N=12). From each ground state ψ₀, we compute:

- The antiferromagnetic order parameter: $M_{\mathrm{AF}}^2 = \langle A^2 \rangle / N^2$, with $A = \sum_i (-1)^i Z_i$.
- The nearest-neighbor ZZ correlation: $\langle Z_i Z_{i+1} \rangle$.

### Table 1 — Reference ground-state observables at N=12

| Model | Parameter | E₀/N | M_AF² |
|-------|-----------|------|-------|
| TFIM | h=0.50 | −1.0636 | 0.0052 |
| TFIM | h=0.90 | −1.2179 | 0.0191 |
| TFIM | h=1.00 | −1.2769 | 0.0249 |
| TFIM | h=1.10 | −1.3452 | 0.0304 |
| TFIM | h=1.50 | −1.6721 | 0.0435 |
| XXZ | Δ=0.00 | −1.2879 | 0.1667 |
| XXZ | Δ=0.25 | −1.3976 | 0.1950 |
| XXZ | Δ=0.50 | −1.5191 | 0.2302 |
| XXZ | Δ=0.75 | −1.6518 | 0.2739 |
| XXZ | Δ=1.00 | −1.7958 | 0.3276 |
| XXZ | Δ=1.25 | −1.9512 | 0.3917 |
| XXZ | Δ=1.50 | −2.1183 | 0.4641 |
| XXZ | Δ=1.75 | −2.2970 | 0.5401 |
| XXZ | Δ=2.00 | −2.4867 | 0.6131 |
| XXZ | Δ=2.25 | −2.6863 | 0.6782 |
| XXZ | Δ=2.50 | −2.8944 | 0.7328 |

TFIM values are near the critical point $h_c \approx 1$; XXZ values span the gapless ($|\Delta| < 1$) and Néel ($\Delta > 1$) regimes.

## 3.2 Measurement snapshots and arms

For each reference state, we sample 2000 Pauli-Z configurations per training/validation split and 1000 per held-out split from the Born distribution $|\psi_0(s)|^2$.

We use two snapshot arms:

1. **primary_raw**: raw Pauli-Z snapshots (dtype int8, entries ±1).
2. **sign_invariant**: snapshots multiplied by a per-configuration gauge sign $\operatorname{sign}(\sum_i Z_i)$ for TFIM and $\operatorname{sign}(\sum_i (-1)^i Z_i)$ for XXZ (procedural; not a physical symmetry claim).

The two arms constitute 90 snapshot datasets ($2 \times 45$). Splits are constructed **by parameter**: TFIM train/val use $h \in \{0.5, 0.9, 1.0, 1.1\}$, held-out $h = 1.5$; XXZ train/val use $\Delta \in \{0.0, \ldots, 2.0\}$, held-out $\Delta \in \{2.25, 2.5\}$. No snapshot from a held-out parameter enters training or validation.

## 3.3 Representation φ

We train an unsupervised VAE with encoder $q_\theta(z | s)$ and decoder $p_\phi(s | z)$ on TFIM training snapshots only. The encoder is a two-hidden-layer MLP with hidden sizes 64 and 32; the latent dimension $d \in \{2, 4, 8\}$ is selected on TFIM validation reconstruction loss. The selected $d$ is 8 for both arms. Training uses Adam ($\mathrm{lr} = 10^{-3}$, 50 epochs, batch size 128). The encoder output $\phi(s) = \mu_\theta(s)$ is frozen before XXZ evaluation.

We also construct a **random-φ baseline**: an encoder with the same architecture (same parameter count, same preprocessing) but random initial weights, frozen. This controls for the expressive capacity of the architecture without representation learning.

## 3.4 Probing and baselines

We use a Ridge linear probe on $\phi(s)$ to predict $M_{\mathrm{AF}}^2$. The probe is trained via leave-one-Δ-out cross-validation (LOO, 9 folds) on XXZ training snapshots; hyperparameters (Ridge α) are selected inside each fold via nested cross-validation (3 inner folds). Evaluation is at Δ-level: for each held-out $\Delta_k$, we average probe predictions over snapshots and compare to the reference $M_{\mathrm{AF}}^2(\Delta_k)$.

We compare against three baselines:

1. **zz_raw**: $N-1 = 11$ nearest-neighbor ZZ correlations per snapshot, Ridge probe, snapshot-level bootstrap.

2. **symmetry_structure**: five Δ-level symmetry features (uniform $Z_2$, staggered $Z_2$, $S(0)$, $S(\pi)$, translation-breaking), Ridge probe. As the features are Δ-level, bootstrap resampling of snapshots does not vary them; we mark this baseline as `bootstrap_status = NOT_APPLICABLE` (Protocol Amendment 001) and exclude it from bootstrap-based classification.

3. **target_trained_oracle**: Ridge probe trained on the same XXZ Δs, used only as an upper reference, not as a fair comparator.

## 3.5 Statistical protocol

For each comparison $m \in \{\text{random\_phi}, \text{zz\_raw}, \text{symmetry\_structure}\}$, we compute $\Delta R^2_m = R^2_\phi - R^2_m$ and bootstrap its distribution using paired resampling of held-out-Δ snapshots ($B = 5000$). We report:

- $L_m = Q_{0.003333}(\Delta R^2_{b,m})$ (lower quantile),
- $U_m = Q_{0.996667}(\Delta R^2_{b,m})$ (upper quantile).

A Bonferroni-adjusted one-sided 99.6667% decision rule is pre-registered:

- **Positive**: $R^2_\phi \ge 0.50$ and $L_m > 0$ for all APPLICABLE comparisons.
- **Strong Negative AND**: $U_m < 0$ for all APPLICABLE comparisons.
- **Strong Negative ABS**: $Q_{0.996667}(R^2_\phi) < 0.25$ independently.

The three conditions are reported separately, not collapsed. This is a protocol-constrained decision rule, not a formal FWER proof; with $B=5000$ and tail quantile $0.996667$, only ~17 observations lie in the upper tail, which we document as a precision caveat.

## 3.6 Gates and reproducibility

The pipeline is gated by five stages:

| Gate | Items | Status |
|------|-------|--------|
| A — Config & Data | 8/8 | PASS |
| B — Training | 14/14 | PASS |
| C — Analysis | 15/15 | PASS |
| D — Unit Tests | 5/5 | PASS |
| E — Integration | 5/6 | PASS (E02 BLOCKED) |

**Total: 47/48 items PASS.** The single blocked item (E02) is `minimum_sst` unresolved — documented as a specification gap, not a failure.

The test suite comprises 198 automated pytest tests (1 skipped, 0 failed) across 11 test files, verifying configuration, data admission, training invariants, analysis invariants, determinism, and negative controls.

---

*Q-CAUSE — EXP-01*  
*© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance*
