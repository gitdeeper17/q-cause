# 1. Introduction

Machine-learning representations of quantum many-body states are often evaluated by in-distribution reconstruction or classification [1–3]. A separate question is whether a representation learned from one Hamiltonian family can transfer to a distinct family without retraining. The question is scientifically interesting because it distinguishes *memorisation of one ground-state manifold* from *capture of transferable physical structure*.

Two broad lines of work motivate our investigation. First, neural-network quantum states and supervised classifiers have demonstrated that neural networks can capture aspects of quantum correlations [1, 2]. Second, unsupervised generative models — particularly variational autoencoders (VAEs) [3] — have been applied to phase discovery and order-parameter extraction in several models [4–6]. However, a systematic test of *cross-family* transfer, where a representation is trained on one Hamiltonian and evaluated on another with explicitly controlled symmetry conditions, remains sparse in the literature.

We study this question in a controlled small-system setting. We ask: does an unsupervised VAE, trained on Pauli-Z measurement snapshots of the 1D transverse-field Ising model (TFIM), produce a representation φ that carries linearly extractable information about the antiferromagnetic order parameter of the 1D XXZ antiferromagnet at N=12?

## 1.1 The Q-CAUSE research framework

Q-CAUSE (**Quantum Causal Attribution Under Shifting Environments**) is an ongoing research framework on transferable representations across quantum Hamiltonian families, under explicitly controlled symmetry conditions. The framework is organised into experiments:

- **EXP-01** (current): bounded internal-extrapolation test on 1D XXZ using a frozen representation learned unsupervised from 1D TFIM snapshots.
- **EXP-02** (planned): phase discrimination across the Néel–Gapless transition with a held-out Gapless point.
- **EXP-03** (planned): zero-shot observable transfer, once a Hamiltonian pair with matched target observables is defined.

Q-CAUSE is *not* a single experiment. It is a cumulative framework in which EXP-01 is the first bounded test. Future experiments may extend or revise its scope without changing the framework's identity.

## 1.2 Scope of EXP-01

**What EXP-01 tests:** whether a VAE representation φ learned unsupervised from 1D TFIM Pauli-Z snapshots carries linearly extractable information that predicts M_AF² at held-out XXZ anisotropy values within the Néel regime (Δ ∈ {2.25, 2.5}), beyond pre-registered baselines.

**What EXP-01 does NOT test:**

- General transferability across the XXZ parameter space.
- Phase discrimination between Néel and Gapless regimes.
- Zero-shot transfer of an order parameter.
- Discovery of a new physical order parameter.

## 1.3 Contributions

Our contribution is a **strong negative result** obtained under a pre-registered analysis protocol. We do not claim that VAE representations never transfer; we claim that, at N=12, with the specific VAE architecture, sample size (B = 5000 bootstrap resamples), and observable M_AF², no transfer is observed in either of two snapshot arms (raw and sign-invariant). We publish the entire pipeline under an open DOI so the negative result is auditable.

Specifically:

1. We present a **frozen, pre-registered experimental design** with a Bonferroni-adjusted percentile bootstrap decision rule and explicitly separated Positive, Strong Negative ABS, and Strong Negative AND criteria.

2. We test **two snapshot arms** (raw and sign-invariant) against **four baselines** (random-φ, zz_raw, symmetry_structure, target-trained oracle).

3. We report a **complete negative result**: R²_φ = −0.203 (primary) and −0.005 (sign-invariant), versus +0.099 for zz_raw and +0.041 / +0.220 for symmetry_structure, with both arms classified as Strong Negative.

4. We release the full pipeline — **16 reference ground states, 90 snapshot datasets, 198 automated tests, 6 figures** — under a reserved DOI (10.5281/zenodo.25371981).

## 1.4 Paper organisation

Section 2 presents the Q-CAUSE research framework and its scientific scope. Section 3 details the EXP-01 experimental design: Hamiltonians, snapshot protocols, VAE architecture, probing, baselines, and statistical rules. Section 4 reports the results, including R² tables, bootstrap distributions, and classification tables. Section 5 discusses the interpretation and limitations. Section 6 concludes and outlines future directions. Data and code availability are addressed at the end.

---

*Q-CAUSE — EXP-01*  
*© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance*
