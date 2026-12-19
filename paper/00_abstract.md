# Q-CAUSE: Quantum Causal Attribution Under Shifting Environments

## EXP-01 — Unsupervised Latent Structure of TFIM Snapshots and Target-Side Probing on 1D XXZ (Bounded Internal Extrapolation)

**Author:** Samir Baladi  
**Affiliation:** Ronin Institute / Rite of Renaissance  
**Email:** gitdeeper@gmail.com  
**ORCID:** 0009-0003-8903-0029  
**Date:** 2026-12-18  
**DOI:** 10.5281/zenodo.25371981 (reserved via Zenodo)  
**Version:** 0.1.0  
**License:** CC BY 4.0 (documentation) + MIT (code)

---

## Abstract

We test whether an unsupervised variational autoencoder (VAE) trained on Pauli-Z measurement snapshots of the 1D transverse-field Ising model (TFIM) at N=12 sites produces a latent representation φ(s) that transfers to predicting the antiferromagnetic order parameter M_AF² = ⟨A²⟩/N² (where A = Σ_i (-1)^i Z_i) of the 1D XXZ antiferromagnet at N=12, without retraining. Using exact diagonalization (matrix-free Lanczos), we generate 16 reference ground states (5 TFIM field values, 11 XXZ anisotropy values) and 90 snapshot datasets (2 arms × 45 configurations). A VAE with latent dimension d=8 — selected on TFIM validation reconstruction from d ∈ {2, 4, 8} — is trained on TFIM snapshots only; its encoder output φ(s) is frozen and evaluated via Ridge linear probing on XXZ snapshots. On held-out XXZ anisotropies Δ ∈ {2.25, 2.5} within the Néel regime, the frozen representation yields R²_φ = −0.203 (primary arm) and −0.005 (sign-invariant arm), versus +0.099 for a nearest-neighbor ZZ correlation baseline (zz_raw) and +0.041 / +0.220 for a five-component symmetry-structure baseline. Under a pre-registered Bonferroni-adjusted percentile bootstrap decision rule (B = 5000, α = 0.01), both arms classify as **Strong negative**: the absolute-R² condition Q₀.₉₉₆₇(R²_φ) < 0.25 holds, and the comparison-wise Strong Negative AND condition holds for the primary arm but not the sign-invariant arm. We interpret this as a strong negative result for representation transfer from TFIM to XXZ at N=12 within the tested architecture, sample size, and observable, and we publish the full pipeline (16 references, 90 snapshots, 198 automated tests, 6 figures) under a reserved DOI. This result is **EXP-01** within Q-CAUSE, an open research framework on transferable representations across quantum Hamiltonian families.

**Keywords:** quantum physics, machine learning, unsupervised learning, transfer learning, variational autoencoder, order parameter, XXZ model, TFIM, representation learning, negative result, measurement framework

---

*Q-CAUSE — EXP-01*  
*© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance*
