# 5. Discussion

Our result is a strong negative for representation transfer from TFIM to XXZ at N=12. The unsupervised VAE trained on TFIM snapshots does not produce a representation that transfers linearly to the XXZ antiferromagnetic order parameter. This is not a claim that VAE representations never transfer, but that within the tested protocol — N=12, d=8, 50 epochs, B=5000 bootstrap — no transfer is observed.

## 5.1 Why φ fails

Two non-exclusive hypotheses are consistent with the data.

**Hypothesis (a) — Magnitude extrapolation.** The TFIM reference $M_{\mathrm{AF}}^2$ is small ($\le 0.044$), while the XXZ reference spans $0.167$ to $0.733$. A linear probe trained on XXZ must extrapolate across an order-of-magnitude shift in target magnitude; this extrapolation is unlikely to be captured by a representation whose training distribution never saw such values.

**Hypothesis (b) — Pattern mismatch.** TFIM is characterised by a uniform $Z_2$-breaking pattern while XXZ at $\Delta > 1$ has a staggered pattern. The representations learned from TFIM may be dominated by features that do not distinguish staggered order.

We cannot separate these hypotheses with the current data. A future experiment (EXP-02) testing phase discrimination across the Néel–Gapless transition would help disambiguate them.

## 5.2 The sign-invariant ablation is informative

Removing the global sign improves φ from −0.203 to −0.005 but does not make it competitive: φ still underperforms zz_raw (+0.099) and symmetry_structure (+0.220). Moreover, the change in ordering relative to random-φ is not consistent across arms — φ is worse than random-φ in the primary arm but better in the sign-invariant arm. This suggests that the improvement is due to the removal of a nuisance global sign, not to any transferable physical structure in φ.

## 5.3 What a strong negative does and does not mean

A strong negative classification means the pre-registered statistical criteria are met against the stated baselines. It does not mean that φ is physically meaningless — indeed, in the sign-invariant arm φ is nearly as informative as random-φ, which itself is an arbitrary frozen encoder; the fact that both are near zero $R^2$ indicates that neither carries linearly extractable information about $M_{\mathrm{AF}}^2$. Nor does it mean that no representation can transfer; it means that at N=12, with this architecture and training budget, the VAE does not produce one.

## 5.4 Limitations

**N = 12 only.** N=16 and N=20 are deferred. Sparse ED for N=16 requires a working sparse eigensolver (scipy broken in the tested environment); N=20 requires DMRG (not installed).

**Single latent dimension.** d=8 selected on TFIM validation reconstruction from d ∈ {2, 4, 8}. Other d may behave differently.

**Single training budget.** 50 epochs, seed fixed. Larger budgets or different seeds may yield different results.

**Bootstrap conditioning.** Bootstrap is conditional on the predefined 9-point Δ grid and measures measurement uncertainty, not generalisation across the Δ space.

**Protocol amendment.** Amendment 001 (symmetry_structure `NOT_APPLICABLE` for bootstrap) was adopted before running the final analysis and is archived.

**E02 BLOCKED.** `minimum_sst` unresolved — documented as a specification gap, not a failure.

## 5.5 Reproducibility

The full pipeline is open: reference Hamiltonian builders, Lanczos eigensolver, snapshot generator, VAE training, Ridge probe, paired bootstrap, and analysis are released under a reserved DOI (10.5281/zenodo.25371981). The test suite (198 automated tests, 1 skipped) verifies configuration, data admission, training invariants, analysis invariants, determinism, and negative controls.

## 5.6 Relation to prior work

Prior work on neural-network representations of quantum states has focused primarily on in-distribution reconstruction and classification [1–3]. Studies of transfer across Hamiltonian families are sparse, and to our knowledge no pre-registered test of TFIM → XXZ representation transfer at N=12 has been published. Our result contributes a concrete, auditable negative data point to this question.

## 5.7 Implications for Q-CAUSE

Within Q-CAUSE, EXP-01 establishes a baseline for representation transfer. The framework's next experiments (EXP-02, EXP-03) will test whether the negative result is specific to the TFIM → XXZ pair, to the VAE architecture, or to the N=12 system size. The pipeline is reusable: any Hamiltonian pair with matched target observables can be substituted for the TFIM → XXZ pair, and the gating structure (A–E) remains applicable.

---

*Q-CAUSE — EXP-01*  
*© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance*
