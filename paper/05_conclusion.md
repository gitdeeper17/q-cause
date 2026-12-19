# 6. Conclusion

We tested representation transfer from an unsupervised VAE trained on 1D TFIM Pauli-Z measurement snapshots to the 1D XXZ antiferromagnet at N=12. Under a pre-registered Bonferroni-adjusted percentile bootstrap decision rule, both snapshot arms (raw and sign-invariant) classify as Strong Negative: the absolute-$R^2$ criterion $Q_{0.996667}(R^2_\phi) < 0.25$ holds, and the comparison-wise Strong Negative AND criterion holds for the primary arm but not the sign-invariant arm.

The primary arm yields $R^2_\phi = -0.203$; the sign-invariant arm yields $-0.005$. Both are outperformed by zz_raw (+0.099) and, in the sign-invariant arm, by symmetry_structure (+0.220). The result is a strong negative for representation transfer within the tested protocol.

We do not claim that VAE representations never transfer, nor that φ is physically meaningless. We claim that at N=12, with a two-hidden-layer MLP encoder (64, 32), latent dimension d=8, 50 epochs of Adam at lr=10⁻³, and B=5000 paired bootstrap resamples, no linearly extractable transferable information about $M_{\mathrm{AF}}^2$ is observed.

## 6.1 Outlook — EXP-02 and beyond

The next experiments in Q-CAUSE will address several open directions:

1. **EXP-02 — Phase discrimination across the Néel–Gapless transition.** A held-out Gapless point tests whether the negative result is specific to the Néel regime or generalises to the full XXZ parameter space.

2. **EXP-03 — Zero-shot observable transfer.** Once a Hamiltonian pair with matched target observables is defined, zero-shot transfer can be tested without retraining the representation.

3. **Higher N.** N=16 (sparse ED) and N=20 (DMRG) test whether the negative result is specific to N=12. Both are deferred due to environment limitations.

4. **Alternative architectures.** Larger encoders, transformer-based encoders, and disentangled VAEs (β-VAE, factor-VAE) test whether the negative result is specific to the tested architecture.

5. **Larger corpus and alternative baselines.** N=1000+ snapshots per parameter and additional baselines (e.g., Ising-specific features) test whether the sample size or baseline set changes the classification.

The pipeline, the gating structure (A–E), and the statistical protocol are reusable. Future experiments may extend or revise the framework's scope without changing its identity.

---

*Q-CAUSE — EXP-01*  
*© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance*
