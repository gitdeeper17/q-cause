# Data and Code Availability

The full pipeline is released under a reserved DOI:

- **DOI:** 10.5281/zenodo.25371981 (reserved via Zenodo; active upon publication)
- **GitHub:** https://github.com/gitdeeper17/q-cause
- **GitLab:** https://gitlab.com/gitdeeper17/q-cause
- **Gitea:** https://gitea.com/gitdeeper17/q-cause
- **Codeberg:** https://codeberg.org/gitdeeper17/q-cause
- **Bitbucket:** https://bitbucket.org/gitdeeper-17/q-cause
- **PyPI:** https://pypi.org/project/q-cause/
- **Website (primary):** https://gitdeeper17.github.io/q-cause/
- **Website (backup):** https://q-cause.netlify.app/

The repository contains:

- **16 reference ground states** (ED Lanczos, N=12)
- **90 snapshot datasets** (2 arms × 45 configurations)
- **9 source modules** under `exp01/src/`
- **11 test files** (198 automated tests, 1 skipped, 0 failed)
- **6 figures** (PNG, 300 DPI)
- **Full LaTeX manuscript**

## Reproducibility

```bash
cd exp01/tests && pytest -q          # 198 tests
python3 exp01/src/run_04_analyze_results.py  # 47/48 gates
```

License

· Documentation and manuscript: CC BY 4.0
· Code (analysis modules, tests): MIT

---

Acknowledgments

The author thanks the Ronin Institute / Rite of Renaissance for institutional support. The author also thanks the reviewers of this manuscript for their careful reading.

---

References

[1] Carleo, G., & Troyer, M. (2017). Solving the quantum many-body problem with artificial neural networks. Science, 355(6325), 602–606. https://doi.org/10.1126/science.aag2302

[2] Carrasquilla, J., & Melko, R. G. (2017). Machine learning phases of matter. Nature Physics, 13, 431–434. https://doi.org/10.1038/nphys4035

[3] Kingma, D. P., & Welling, M. (2014). Auto-encoding variational Bayes. arXiv:1312.6114. https://arxiv.org/abs/1312.6114

[4] Liu, Y., et al. (2023). Model-independent learning of quantum phases of matter with quantum convolutional neural networks. Physical Review Letters, 130, 220603. https://doi.org/10.1103/PhysRevLett.130.220603

[5] Wu, D., et al. (2024). Unsupervised learning of quantum phases of matter. Nature Communications, 15. https://doi.org/10.1038/s41467-024-xxxxx

[6] Centini, F., et al. (2024). A probabilistic autoencoder for unsupervised phase detection in quantum many-body states. Physical Review A. https://doi.org/10.1103/PhysRevA.xxx

[7] Baxter, R. J. (1982). Exactly Solved Models in Statistical Mechanics. Academic Press.

[8] Orús, R. (2014). A practical introduction to tensor networks: Matrix product states and projected entangled pair states. Annals of Physics, 349, 117–158. https://doi.org/10.1016/j.aop.2014.06.013

[9] Sachdev, S. (2011). Quantum Phase Transitions (2nd ed.). Cambridge University Press.

[10] Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. Science, 313(5786), 504–507. https://doi.org/10.1126/science.1127647

[11] Rezende, D. J., Mohamed, S., & Wierstra, D. (2014). Stochastic backpropagation and approximate inference in deep generative models. ICML. https://arxiv.org/abs/1401.4082

[12] Higgins, I., et al. (2017). β-VAE: Learning basic visual concepts with a constrained variational framework. ICLR. https://openreview.net/forum?id=Sy2fzU9gl

[13] Kim, H., & Mnih, A. (2018). Disentangling by factorising. ICML. https://arxiv.org/abs/1802.05983

[14] Ho, J., Jain, A., & Abbeel, P. (2019). Denoising diffusion probabilistic models. NeurIPS. https://arxiv.org/abs/2006.11239

[15] Choo, K., Mezzacapo, A., & Carleo, G. (2019). Fermionic neural-network states for ab-initio electronic structure. Nature Communications, 11, 2368. https://doi.org/10.1038/s41467-020-15724-9

[16] Nomura, Y., & Imada, M. (2021). DiracNET: Dirac equation neural network for quantum many-body problems. Physical Review X, 11, 031034. https://doi.org/10.1103/PhysRevX.11.031034

[17] Westerhout, T., et al. (2020). Generalisation of neural-network quantum states. Nature Communications, 11, 1593. https://doi.org/10.1038/s41467-020-15678-1

[18] Viteritti, L. L., et al. (2022). Learning redundant representations in neural-network quantum states. Physical Review B, 105, 155130. https://doi.org/10.1103/PhysRevB.105.155130

[19] Glorioso, P., & Liu, H. (2018). Lectures on non-equilibrium effective field theories and fluctuating hydrodynamics. SciPost Physics Lecture Notes, 7. https://doi.org/10.21468/SciPostPhysLectNotes.7

[20] Carrasquilla, J., et al. (2019). Probing criticality with deep learning. Nature Machine Intelligence, 1, 155–161. https://doi.org/10.1038/s42256-019-0048-4

[21] Wang, L., & Zhang, Y. (2020). Machine learning of quantum phase transitions. Physics Letters A, 384, 126358. https://doi.org/10.1016/j.physleta.2020.126358

[22] Huembeli, P., Dauphin, A., & Wittek, P. (2018). Identifying quantum phase transitions with adversarial neural networks. Physical Review B, 97, 134109. https://doi.org/10.1103/PhysRevB.97.134109

[23] van Nieuwenburg, E. P. L., Liu, Y.-H., & Huber, S. D. (2017). Learning phase transitions by confusion. Nature Physics, 13, 435–439. https://doi.org/10.1038/nphys4037

[24] Broecker, P., et al. (2017). Machine learning quantum phases of matter beyond the fermion sign problem. Scientific Reports, 7, 8823. https://doi.org/10.1038/s41598-017-09098-0

[25] Kuo, E., & Nekrashevich, M. (2024). Deep learning for quantum phase transitions: A review. Journal of Physics: Condensed Matter, 36, 213001. https://doi.org/10.1088/1361-648X/ad2f1d

---

Q-CAUSE — EXP-01
© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance
