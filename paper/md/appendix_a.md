\newpage

# Appendix A: Open Points in the Experiment Record {-}

This appendix lists points on which the experiment record, as supplied to the author of this report, is incomplete or internally inconsistent. They are reported so that the reader can weigh the results. None of them changes a numerical value reported in Section 4.

**A.1 Summary figure of the order-parameter curve and Table 2.** An original summary figure of the experiment shows the predicted order-parameter curves of the $\varphi$ probe and the zz_raw probe following the reference curve closely over the XXZ range. This cannot be reconciled with $R^2_\varphi=-0.203$ or $-0.005$ and $R^2_{\mathrm{zz\_raw}}=+0.099$ in Table 2, which indicate poor prediction. The probe curves of that figure are therefore not reproduced. Figure 6 uses only the exact values of Table 1.

**A.2 Bootstrap figure.** In the original bootstrap figure the right panel is labelled with ticks at $-0.40$, $-0.35$, $-0.30$, $-0.25$ and $0.00$ at equal spacing, which places the line drawn as $\Delta R^2=0$ at the position of $-0.20$ on the linear scale. The true zero lies outside the plotted range. The upper bound $U=-0.289$ in that panel matches the linear scale of the ticks, so the histogram and $U$ are correct and only the zero line and its label are misplaced. Figure 11 shows a correct axis. In addition, the frequencies in the original histograms sum to about $1.3\times10^{4}$ per panel, which does not correspond to $B=5000$. Figure 11 therefore shows the share of resamples per bin and does not reproduce the original count axis.

**A.3 Number of datasets.** The record states 90 snapshot datasets, defined as 2 arms times 45 configurations. The stated grids give $5+11=16$ parameter values per arm, that is 32 datasets. The origin of 45 is not stated.

**A.4 Definition of $R^2$.** The record does not state whether $R^2$ in Table 2 is computed on snapshot-level or parameter-level targets, nor whether it refers to leave-one-out folds or to the held-out values $\Delta\in\{2.25,2.5\}$. The axis of the original comparison figure reads $R^2$ on held-out XXZ. This report describes Table 2 as it is given.

**A.5 Gauge sign in a summary figure.** An original figure describing the sign-invariant arm shows only the sign of $\sum_i Z_i$. The text of the record defines the XXZ gauge as the sign of the staggered sum. This report follows the text.

**A.6 Digitised values.** The training curves of Figure 9 and the histograms of Figure 11 were read from original figures. They are approximate. The validation loss at epoch 50 was not legible and was set to 0.147.

**A.7 Blocked gate.** Gate E02, which concerns minimum_sst, is unresolved.

# Appendix B: Derived Quantities {-}

The quantities below are arithmetic on values reported in Table 1, Table 2 and Section 4. They are listed for checking.

**Table S2.** Ranges of $M_{AF}^2$ (derived from Table 1).

| Quantity | TFIM | XXZ |
|---|---|---|
| Minimum | $0.0052$ | $0.1667$ |
| Maximum | $0.0435$ | $0.7328$ |
| Span | $0.0383$ | $0.5661$ |

```{=latex}
\addtocounter{table}{-1}
```


Ratios: smallest XXZ value over largest TFIM value, $0.1667/0.0435=3.83$; largest XXZ value over largest TFIM value, $0.7328/0.0435=16.8$; span ratio, $0.5661/0.0383=14.8$.

**Table S3.** Distances to thresholds (derived).

| Quantity | primary_raw | sign_invariant |
|---|---|---|
| $R^2_\varphi$ | $-0.203$ | $-0.005$ |
| Gap to $0.50$ | $0.703$ | $0.505$ |
| $Q_{0.996667}(R^2_\varphi)$ | $-0.196$ | $+0.006$ |
| Gap to $0.25$ | $0.446$ | $0.244$ |

```{=latex}
\addtocounter{table}{-1}
```


Tail size: $5000\times0.003333=16.7$, about 17 resamples. Adjusted level: $0.01/3=0.003333$. Number of leave-one-out folds: $11-2=9$. Constant-mean reference under pooled leave-one-out at the parameter level: $1-(9/8)^2=-0.2656$. Gate total: $8+14+15+5+5=47$ of $8+14+15+5+6=48$.

# Appendix C: Protocol Summary {-}

**Table S4.** Protocol parameters of EXP-01.

| Item | Value |
|---|---|
| Source system | 1D TFIM, $N=12$, periodic, $h\in\{0.5,0.9,1.0,1.1,1.5\}$ |
| Target system | 1D XXZ, $N=12$, periodic, $\Delta\in\{0,0.25,\dots,2.5\}$ |
| Held-out target values | $\Delta\in\{2.25,2.5\}$ |
| Ground states | Lanczos, exact diagonalization |
| Snapshots | 2000 per training or validation value, 1000 per held-out value |
| Arms | primary_raw, sign_invariant |
| Encoder | MLP (64, 32), latent $d=8$ from $\{2,4,8\}$, mirror decoder |
| Training | Adam, learning rate $10^{-3}$, 50 epochs, batch size 128 |
| Representation | $\varphi(s)=\mu_\theta(s)$, frozen |
| Probe | Ridge, leave-one-$\Delta$-out (9 folds), nested CV with 3 inner folds |
| Baselines | random_$\varphi$, zz_raw, symmetry_structure, target_trained_oracle |
| Bootstrap | Paired, $B=5000$, one-sided 99.6667\% |
| Positive | $R^2_\varphi\ge0.50$ and $L_m>0$ for all applicable $m$ |
| Strong Negative (AND) | $U_m<0$ for all applicable $m$ |
| Strong Negative (ABS) | $Q_{0.996667}(R^2_\varphi)<0.25$ |
| Gates | 47 of 48 pass; E02 blocked |
| Tests | 198 tests, 1 skipped, 0 failed |

```{=latex}
\addtocounter{table}{-1}
```


# Appendix D: Notation {-}

**Table S5.** Symbols used in this report.

| Symbol | Meaning |
|---|---|
| $N$ | Number of spins, 12 |
| $h$ | Transverse field of the TFIM |
| $\Delta$ | Anisotropy of the XXZ chain |
| $s$ | Snapshot, $s\in\{-1,+1\}^{12}$ |
| $\varphi(s)$ | Frozen representation, the posterior mean $\mu_\theta(s)$ |
| $d$ | Latent dimension, 8 |
| $A$ | Staggered magnetisation operator, $\sum_i(-1)^i Z_i$ |
| $M_{AF}^2$ | $\langle A^2\rangle/N^2$ |
| $R^2_m$ | Coefficient of determination of model $m$ |
| $\Delta R^2_m$ | $R^2_\varphi-R^2_m$ |
| $B$ | Number of bootstrap resamples, 5000 |
| $L_m$, $U_m$ | Lower and upper bootstrap bounds, quantiles 0.003333 and 0.996667 |

```{=latex}
\addtocounter{table}{-1}
```


# Appendix E: Index of Figures {-}

**Table S6.** Origin of the figures in this report.

| Figures | Content | Source of the values |
|---|---|---|
| 1, 2, 18 | Program structure, transfer matrix, outlook | Schematic, no data |
| 3, 4, 7, 8 | Pipeline, grids, architecture, decision rule | Protocol of the experiment record |
| 5, 6 | Energies and order-parameter ranges | Table 1 |
| 9 | VAE training curves | Digitised, approximate |
| 10, 13, 14, 15 | $R^2$ comparison, arms, thresholds, gates | Tables 2 and 3 and Section 4 |
| 11 | Bootstrap histograms | Digitised, normalised |
| 12 | Point differences and bounds | Table 2 and reported $U$ values |
| 16 | Hypotheses | Illustration |
| 17 | Constant-predictor reference | Derived |

```{=latex}
\addtocounter{table}{-1}
```


# Appendix F: Reproduction Checklist {-}

The following checklist lists the steps needed to reproduce the analysis from the protocol. It is a summary of Section 3 in operational order.

1. Construct the Hamiltonians $H_{\mathrm{TFIM}}(h)$ and $H_{\mathrm{XXZ}}(\Delta)$ for $N=12$ with periodic boundary conditions for the parameter values of Section 3.2.
2. Compute the ground states by Lanczos iteration and verify the energies per site against Table 1.
3. Compute $M_{AF}^2=\langle A^2\rangle/N^2$ for each ground state and verify against Table 1.
4. Sample Pauli-Z snapshots from $|\psi_0(s)|^2$: 2000 per training or validation value and 1000 per held-out value.
5. Form the two arms. For the sign-invariant arm, multiply each snapshot by the gauge sign defined in Section 3.3.
6. Select $d\in\{2,4,8\}$ on TFIM validation reconstruction, train the VAE for 50 epochs with Adam at learning rate $10^{-3}$ and batch size 128, and freeze $\varphi=\mu_\theta$.
7. Construct the random-$\varphi$ control, the zz_raw features and the symmetry_structure features.
8. Fit ridge probes with nested cross-validation (3 inner folds) in leave-one-$\Delta$-out evaluation over the nine training values of $\Delta$.
9. Compute $R^2$ for each model and arm and compare with Table 2.
10. Run the paired bootstrap with $B=5000$ and evaluate $L_m$ and $U_m$ at the quantiles 0.003333 and 0.996667.
11. Apply the classification rules and compare with Table 3.
12. Run the 48 gates and the test suite, and record the status of gate E02.

# Appendix G: Interpretation Guide for the Decision Rule {-}

The decision rule has three classes and one residual outcome. The following notes describe how each class should be read.

*Positive.* A Positive classification requires both a minimum level of explained variance and a demonstrated advantage over each applicable baseline at the adjusted level. It is intentionally demanding: a representation that explains half of the variance but is not distinguishable from simple features is not classified as Positive. This guards against crediting a representation with information that direct features already provide.

*Strong Negative (AND).* This classification requires that the upper bound of the advantage over every applicable baseline be below zero. It states that, at the adjusted level, the representation is worse than all applicable baselines. It depends on the baselines used, and for that reason a second, baseline-free criterion is added.

*Strong Negative (ABS).* This classification requires only that the upper quantile of $R^2_\varphi$ be below $0.25$. It does not refer to any baseline. It states that, at the adjusted level, the representation explains less than a quarter of the variance of the target.

*Residual outcome.* An experiment that meets neither the Positive nor a Strong Negative criterion is neither a success nor a strong failure, and is reported as such. EXP-01 did not fall in this class on either arm.

The two Strong Negative criteria can disagree, as they do on the sign-invariant arm. In that case the weaker statement applies: $\varphi$ is not shown to be worse than random $\varphi$ on that arm, but it explains almost none of the variance of the target. Such a disagreement is informative about which baselines are close to $\varphi$ and should be examined before a claim is made.

# Appendix H: Glossary {-}

**Table S8.** Terms used in this report.

| Term | Meaning in this report |
|---|---|
| Snapshot | A projective Pauli-Z measurement outcome of all 12 spins, sampled from the Born distribution of a ground state |
| Arm | A variant of the data, either raw (primary_raw) or gauge-sign-normalised (sign_invariant) |
| Gauge sign | A per-configuration factor of $\pm1$ applied to a snapshot; a procedural convention and not a claim of physical symmetry |
| Representation | The map $\varphi(s)=\mu_\theta(s)$ from a snapshot to the mean of the encoder posterior |
| Frozen | Not modified after encoder training and before any XXZ evaluation |
| Probe | A ridge regression from the representation to the target observable |
| Leave-one-$\Delta$-out | Cross-validation in which all snapshots of one value of $\Delta$ form the test fold |
| Random control | The same architecture with random frozen weights, passed through the same probe |
| Applicable baseline | A baseline for which the bootstrap is defined; random $\varphi$ and zz_raw |
| Strong Negative | A classification, by the AND or ABS rule, that the representation does not transfer within the protocol |
| Amendment | A recorded, dated change to the protocol made after its initial specification |
| Gate | An automated check on the configuration, the training, the analysis or the integration of the pipeline |
| Transfer matrix | The array of source-target family pairs of the Q-CAUSE program |
