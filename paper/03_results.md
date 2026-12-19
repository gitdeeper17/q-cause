# 4. Results

## 4.1 R² summary

Table 2 summarises the $R^2$ per model and arm. Table 3 reports the detailed classification.

### Table 2 — R² per model and arm

For predicting $M_{\mathrm{AF}}^2$ at held-out XXZ anisotropies ($\Delta \in \{2.25, 2.5\}$). Best per arm in bold.

| Model | primary_raw | sign_invariant |
|-------|-------------|----------------|
| φ | −0.203 | −0.005 |
| random_φ | −0.154 | −0.031 |
| symmetry_structure | +0.041 | **+0.220** |
| zz_raw | **+0.099** | +0.099 |

### Table 3 — Detailed classification per arm

Positive, Strong Negative ABS, and Strong Negative AND are reported separately.

| Criterion | primary_raw | sign_invariant |
|-----------|-------------|----------------|
| Positive | false | false |
| Strong Negative ABS | true | true |
| Strong Negative AND | true | false |

## 4.2 Primary arm

In the raw-snapshot arm, φ underperforms all baselines ($R^2_\phi = -0.203$). The comparison-wise Strong Negative AND condition holds because both $U_{\text{random\_}\phi} = -0.038 < 0$ and $U_{\text{zz\_raw}} = -0.289 < 0$. The absolute condition $Q_{0.996667}(R^2_\phi) = -0.196 < 0.25$ also holds. Classification is Strong Negative under both criteria.

## 4.3 Sign-invariant arm

Removing the per-configuration gauge sign improves φ from −0.203 to −0.005. φ now slightly outperforms random-φ ($U_{\text{random\_}\phi} = +0.037 > 0$), so the Strong Negative AND condition no longer holds. However, $R^2_\phi$ remains far below the 0.50 floor ($Q_{0.996667}(R^2_\phi) = 0.006 < 0.25$), so Strong Negative ABS still holds. Classification remains Strong Negative, but only through the absolute criterion.

## 4.4 Baselines

**zz_raw** achieves +0.099 in both arms — expected, as it directly measures the antiferromagnetic ZZ correlations that define $M_{\mathrm{AF}}^2$.

**symmetry_structure** improves dramatically from +0.041 to +0.220 under sign-invariant snapshots, consistent with the removal of a global sign that obscures absolute-value symmetry features.

## 4.5 Bootstrap distributions

Figure 2 shows paired bootstrap distributions ($B = 5000$) of $\Delta R^2_m = R^2_\phi - R^2_m$ for the primary arm. The upper quantiles $U_m$ are:

- $U_{\text{random\_}\phi} = -0.038$ (negative → φ worse than random-φ).
- $U_{\text{zz\_raw}} = -0.289$ (negative → φ worse than zz_raw).

Both confirm the Strong Negative AND classification in the primary arm.

## 4.6 Figures

### Figure 1 — R² comparison across models and arms

![Figure 1: R² comparison](../figures/fig01_r2_comparison.png)

*Figure 1: R² per model and arm for predicting M_AF² at held-out XXZ anisotropies.*

### Figure 2 — Bootstrap ΔR² distributions

![Figure 2: Bootstrap](../figures/fig02_bootstrap_delta_r2.png)

*Figure 2: Paired bootstrap distributions (B = 5000) of ΔR² = R²_φ − R²_m for the primary arm. Left: φ vs random-φ. Right: φ vs zz_raw. Vertical green lines mark the pre-registered upper quantile U_m; the red dashed line marks ΔR² = 0.*

### Figure 3 — M_AF² vs Δ

![Figure 3: M_AF² vs Δ](../figures/fig03_maf2_curve.png)

*Figure 3: XXZ order parameter M_AF² vs anisotropy Δ. Reference values from ED (black circles), probe predictions on φ (blue squares), and probe predictions on zz_raw (green triangles). The red shaded region marks the held-out Δ ∈ {2.25, 2.5}.*

### Figure 4 — VAE training

![Figure 4: VAE training](../figures/fig04_vae_training.png)

*Figure 4: VAE training curves on TFIM training and validation snapshots (d = 8, 50 epochs). Train and validation reconstruction losses.*

### Figure 5 — Pipeline diagram

![Figure 5: Pipeline](../figures/fig05_pipeline_diagram.png)

*Figure 5: End-to-end pipeline. TFIM snapshots → VAE → frozen φ → Ridge linear probe on XXZ. Baselines: random-φ, zz_raw, symmetry_structure. Paired bootstrap (B=5000, α=0.01) yields the Strong Negative classification. E02 (minimum_sst) is BLOCKED.*

### Figure 6 — Arms comparison

![Figure 6: Arms comparison](../figures/fig06_arms_comparison.png)

*Figure 6: Comparison of the two snapshot arms (primary_raw vs sign_invariant). The gauge-sign ablation rescues φ relative to random-φ but not relative to zz_raw or symmetry_structure. Only the primary arm satisfies the comparison-wise Strong Negative AND criterion.*

## 4.7 Gate status

| Gate | Status | Items |
|------|--------|-------|
| A — Config & Data Integrity | PASS | 8/8 |
| B — Training Invariants | PASS | 14/14 |
| C — Analysis Invariants | PASS | 15/15 |
| D — Unit Tests | PASS | 5/5 |
| E — Integration Tests | PASS (5/6) | E02 BLOCKED |

**Total: 47/48 items PASS.**

**E02 BLOCKED:** `minimum_sst` threshold unresolved (`get_minimum_sst()` returns `None`). Documented as a specification gap, not a failure.

---

*Q-CAUSE — EXP-01*  
*© 2026 Samir Baladi · Ronin Institute / Rite of Renaissance*
