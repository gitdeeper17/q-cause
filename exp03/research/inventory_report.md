# EXP-03 — Artifact Inventory Report

**Version:** 1.0
**Date:** 2026-12-20
**Status:** COMPLETE
**Scope:** Read-only inventory of EXP-01 and EXP-02 artifacts
available for EXP-03.

---

## 1. Scope

This inventory characterizes the artifacts available for EXP-03
before any protocol is locked. It is a read-only pass over existing
EXP-01 and EXP-02 artifacts.

**No new experiments, no VAE training, no snapshot generation, no
modification of frozen artifacts.**

The inventory's purpose is to answer, with evidence:

1. What physical observables are available, at what granularity?
2. What φ representations exist, in what structure?
3. What snapshot data exist, in what structure?
4. What transfer metrics exist, and which are valid per the RUN-05
   audit?
5. Which cross-comparisons are identifiable under the encoder
   structure?
6. Which questions can be answered from existing artifacts, and
   which require new data?

---

## 2. Inputs

| Artifact | Path | Count | Status |
|---|---|---:|---|
| `φ` NPZ | `exp02/artifacts/phi/{b_tr}/{family}/{cid}.npz` | 64 | ✅ |
| Snapshot NPZ | `exp02/data/snapshots/{b_te}/{cid}.npz` | 64 | ✅ |
| `raw_ref` observables | `exp01/data/raw_ref/*.npz` | 16 | ✅ |
| VAEs | `exp02/artifacts/vae_phi/*.pt` | 8 | ✅ |
| MSE grid | `exp02/artifacts/tau/mse_grid.json` | 80 | ✅ |
| τ point estimates | `exp02/artifacts/tau/tau_point.json` | 60 | ✅ |
| H3 primary | `exp02/artifacts/tau/h3/h3_primary.json` | 6 | ✅ |
| RUN-05 audit record | `exp02/research/run_05_report.md` §"Audit Record" | — | ✅ |

---

## 3. Inventory 1 — φ Representations

### 3.1 File structure

- **Path:** `exp02/artifacts/phi/{b_tr}/{family}/{cid}.npz`
- **Grouping:** 4 `b_tr` × 2 families × 16 configs (5 TFIM + 11 XXZ) = **64 NPZ**
- **Group counts:**
  - `(X, tfim): 5`, `(X, xxz): 11`
  - `(Y, tfim): 5`, `(Y, xxz): 11`
  - `(Z, tfim): 5`, `(Z, xxz): 11`
  - `(rot, tfim): 5`, `(rot, xxz): 11`

### 3.2 NPZ keys and shapes

Each NPZ contains:

| Key | Shape | Dtype | Meaning |
|---|---|---|---|
| `phi_Z` | `(2000, 8)` | float32 | φ for test basis Z |
| `phi_X` | `(2000, 8)` | float32 | φ for test basis X |
| `phi_Y` | `(2000, 8)` | float32 | φ for test basis Y |
| `phi_rot` | `(2000, 8)` | float32 | φ for test basis rot |
| `b_tr` | scalar | str | training basis |
| `family` | scalar | str | `tfim` or `xxz` |
| `config_id` | scalar | str | e.g. `tfim_0.50`, `xxz_2.25` |
| `seed` | scalar | uint64 | extraction seed |
| `n_snapshots` | scalar | int64 | 2000 |
| `latent_dim` | scalar | int64 | 8 |
| `source_vae` | scalar | str | e.g. `Z_tfim.pt` |

**Total φ matrices:** 64 NPZ × 4 matrices = **256 φ matrices**, each
`(2000, 8) float32`.

### 3.3 φ definition (from source)

`φ` is the **encoder posterior mean μ** for each input snapshot,
extracted in `eval()` mode:

```python
# run_03_extract_phi.py
with torch.no_grad():
    mu, _ = model.encoder(x)
return mu.cpu().numpy()
```

Consequence: variation across φ vectors reflects variation in
encoder outputs across measurement snapshots, not stochastic
sampling from the latent posterior. Posterior log-variance is
not included in the stored representation artifacts.

3.4 Structural note: b_tr vs b_te

· b_tr (training basis) determines the encoder (VAE).
· b_te (test basis) determines the input snapshots fed to
  that encoder.
· Each NPZ contains 4 φ matrices (phi_Z, phi_X, phi_Y,
  phi_rot) — one per test basis — produced by the same encoder
  (source_vae).

This is the key structure for identifiability:

· Comparing phi_Z vs phi_X within one NPZ is valid
  (same encoder, same latent space).
· Comparing phi_Z across different NPZs with different b_tr
  is not valid (different encoders, different latent spaces).

---

4. Inventory 2 — Snapshots

4.1 File structure

· Path: exp02/data/snapshots/{b_te}/{cid}.npz
· Grouping: 4 bases × 16 configs = 64 NPZ
· No errors — all files consistent.

4.2 Basis summary

Basis Files Configs Shape Dtype
Z 16 16 (2000, 12) int8
X 16 16 (2000, 12) int8
Y 16 16 (2000, 12) int8
rot 16 16 (2000, 12) int8
Total 64 16 — —

4.3 NPZ keys

Key Meaning
snapshots (2000, 12) int8, values ∈ {-1, +1}
config_id e.g. tfim_0.50
family tfim or xxz
param_name h or delta
param_value float
basis Z, X, Y, or rot
seed generation seed
n_shots 2000
N 12
energy_ref reference ground-state energy

Metadata consistency: metadata basis == directory basis for all
64 files. 0 mismatches.

---

5. Inventory 3 — Physical Reference Observables

5.1 File structure

· Path: exp01/data/raw_ref/*.npz
· Total: 16 NPZ (5 TFIM + 11 XXZ)

5.2 Available observables (per config)

Key Shape Meaning
model scalar tfim or xxz
N scalar 12
param_name scalar h or delta
param_value scalar float
solver scalar lanczos
energy scalar reference ground-state energy E₀
maf2_ref scalar reference M_AF²
zz_nn_ref scalar reference nearest-neighbor ZZ correlation
magnetization scalar reference magnetization
admitted_for_sampling scalar bool True for all 16

5.3 Full table

Config h / Δ E₀ maf2_ref zz_nn_ref mag
tfim_0.50 0.50 -12.7626 0.005242 +0.9342 2.14e-10
tfim_0.90 0.90 -14.6151 0.019107 +0.7314 3.78e-14
tfim_1.00 1.00 -15.3226 0.024866 +0.6384 8.33e-16
tfim_1.10 1.10 -16.1420 0.030383 +0.5493 1.00e-14
tfim_1.50 1.50 -20.0646 0.043529 +0.3574 5.21e-15
xxz_0.00 0.00 -15.4548 0.166667 -0.4147 -4.55e-18
xxz_0.25 0.25 -16.7718 0.194994 -0.4628 -3.04e-18
xxz_0.50 0.50 -18.2291 0.230194 -0.5085 8.10e-18
xxz_0.75 0.75 -19.8219 0.273918 -0.5533 -4.05e-18
xxz_1.00 1.00 -21.5496 0.327636 -0.5986 -2.31e-18
xxz_1.25 1.25 -23.4145 0.391709 -0.6449 -5.78e-18
xxz_1.50 1.50 -25.4194 0.464139 -0.6917 4.63e-18
xxz_1.75 1.75 -27.5637 0.540065 -0.7374 -1.39e-17
xxz_2.00 2.00 -29.8405 0.613149 -0.7796 1.85e-17
xxz_2.25 2.25 -32.2359 0.678191 -0.8163 1.85e-17
xxz_2.50 2.50 -34.7322 0.732770 -0.8469 1.85e-17

Granularity: all observables are configuration-level scalars
— one value per config, not per snapshot.

---

6. Inventory 4 — MSE Grid

· Path: exp02/artifacts/tau/mse_grid.json
· Total: 80 values
· Structure: mse_grid[condition][config_id][b_tr][b_te] = MSE

6.1 Coverage

Condition Configs b_tr × b_te MSE count
S_to_S 1 (tfim_1.50) 4 × 4 16
S_to_T 2 (xxz_2.25, xxz_2.50) 4 × 4 32
T_to_T 2 (xxz_2.25, xxz_2.50) 4 × 4 32
Total 5 — 80

6.2 What MSE measures

```python
MSE_m = (1/S) Σ_i (maf2_ref − ŷ_{m,i})²
```

where:

· maf2_ref = single scalar per configuration.
· ŷ_{m,i} = Ridge prediction from snapshot i's φ.
· S = 2000 snapshots.

Consequence: MSE measures how tightly the probe's snapshot-level
predictions cluster around the configuration's scalar reference
value. It does not measure an independent per-snapshot physical
quantity.

6.3 Measurement caveat

The Ridge probe is trained on phi_Z (training-basis φ) and
tested on phi_{b_te} (test-basis φ) for each (b_tr, b_te)
pair. The probe is not re-trained when b_te changes.

Consequence: MSE(cid, b_tr, b_te) measures the compatibility
of phi_{b_te} with a probe trained on phi_Z — not the
information content of phi_{b_te} itself.

---

7. Inventory 5 — τ Point Estimates

· Path: exp02/artifacts/tau/tau_point.json
· Total: 60 values
· Structure: tau_point[condition][config_id][estimand][basis]

7.1 Estimands

Estimand Definition Role
tau_test_S_to_S / tau_test_S_to_T / tau_test_T_to_T MSE(Z,Z) − MSE(Z,b) Primary, condition-specific
tau_train_S_to_T MSE(Z,Z) − MSE(b,Z) Secondary (historical name)
tau_aligned MSE(Z,Z) − MSE(b,b) Secondary
tau_interaction MSE(b,Z) + MSE(Z,b) − MSE(Z,Z) − MSE(b,b) Secondary

Note on tau_train_S_to_T: historical name in the implementation.
Despite the suffix, the value is computed per condition from that
condition's own MSE grid. It does not apply only to S_to_T.

7.2 Coverage

· 5 held-out configs across 3 conditions.
· 4 estimands per config.
· 3 bases (X, Y, rot) — Z is excluded (τ_test(Z) = 0 by
  definition).

7.3 Validity (from RUN-05 audit)

Output Status
Point estimates (all estimands) VALID
tau_test bootstrap CIs VALID
tau_aligned bootstrap CIs VALID
tau_train bootstrap CIs INVALID
tau_interaction bootstrap CIs INVALID

See §11 for the full validity matrix.

---

8. Inventory 6 — H3 Primary

· Path: exp02/artifacts/tau/h3/h3_primary.json
· Structure: h3_primary[contrast][config_id][basis][field]
· Contrast: S_to_T_vs_T_to_T
· Configs: xxz_2.25, xxz_2.50
· Bases: X, Y, rot (Z excluded)

8.1 Values

Config Basis H3 point Bonferroni CI Classification
xxz_2.25 X 0.02740 [0.02220, 0.03274] Positive
xxz_2.25 Y 0.02816 [0.02273, 0.03365] Positive
xxz_2.25 rot 0.01539 [0.00982, 0.02084] Positive
xxz_2.50 X 0.03741 [0.03147, 0.04367] Positive
xxz_2.50 Y 0.03733 [0.03101, 0.04348] Positive
xxz_2.50 rot 0.02005 [0.01383, 0.02659] Positive

6/6 Positive after Bonferroni.

8.2 Scope

· Operational claim only: τ_test is strictly higher in S_to_T
  than in T_to_T on the shared held-out configurations, across
  measurement bases X, Y, rot.
· Not a mechanism claim.
· Not a generalization claim beyond the two XXZ configurations
  tested.
· Exploratory H3 contrasts (S_to_S vs S_to_T, S_to_S vs
    T_to_T) are deferred — held-out configs are disjoint.

---

9. Basis Rotation Convention

The four measurement bases are produced by applying explicit state
transformations before Z-basis measurement.

9.1 Operational table

b_te Transformation applied to state Effective observable U† Z U
Z Identity Z
X U_Y(π/2) = exp(−i π Y / 4) −X
Y U_X(π/2) = exp(−i π X / 4) −Y
rot U_Y(π/4) = exp(−i π Y / 8) (Z − X)/√2

9.2 Implementation-vs-documentation mismatch

rotation.py documents the convention as O(θ) = cos θ Z + sin θ X,
but the state transformation actually applied in
run_01_generate_all_bases.py is U(θ) |ψ⟩ (not U†(θ) |ψ⟩).
Consequently the effective observable is:

```
U† Z U = cos θ Z − sin θ X
```

not U Z U† = cos θ Z + sin θ X.

The test test_rotation_convention_45_deg in test_rotation.py
verifies the positive-sign convention (cos θ Z + sin θ X). The
test test_wrong_sign_convention_fails explicitly rejects the
negative-sign convention. But these tests verify the function
verify_convention, not the actual RUN-01 execution path.

9.3 Consequences

Does NOT affect:

· Numerical results of EXP-02 (data generated by actual execution;
  statistical comparisons compare conditions from that execution).
· MSE, τ, bootstrap results.
· H3 primary (compares tau_test across b_te, all from same
  execution).
· Axis identity for X and Y (rotation by π/2 gives −X / −Y,
  which are the same axes as X / Y).

Affects:

· Physical interpretation of rot — operational axis is
  (Z − X)/√2, not (Z + X)/√2.
· Sign convention for any observable reconstructed directly from
  snapshots (e.g., mean(snapshot) in X basis = −⟨X⟩).
· Any analysis that depends on the sign of measurement outcomes,
  particularly rank-based statistics.

Not re-executed, not modified: EXP-02 outputs, snapshots, VAEs,
φ, MSE, τ, bootstrap. This is a documentation-only caveat.

---

10. Structural Constraints

10.1 Identifiability

· Latent coordinates cannot be compared across different VAEs.
  Different b_tr → different encoder → different latent space
  (up to rotation, scaling, permutation).
· Valid comparisons:
  · Within one NPZ: phi_Z vs phi_X vs phi_Y vs phi_rot
    (same encoder).
  · Across configs with same (b_tr, family): same encoder.
  · Scalar invariants (effective dim, MI) can be compared across
    encoders; coordinates cannot.
· Invalid comparisons:
  · Coordinates of phi from different b_tr.
  · Coordinates of phi across families.

10.2 Pseudo-replication

· maf2_ref, energy, zz_nn_ref, magnetization are
  configuration-level scalars (16 values total).
· 2000 snapshots per config do not constitute 2000 independent
  physical observations of maf2_ref.
· The independent unit for physical inference is the config
  (5 TFIM + 11 XXZ = 16).

10.3 Coverage asymmetry

· S_to_S held-out: 1 config (tfim_1.50).
· S_to_T held-out: 2 configs (xxz_2.25, xxz_2.50).
· T_to_T held-out: 2 configs (xxz_2.25, xxz_2.50).
· S_to_S held-out is disjoint from S_to_T / T_to_T held-out.
· S_to_T and T_to_T share the same held-out configs but use
  different VAEs (Z_tfim vs Z_xxz).

10.4 H3 coverage

· H3 primary covers 2 XXZ configs × 3 bases = 6 contrasts.
· H3 does not cover S_to_S (disjoint held-out).
· H3 does not cover Z basis (τ_test(Z) = 0 by definition).

---

11. Validity Matrix (from RUN-05 Audit)

Output Status Notes
mse_grid.json VALID 80 values
tau_point.json (point estimates) VALID All estimands
tau_test bootstrap CIs VALID —
tau_aligned bootstrap CIs VALID —
tau_train bootstrap CIs EXCLUDED Implementation error
tau_interaction bootstrap CIs EXCLUDED Propagated from tau_train
h3_primary.json VALID Independent audit
φ NPZ VALID —
Snapshot NPZ VALID —
raw_ref observables VALID —
VAEs VALID —

Error detail (from RUN-05 audit record):

```python
# Incorrect
phi_int = phi_ZZ

# Required representation for the defined estimand
phi_int = phi_all[cid][b]["Z"]
```

tau_train distributions affected directly. tau_interaction
affected indirectly (derived from tau_train).

---

12. Feasible vs Non-Feasible Analyses

12.1 Feasible (from existing artifacts, no new data)

# Question Data Identifiability
A1 Distribution of φ per (config, b_tr, b_te) φ (256 matrices) ✅
A2 Effective dimension of φ φ ✅
A3 φ carries physical info? (MI with observables at config level) φ + raw_ref ✅
B1 Distribution of φ across b_te (within one NPZ) φ (4 matrices) ✅
B2 Effective dim across b_te φ ✅
B3 MI(φ_{b_te}, φ_{b_te'}) — same encoder φ ✅
C1 Effective dim vs MSE φ + mse_grid ✅ (diagnostic)
C2 MI(φ, y_hat) vs MSE φ + y_hat + mse_grid ✅ (diagnostic)
C3 Distribution of φ across configs vs MSE φ + mse_grid ✅ (diagnostic)

12.2 Non-feasible (require new data or new training)

# Question Reason
N1 MI(φ, maf2_ref) per snapshot maf2_ref scalar — pseudo-replication
N2 Compare φ coordinates across b_tr Identifiability (different encoders)
N3 Compare φ coordinates across families Identifiability
N4 tau_train bootstrap CIs Invalid (RUN-05 audit)
N5 tau_interaction bootstrap CIs Invalid (RUN-05 audit)
N6 S_to_S vs S_to_T Disjoint held-out configs
N7 S_to_S vs T_to_T Disjoint held-out configs
N8 Re-train probe for b_te Not in EXP-02

---

13. Decision

Based on this inventory:

1. No exp03_locked.yaml is created at this stage.
2. The following analyses are feasible without new data:
   · §12.1 (A1–A3, B1–B3, C1–C3).
3. The following analyses require new data or new training:
   · §12.2 (N1–N8).
4. The following outputs are excluded from use:
   · tau_train bootstrap CIs.
   · tau_interaction bootstrap CIs.
5. The following caveats are documented:
   · φ = encoder μ (not z).
   · Operational basis: X → −X, Y → −Y, rot → (Z−X)/√2.
   · Pseudo-replication: config-level observables, not snapshot-level.
   · Identifiability: no cross-encoder coordinate comparison.

Next step: Design EXP-03 analysis scope based on §12.1, then draft
exp03_locked.yaml.

---

Author: Samir Baladi
Date: 2026-12-20
