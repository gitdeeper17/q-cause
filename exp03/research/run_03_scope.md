# EXP-03 — RUN-03 Scope: C1 (PR vs MSE)

**Version:** 1.0
**Date:** 2026-12-20
**Status:** LOCKED — ready for execution
**Protocol:** `exp03/config/exp03_locked.yaml` v1.0
**Protocol SHA-256:** `b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159`

---

## 1. C1 — Literal protocol text

Quoted verbatim from `exp03_locked.yaml` (lines 241–257):

```yaml
C1:
  description: "Effective dimension vs MSE"
  method: "Descriptive scatter and co-variation analysis"
  outputs:
    - per (config, b_tr, b_te): PR paired with MSE (where available)
  coverage_caveat: |
    MSE coverage is NOT uniform. Specifically:
    - S_to_S: 1 held-out config (tfim_1.50)
    - S_to_T: 2 held-out configs (xxz_2.25, xxz_2.50)
    - T_to_T: 2 held-out configs (xxz_2.25, xxz_2.50)
    The 5 held-out configs across 3 conditions do NOT yield 5
    independent data points per condition. Statistical tests
    are NOT claimed. No p-values, no significance claims.
  note: |
    C1 is a diagnostic co-variation description, not a
    confirmatory test. No statistical inference is drawn from
    the coverage.
```

No interpretation. Execution follows this text.

---

2. Inputs (frozen, read-only)

Artefact Path SHA-256
MSE grid exp02/artifacts/tau/mse_grid.json 224404b0cfbe22b24f26e79d1b65dd2bcb657d260403d2771e8ab5c9caa94292
Effective dim exp03/artifacts/effective_dim.json 73e37652b0851fef025faac6866e45f82af1d705ab6df151ec2d216e9769e089
Protocol exp03/config/exp03_locked.yaml b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159

Verified before execution. No recomputation of PR or MSE.

Input structures (verified)

mse_grid.json — 4-level nesting:

```
condition → config → b_tr → b_te → float MSE
```

· 3 conditions: S_to_S, S_to_T, T_to_T
· 5 condition/config pairs: (S_to_S, tfim_1.50), (S_to_T, xxz_2.25), (S_to_T, xxz_2.50), (T_to_T, xxz_2.25), (T_to_T, xxz_2.50)
· 4 b_tr × 4 b_te = 16 per pair
· Total: 80 MSE values

effective_dim.json — 3-level nesting:

```
config → b_tr → b_te → {PR, eigenvalues}
```

· 16 configs × 4 b_tr × 4 b_te = 256 entries
· Coverage of 3 held-out configs verified: 3 × 16 = 48 unique PR values

Join key

(config, b_tr, b_te) — matched across both files.
condition retained from mse_grid.json — never derived, never inferred.

Result: 80 rows = 5 condition/config pairs × 4 b_tr × 4 b_te.

---

3. Output schema

3.1 c1_pr_mse_pairs.json

```json
{
  "metadata": {
    "run": "RUN-03",
    "experiment": "EXP-03",
    "analysis": "C1",
    "protocol_version": "1.0",
    "protocol_sha256": "b6194b45...e159",
    "sources": {
      "mse_grid.json": {
        "path": "exp02/artifacts/tau/mse_grid.json",
        "sha256": "224404b0...4292"
      },
      "effective_dim.json": {
        "path": "exp03/artifacts/effective_dim.json",
        "sha256": "73e37652...e089"
      }
    },
    "n_pairs": 80,
    "n_unique_configs": 3,
    "n_condition_config_pairs": 5,
    "n_unique_config_btr_bte": 48,
    "conditions": ["S_to_S", "S_to_T", "T_to_T"],
    "configs_unique": ["tfim_1.50", "xxz_2.25", "xxz_2.50"],
    "note": "PR is shared per (config, b_tr, b_te) across conditions. 5 condition/config pairs yield 80 rows but only 48 unique (config, b_tr, b_te) tuples. n=80 rows != n=80 independent observations. No statistical inference."
  },
  "pairs": [
    {
      "pair_index": 0,
      "condition": "S_to_S",
      "config": "tfim_1.50",
      "b_tr": "Z",
      "b_te": "Z",
      "pr": 1.0778273768793538,
      "mse": 0.0005345595723367058,
      "is_unique_config": true
    }
  ]
}
```

3.2 c1_pr_mse_pairs.csv

```
pair_index,condition,config,b_tr,b_te,pr,mse,is_unique_config
```

3.3 Allowed fields (exhaustive)

Metadata: run, experiment, analysis, protocol_version, protocol_sha256, sources, n_pairs, n_unique_configs, n_condition_config_pairs, n_unique_config_btr_bte, conditions, configs_unique, note

Pairs: pair_index, condition, config, b_tr, b_te, pr, mse, is_unique_config

No other fields permitted.

3.4 Forbidden fields (schema-enforced)

· p_value, p, pval, p_adj, pval_adj
· ci, ci_low, ci_high, confidence_interval, credible_interval
· correlation, r, r_squared, r2, pearson, spearman, kendall
· significant, sig, is_significant, significance
· effect_size, cohens_d, eta_squared
· causal, causal_claim, causal_effect
· bonferroni, fdr, multiple_comparison
· threshold, threshold_p

---

4. Analytical constraints

4.1 Non-independence (explicit)

· 80 rows ≠ 80 independent observations.
· 3 unique configs only: tfim_1.50, xxz_2.25, xxz_2.50.
· 5 condition/config pairs: xxz_2.25 and xxz_2.50 appear in both S_to_T and T_to_T.
· PR is shared per (config, b_tr, b_te) across conditions.
· 48 unique (config, b_tr, b_te) tuples yield 48 unique PR values.
· 80 MSE values (one per row).
· Any pooled association is NOT an independent estimate. No statistical inference permitted.

4.2 Condition separation

· Results MUST be presented per condition.
· S_to_T and T_to_T MUST NOT be pooled in a single unconstrained association.
· S_to_S MUST NOT be pooled with either.
· xxz_2.25 and xxz_2.50 are distinct entries per condition (never merged).

4.3 Status of C1

· Diagnostic descriptive association only.
· No p-values.
· No significance claims.
· No causal claims.
· No predictive claims.
· No thresholds applied.

4.4 Source preservation

· PR read from effective_dim.json — not recomputed.
· MSE read from mse_grid.json — not recomputed.
· Byte-identical values (no atol, no np.allclose — direct copy).
· No modification to mse_grid.json, effective_dim.json, or exp03_locked.yaml.
· No modification to distributions.json, b1_comparison.json, b2_pr_comparison.json, run_01_manifest.json, run_02_manifest.json.
· No re-execution of RUN-01 or RUN-02.
· No modification to EXP-01 or EXP-02.

---

5. Gates

Gate A — Scope & Determinism (5)

· A1 — run_03_scope.md exists and contains all constraints above.
· A2 — C1 literal text (lines 241–257) quoted in run_03_scope.md.
· A3 — exp03_locked.yaml SHA-256 = b6194b45...e159 (unchanged).
· A4 — Running RUN-03 twice yields byte-identical c1_pr_mse_pairs.json.
· A5 — Input artifacts unchanged: mse_grid.json SHA-256 = 224404b0...4292, effective_dim.json SHA-256 = 73e37652...e089.

Gate B — Coverage & Integrity (7)

· B1 — n_pairs == 80 (5 condition/config × 16).
· B2 — n_unique_configs == 3 (tfim_1.50, xxz_2.25, xxz_2.50).
· B3 — xxz_2.25 and xxz_2.50 appear in both S_to_T and T_to_T with same PR and different MSE.
· B4 — PR values match effective_dim.json exactly (byte-level, no atol).
· B5 — MSE values match mse_grid.json exactly (byte-level, no atol).
· B6 — No NaN or inf in pr or mse.
· B7 — No modification to frozen artifacts (SHA-256 verified).

Gate C — Output Schema (6)

· C1 — JSON contains only allowed fields (metadata + pairs).
· C2 — No forbidden field present in JSON (recursive search).
· C3 — CSV readable, 80 data rows + 1 header.
· C4 — Manifest with SHA-256 for each output + input SHAs.
· C5 — runs_log.md updated with RUN-03 → DONE.
· C6 — Report contains all constraints + coverage_caveat from protocol.

---

6. Planned files

File Type Purpose
exp03/research/run_03_scope.md new this file
exp03/src/run_03_pr_mse.py new implementation
exp03/tests/test_run_03.py new Gates A/B/C
exp03/artifacts/c1_pr_mse_pairs.json new 80 rows
exp03/artifacts/c1_pr_mse_pairs.csv new 80 rows (human-readable)
exp03/artifacts/run_03_manifest.json new manifest
exp03/research/run_03_report.md new report
exp03/research/runs_log.md modified RUN-03 → DONE

No-modification list (frozen)

· exp03/config/exp03_locked.yaml
· exp03/artifacts/distributions.json
· exp03/artifacts/effective_dim.json
· exp03/artifacts/b1_comparison.json
· exp03/artifacts/b2_pr_comparison.json
· exp03/artifacts/run_01_manifest.json
· exp03/artifacts/run_02_manifest.json
· exp03/src/run_01_*.py, run_02_*.py
· exp03/tests/test_run_01.py, test_run_02.py
· exp02/**
· exp01/**

---

7. Execution order

1. run_03_scope.md (this file)
2. exp03/src/run_03_pr_mse.py
3. exp03/tests/test_run_03.py
4. pytest — Gates A/B/C
5. RUN-03 execution → artifacts
6. run_03_report.md
7. runs_log.md update
8. review diff
9. local commit (no push)

No push without explicit subsequent decision.

---

Author: Samir Baladi
Date: 2026-12-20
