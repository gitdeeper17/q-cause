# EXP-03 — RUN-03 Report: C1 (PR vs MSE)

**Version:** 1.0
**Date:** 2026-12-20
**Status:** COMPLETE
**Predecessors:** RUN-01 (A1 + A2 characterization), RUN-02 (B1 + B2 cross-b_te)
**Successor:** pending decision

---

## Scope

RUN-03 executes **C1** from the analysis scope:

> **C1:** Effective dimension vs MSE
> **Method:** Descriptive scatter and co-variation analysis
> **Outputs:** per `(config, b_tr, b_te)`: PR paired with MSE (where available)

**Literal quote** from `exp03/config/exp03_locked.yaml` (lines 241–257):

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

## Method

Recomputation: none.

· PR is read verbatim from exp03/artifacts/effective_dim.json.
· MSE is read verbatim from exp02/artifacts/tau/mse_grid.json.
· Join key: (config, b_tr, b_te) — matched across both files.
· condition is retained from mse_grid.json — never derived, never inferred.
· Byte-level copy — no atol, no np.allclose.

No new training, no snapshot generation, no probe recomputation.

---

## Inputs (frozen)

Artefact Path SHA-256
MSE grid exp02/artifacts/tau/mse_grid.json 224404b0cfbe22b24f26e79d1b65dd2bcb657d260403d2771e8ab5c9caa94292
Effective dim exp03/artifacts/effective_dim.json 73e37652b0851fef025faac6866e45f82af1d705ab6df151ec2d216e9769e089
Protocol exp03/config/exp03_locked.yaml b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159

All three verified before execution. Verified again after execution (Gate A3, A5).

---

## Outputs

Artefact Path Size Count SHA-256
c1_pr_mse_pairs.json exp03/artifacts/c1_pr_mse_pairs.json ~26 KB 80 rows 21bac828c209bdeb4864c69c51927bf1277bb7593a86f60dcab04983cd35c967
c1_pr_mse_pairs.csv exp03/artifacts/c1_pr_mse_pairs.csv ~7 KB 80 rows + header 986bad36eb2d600d4e31b6758cfd2cb830bf6a6ef27b14f9c975114d975d972b
run_03_manifest.json exp03/artifacts/run_03_manifest.json ~1.5 KB 1 07c6eb6d5dac1dc62e1294d968672b1b3915f512f0adcccee115e96112eca153

---

## Coverage

Element Count
Conditions 3 (S_to_S, S_to_T, T_to_T)
Condition/config pairs 5
Unique configs 3 (tfim_1.50, xxz_2.25, xxz_2.50)
Unique (config, b_tr, b_te) tuples 48
b_tr values 4 (Z, X, Y, rot)
b_te values 4 (Z, X, Y, rot)
Total pairs 80

Breakdown by condition

Condition Configs Rows
S_to_S tfim_1.50 16
S_to_T xxz_2.25, xxz_2.50 32
T_to_T xxz_2.25, xxz_2.50 32
Total 5 condition/config pairs 80

Breakdown by config

Config Appears in conditions Rows is_unique_config
tfim_1.50 S_to_S 16 true
xxz_2.25 S_to_T, T_to_T 32 false
xxz_2.50 S_to_T, T_to_T 32 false

---

## ⚠️ Non-independence (explicit)

n = 80 rows ≠ n = 80 independent observations.

· 3 unique configs only.
· xxz_2.25 and xxz_2.50 appear in both S_to_T and T_to_T — same PR per (config, b_tr, b_te), different MSE.
· PR is shared across conditions per (config, b_tr, b_te): 48 unique PR values for 80 rows.
· Any pooled association is NOT an independent estimate.
· No statistical inference is permitted.

---

## Descriptive observations (per condition, no inference)

S_to_S — 16 rows, 1 config (tfim_1.50)

· PR range: descriptive only (see CSV).
· MSE range: descriptive only (see CSV).
· No pooled association with S_to_T or T_to_T.

S_to_T — 32 rows, 2 configs (xxz_2.25, xxz_2.50)

· PR is shared with T_to_T per (config, b_tr, b_te).
· MSE differs from T_to_T per (config, b_tr, b_te).
· No pooled association with S_to_S or T_to_T.

T_to_T — 32 rows, 2 configs (xxz_2.25, xxz_2.50)

· PR is shared with S_to_T per (config, b_tr, b_te).
· MSE differs from S_to_T per (config, b_tr, b_te).
· No pooled association with S_to_S or S_to_T.

Overall descriptive ranges (no inference)

Statistic PR MSE
min 1.022134 0.00023201
max 4.878534 0.56698420
median 3.390762 0.14341525

These are descriptive summaries of the 80 values. They are NOT statistical estimates. They are NOT correlated. No p-values, no significance, no causal claims.

---

## Constraints honored

· ✅ Diagnostic descriptive association only
· ✅ No p-values
· ✅ No significance claims
· ✅ No causal claims
· ✅ No predictive claims
· ✅ No thresholds applied
· ✅ No pooling across conditions
· ✅ S_to_T and T_to_T never merged in a single association
· ✅ xxz_2.25 / xxz_2.50 kept distinct per condition (never merged)
· ✅ No recomputation of PR (read from effective_dim.json)
· ✅ No recomputation of MSE (read from mse_grid.json)
· ✅ Byte-level copy (no atol)
· ✅ No modification to exp03_locked.yaml (SHA-256 unchanged)
· ✅ No modification to frozen artifacts (mse_grid.json, effective_dim.json, distributions.json, b1_comparison.json, b2_pr_comparison.json, run_01_manifest.json, run_02_manifest.json)
· ✅ No re-execution of RUN-01 or RUN-02
· ✅ No modification to EXP-01 or EXP-02
· ✅ No snapshot generation
· ✅ No VAE retraining
· ✅ No atol — exact byte-level values
· ✅ n = 80 rows ≠ n = 80 independent observations — documented

---

## Gates

Gate A — Scope & Determinism

Test Result
A1 — run_03_scope.md exists ✅
A2 — C1 literal text quoted (lines 241–257) ✅
A3 — Protocol SHA-256 unchanged ✅
A4 — Determinism (double run → byte-identical) ✅
A5 — Inputs unchanged ✅

5/5 PASSED.

Gate B — Coverage & Integrity

Test Result
B1 — n_pairs == 80 ✅
B2 — n_unique_configs == 3 ✅
B3 — xxz shared PR / different MSE across S_to_T/T_to_T ✅
B4 — PR matches effective_dim.json byte-level ✅
B5 — MSE matches mse_grid.json byte-level ✅
B6 — No NaN / inf ✅
B7 — Frozen artifacts unchanged ✅

7/7 PASSED.

Gate C — Output Schema

Test Result
C1 — Allowed fields only ✅
C2 — No forbidden fields ✅
C3 — CSV readable, 80 rows + header ✅
C4 — Manifest hashes match ✅
C5 — runs_log.md updated with RUN-03 → DONE ✅
C6 — Report contains all constraints + coverage_caveat ✅

6/6 PASSED.

Total: 18/18 PASSED.

---

## Artifacts Integrity

Artefact SHA-256
exp03_locked.yaml (input, unchanged) b6194b454d85d739af8829425aa42f723036f78eaab407b21956cc32c282e159
mse_grid.json (input, unchanged) 224404b0cfbe22b24f26e79d1b65dd2bcb657d260403d2771e8ab5c9caa94292
effective_dim.json (input, unchanged) 73e37652b0851fef025faac6866e45f82af1d705ab6df151ec2d216e9769e089
c1_pr_mse_pairs.json (output) 21bac828c209bdeb4864c69c51927bf1277bb7593a86f60dcab04983cd35c967
c1_pr_mse_pairs.csv (output) 986bad36eb2d600d4e31b6758cfd2cb830bf6a6ef27b14f9c975114d975d972b
run_03_manifest.json (output) 07c6eb6d5dac1dc62e1294d968672b1b3915f512f0adcccee115e96112eca153

All hashes verified against the manifest.

---

## Limitations

· Descriptive only. No hypothesis test. No inference. No p-values. No significance. No causal claim.
· Non-independence. 80 rows ≠ 80 independent observations. 3 unique configs only.
· No pooled association. Any pooled estimate would violate the coverage caveat.
· No new evidence. RUN-03 introduces no new experimental data. It re-presents frozen PR and frozen MSE under the C1 protocol scope.
· Coverage caveat carried verbatim from exp03_locked.yaml — see Scope section above.
· No predictive claim. MSE and PR are reported; no model is fit; no prediction is made.

---

## Anomaly — `runs_log.md` status

**Finding.** Commit `4be00cf` (RUN-02) message states that `runs_log.md` was
updated:

> runs_log.md:
> - RUN-02 → DONE (39/39)
> - run_02_report.md → DONE

**The commit message stated that `runs_log.md` had been updated, but
inspection of the committed tree confirmed that the file was unchanged.**

### Verification

| Check | Result |
|---|---|
| `git log --follow -- exp03/research/runs_log.md` | last commit = `6e089b5` (RUN-01); `4be00cf` not listed |
| `git show --stat 4be00cf` | 6 files changed; `runs_log.md` **not** among them |
| `git show 4be00cf -- exp03/research/runs_log.md` | empty diff |
| `git show 6e089b5 -- exp03/research/runs_log.md` | 3 lines changed (RUN-01 report pending → DONE) |
| `runs_log.md` before this commit | RUN-01 state only — no RUN-02, no RUN-03 |

### Scope of the anomaly

- **Isolated to RUN-02 (`4be00cf`).**
- RUN-01 (`6e089b5`) updated `runs_log.md` correctly (3-line change, RUN-01 report marked DONE).
- No unknown commit has touched `runs_log.md`.
- No unexpected files in `git status` at time of verification.

### Root cause

The runs_log update script in the RUN-02 session failed on a `str.replace`
assertion (the anchor string was not found in the file). The subsequent
`git add` / `git commit` proceeded on an unchanged `runs_log.md`. The commit
message recorded the intended update, but the file content was not modified.
The failure was not observed at commit time because `git commit` succeeded
(it does not require that added files differ).

### Resolution

- No history rewrite.
- No amend.
- No rebase.
- `4be00cf` remains unchanged on `origin/main`.
- `runs_log.md` is fully updated in the RUN-03 commit with RUN-01, RUN-02, and RUN-03 entries.

---

## Next

Pending decision. No successor RUN is committed by RUN-03.

Options:

· RUN-04 — if a locked analysis remains
· Release — if EXP-03 is ready for packaging
· Audit — independent verification of EXP-03 outputs

---

Author: Samir Baladi
Date: 2026-12-20
