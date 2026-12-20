# EXP-03 — Research Exploration (OPEN)

**Status:** OPEN — no research question committed.
**Date opened:** 2026-12-19
**Prerequisites:** EXP-01 (complete), EXP-02 (complete)
**Locked protocol:** none
**Release commitment:** none (v0.3.0 not committed)

---

## Purpose

This directory is the organizational scaffold for EXP-03.

EXP-03 is at the **exploration** stage. The research question is
**not yet selected**. No Hamiltonian pair, observable, transfer
strategy, system size, or locked protocol has been approved.

See `research/exploration.md` for the candidate questions (Q1–Q9)
and the explicit non-commitments.

---

## Structure

```

exp03/
├── README.md                    # this file
├── config/                      # (empty) locked protocol — not yet
├── data/                        # (empty) generated data — not yet
├── artifacts/                   # (empty) derived artifacts — not yet
├── src/                         # (empty) source modules — not yet
├── tests/                       # (empty) acceptance tests — not yet
└── research/
├── exploration.md           # candidate questions (Q1–Q9)
├── checklist_v0_0.md        # draft checklist (unlocked placeholder)
├── test_matrix_v0_0.md      # draft test matrix (unlocked placeholder)
└── runs_log.md              # run tracker (empty)

```

---

## Status

| Component | Status | Note |
|---|---|---|
| Research question | **OPEN** | Q1–Q9 candidates; none selected |
| Locked protocol | **none** | `config/` empty |
| Source modules | **none** | `src/` empty |
| Tests | **none** | `tests/` empty |
| Data | **none** | `data/` empty |
| Artifacts | **none** | `artifacts/` empty |
| Runs | **none** | `research/runs_log.md` empty |

---

## Non-commitments

Per `research/exploration.md` §7:

- No approved Hamiltonian pair.
- No approved observable.
- No approved transfer strategy.
- No approved system size.
- No locked protocol.
- No implementation schedule.
- No v0.3.0 release commitment.

---

## Next steps

1. Select a research question (or develop a new one).
2. Draft a locked protocol (`config/exp03_locked.yaml`).
3. Draft a pre-execution checklist (`research/checklist_v1_0.md`).
4. Draft a test matrix (`research/test_matrix_v1_0.md`).
5. Implement modules (`src/`) + tests (`tests/`).
6. Execute runs, log in `research/runs_log.md`.

Until step 1 is complete, this directory remains a **scaffold only**.

---

**Version:** 0.0.0-dev (scaffold)
**Author:** Samir Baladi
