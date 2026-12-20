# EXP-03 — Research Exploration

**Status:** Open exploration
**Date:** 2026-12-19
**Prerequisites:** EXP-01 and EXP-02 complete
**Version:** No release commitment

## 1. Purpose

This document explores possible research questions for EXP-03.

It does not define or commit to an experiment.

Zero-shot transfer is one candidate, not an approved direction.

No Hamiltonian pair, observable, protocol, or experimental
configuration is selected at this stage.

## 2. Established work

| Experiment | Research focus | Status |
|---|---|---|
| EXP-01 | Latent representation transfer from TFIM to XXZ | Complete — Strong negative |
| EXP-02 | Measurement-basis interventions and transfer effects | Complete — H3 primary positive |

## 3. Open research directions

Each candidate is classified by level:

- **Primary research question** — a distinct scientific question for EXP-03.
- **Experimental extension** — a variation or scaling of an existing question.
- **Methodological validation** — a robustness or replication check.

### Q1 — Zero-shot transfer
**[Primary research question]**

Can a model trained on one Hamiltonian family predict a matched
observable in another family without target-side training?

*Note on M_AF²*: The observable M_AF² is mathematically well-defined
and measurable in TFIM. The issue is not definability — it is whether
the Ridge relationship learned on TFIM carries physical meaning and
whether that relationship transfers to XXZ, where the phase structure
and Hamiltonian differ.

### Q2 — System-size scaling
**[Experimental extension]**

Do the observed transfer properties persist when system size changes
(e.g., N = 16 sparse ED, N = 20 DMRG)?

### Q3 — Multi-family transfer
**[Primary research question]**

Does training across multiple Hamiltonian families improve
transfer to an unseen family?

### Q4 — Fine-tuning versus frozen transfer
**[Primary research question]**

How does adaptation on the target system change transfer behavior?

### Q5 — Adaptive measurement
**[Primary research question]**

Can data-dependent measurement-basis selection change transferability?

### Q6 — Hamiltonian perturbations
**[Primary research question]**

How do disorder, noise, or parameter perturbations affect
latent structure and observable extraction?

### Q7 — Architecture dependence
**[Experimental extension / Methodological validation]**

How sensitive are transfer findings to representation architecture?

### Q8 — Replication and robustness
**[Methodological validation]**

Do EXP-01 and EXP-02 findings persist across seeds,
system sizes, and alternative configurations?

### Q9 — Mechanism attribution under Hamiltonian shifts
**[Primary research question]**

Which physical or information-theoretic changes account for
changes in observable extractability under Hamiltonian shifts?

This is distinct from "does the model transfer?" It asks **why**
transferability changes when the environment changes — connecting
Hamiltonian parameter changes, physical structure, latent
representation, and observable extractability.

## 4. Central exploration focus

EXP-01 tested whether transfer occurs.
EXP-02 showed that measurement-basis interventions change the
transfer contrast stably (H3 primary positive).

What has **not** been tested directly is:

> Which physical or information-theoretic mechanism makes
> transferability change when the environment changes?

This question is not adopted as EXP-03. It is placed at the center
of exploration alongside Q1–Q8, because it is directly tied to the
Q-CAUSE program name — *Quantum Causal Attribution Under Shifting
Environments*.

## 5. Candidate classification

Candidates are not ranked. They belong to different levels and may
combine — a primary research question may use a methodological
validation as a condition, or an experimental extension may test
a primary question at a new scale.

## 6. Exploration criteria

A future EXP-03 question should:

1. Address an unresolved scientific question.
2. Be distinct from EXP-01 and EXP-02.
3. Have a falsifiable hypothesis.
4. Permit interpretable positive or negative results.
5. Have a defensible physical and methodological design.
6. Be feasible with justified computational resources.
7. Contribute to the Q-CAUSE research objective.

## 7. Explicit non-commitments

- No approved Hamiltonian pair.
- No approved observable.
- No approved transfer strategy.
- No approved system size.
- No locked protocol.
- No implementation schedule.
- No v0.3.0 release commitment.

## 8. Decision

**Status: OPEN**

The research question for EXP-03 remains undecided.

Possible outcomes:

- Select one candidate.
- Develop a new research question.
- Combine compatible research directions.
- Close Q-CAUSE at v0.2.0 without EXP-03.

