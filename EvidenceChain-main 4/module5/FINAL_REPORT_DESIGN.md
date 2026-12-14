# Module 5 Final Report Design

## Goal

Module 5 should produce a final, evidence-grounded protocol report that allows a human reader to understand:

- how the blockchain operates,
- which mechanisms control each operational flow,
- which values are actually confirmed,
- and which conclusions are still limited by incomplete evidence.

The design must keep a strict separation between:

- structured evidence records,
- structured conclusions,
- and the final human-readable report.

## Final Output Set

### 1. `mechanism_dossiers.jsonl`

Purpose:

- one detailed mechanism explanation per top-level mechanism
- canonical source for detailed mechanism sections in the final report

Unit:

- 1 top-level mechanism summary = 1 dossier record

Required fields:

- `dossier_id`
- `mechanism_id`
- `title`
- `mechanism_type`
- `mechanism_pattern`
- `business_summary`
- `technical_summary`
- `operational_role`
- `inputs`
- `guards`
- `state_updates`
- `confirmed_values`
- `verification_status`
- `coverage`
- `confidence`
- `needs_review`
- `evidence_basis`

`evidence_basis` must include provenance:

- summary artifact and id
- normalized artifact and id
- claim ids
- code evidence spans
- explicit matched values

### 2. `protocol_conclusions.json`

Purpose:

- hold chain-level conclusions in a structured, reviewable form
- make every final-report conclusion traceable back to mechanisms and values

Unit:

- one conclusion record per major operating claim

Required fields:

- `conclusion_id`
- `title`
- `conclusion_text`
- `scope`
- `supported_by_dossiers`
- `supported_by_mechanisms`
- `supported_by_values`
- `supported_by_outputs`
- `confidence`
- `limitations`

### 3. `protocol_report.md`

Purpose:

- final business-facing report
- combines conclusions and detailed mechanism sections in one document

The report is not a separate reasoning layer. It is a rendering layer over:

- `mechanism_dossiers.jsonl`
- `protocol_conclusions.json`

## Report Structure

Recommended order:

1. Executive Summary
2. Operating Model
3. Core Operational Flows
4. Confirmed Quantitative Signals
5. Mechanism Details
6. Verification Posture
7. Current Limits
8. Bottom Line

## Mechanism Detail Section Format

Every mechanism section in `protocol_report.md` should include:

- mechanism id and title
- what the mechanism does
- why it matters operationally
- key inputs / states / guards / updates
- confirmed values
- evidence basis

Recommended markdown shape:

```md
### mech_000028 — EpochDuration configures SkippedEpochs

**What it does**
...

**Operational role**
...

**Inputs / states**
- ...

**Confirmed values**
- ...

**Evidence basis exmable**
- dossier_id: `dossier_mech_000028`
- summary_id: `mech_000028`
- normalized_id: `substrate_frame_babe__epoch`
- claim_ids: `...`
- code_spans:
  - `substrate/frame/babe/src/lib.rs:128`
```

## Traceability Rule

Every material statement in the final report must be traceable to one of:

- a mechanism dossier field,
- a protocol conclusion field,
- or a cited source output embedded in `evidence_basis`.

No free-floating narrative should appear in the report without an identifiable basis.

## Rendering Rule

The final report should not invent new facts.

Rendering logic may:

- compress,
- reorder,
- and restate

but it may not:

- create new values,
- reinterpret uncertain values as confirmed,
- or hide mismatches.

## Business-Level Writing Rule

The final report should sound natural and executive-ready, but every paragraph should remain evidence-backed.

Good:

- "Epoch progression is controlled by staged configuration state, including `NextEpochConfig` and `PendingEpochConfigChange`."

Bad:

- "The chain is highly optimized and robust."

unless the evidence bundle explicitly supports that claim.
