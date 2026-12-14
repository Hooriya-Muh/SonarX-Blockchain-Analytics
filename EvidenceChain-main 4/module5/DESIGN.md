# Module 5 Design

## Scope

This design targets the current `workspace/polkadot/docs` artifacts, where:

- `polkadot_mechanism_graphs.jsonl` contains 658 raw mechanism groups
- `polkadot_normalized.jsonl` contains 658 normalized mechanism-group records
- `polkadot_mechanism_summary.jsonl` contains 41 distilled, report-worthy mechanisms

The key design decision is:

- `mechanism_summary.jsonl` is the canonical reporting unit
- `mechanism_graphs.jsonl` and `normalized.jsonl` are supporting evidence layers

In other words, Module 5 should report 41 top-level mechanisms, not 658 raw groups.

## Problem

The current Module 5 mixes two incompatible layers:

- summary-driven reporting (`mechanism_summary`)
- graph-driven auditing (`mechanism_graphs` and `normalized`)

This creates three issues:

1. `mechanism_summary.mechanism_id` and `normalized.mechanism_id` should not be joined directly
2. output counts disagree across files because they are built from different units
3. legacy claim/rule-centric scripts (`assembler.py`, `report.py`) do not match the current mechanism-centric pipeline

## Canonical Inputs

Required:

- `workspace/{chain}/docs/{chain}_mechanism_summary.jsonl`
- `workspace/{chain}/docs/{chain}_all_claims.jsonl`
- `workspace/{chain}/docs/{chain}_normalized.jsonl`

Optional support:

- `workspace/{chain}/docs/{chain}_mechanism_graphs.jsonl`

## Canonical Outputs

Primary:

- `workspace/{chain}/docs/{chain}_evidence_chain.jsonl`
- `workspace/{chain}/docs/{chain}_audit_report.jsonl`
- `workspace/{chain}/reports/{chain}_mechanisms.md`

Compatibility output:

- `workspace/{chain}/docs/{chain}_mechanism_analysis.jsonl`

## Canonical Unit

One `mechanism_summary` record maps to one final evidence-chain record.

This means:

- `evidence_chain.jsonl` count should equal `mechanism_summary.jsonl` count
- report sections should equal `mechanism_summary.jsonl` count

For `polkadot`, the expected top-level output count is 41.

## Pipeline Phases

### Phase 1: Load

Load:

- summary records
- all claims
- normalized records
- optional graph records

Build:

- `claims_by_id`
- `summary_records`
- `normalized_records`

### Phase 2: Match Summary to Normalized

Do not join by `mechanism_id`.

Instead, match each summary record to the best normalized record using:

1. overlap in `linked_claim_ids`
2. overlap in symbol names
3. exact symbol-set match
4. number of resolved `code_value` fields
5. number of populated `onchain_value` fields
6. smallest claim-count delta

This produces:

- `normalized_match`
- `normalized_match_score`

### Phase 3: Build Evidence Record

For each summary record, assemble:

- mechanism metadata from summary
- documentation evidence from claims
- structural code evidence from summary
- resolved parameter values from normalized
- on-chain evidence from normalized
- verification summary from normalized

### Phase 4: Build Audit Record

Create a compact review-oriented row with:

- verdict
- consistency
- review flags
- counts of parameter/runtime/structural evidence
- working principle

This output is for triage, not for full narrative reporting.

### Phase 5: Render Markdown

Render one section per evidence-chain record with:

- title
- type and pattern
- coverage
- documentation evidence
- code evidence
- resolved parameters
- on-chain evidence
- verification status

## Target Evidence-Chain Schema

Recommended fields:

- `mechanism_id`
- `title`
- `mechanism_type`
- `mechanism_pattern`
- `summary`
- `symbols`
- `relations`
- `doc_claims`
- `doc_claim_count`
- `code_evidence`
- `code_evidence_count`
- `resolved_parameters`
- `resolved_parameter_count`
- `onchain_evidence`
- `onchain_evidence_count`
- `normalized_mechanism_id`
- `normalized_match_score`
- `verification_status`
- `matched_claim_count`
- `mismatched_claim_count`
- `rpc_status`
- `coverage`
- `final_confidence`
- `needs_review`

## Target Audit-Report Schema

Recommended fields:

- `chain`
- `mechanism_id`
- `title`
- `mechanism_type`
- `coverage`
- `verification_status`
- `review_required`
- `working_principle`
- `doc_claim_count`
- `resolved_parameter_count`
- `onchain_evidence_count`
- `audit_flags`

## Legacy Status

The following files are legacy and should not define the canonical design:

- `module5/assembler.py`
- `module5/evidence_chain.py`
- `module5/report.py`

They are rule/claim-oriented, while the current pipeline is mechanism-oriented.

## Implementation Plan

Step 1:

- add a preview builder that assembles one summary record into the new target shape

Step 2:

- move matching logic into a reusable helper

Step 3:

- refactor `module5/pipeline.py` to build evidence-chain rows from summary records only

Step 4:

- rebuild `audit_report.jsonl` from evidence-chain rows instead of raw graph rows

Step 5:

- retire or clearly mark legacy entry points

## Acceptance Criteria

- `polkadot_evidence_chain.jsonl` contains 41 rows
- each row is traceable to one summary mechanism
- each row shows which normalized record was matched
- report sections and evidence-chain rows have equal counts
- audit report is derived from the same canonical unit
