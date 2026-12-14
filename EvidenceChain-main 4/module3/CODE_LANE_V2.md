# Code Lane V2 for Module 2 and Module 3

## Scope

This document describes the current implementation contract for the Module 2 + Module 3 "code lane" as it exists in this repository today.

If this file conflicts with `README.md`, `AGENTS.md`, or older notes such as `module3/CLAUDE.md`, treat the Python code as the source of truth and this file as the code-aligned explanation of that behavior.

The relevant producers are:

- `module2/pipeline.py`
- `module2/path_a_extractor.py`
- `module2/path_b_extractor.py`
- `module2/docs_enricher.py`
- `module2/doc_code_linker.py`
- `module2/code_inventory.py`
- `module2/code_claims.py`
- `module3/layer1_rule_extractor.py`
- `module3/layer2_llama_extractor.py`
- `module3/layer3_needs_review.py`
- `module3/extraction_merger.py`
- `module3/pipeline.py`
- `module3/schemas.py`

## Reality Check

The current code lane differs from the older high-level summaries in a few important ways.

1. Module 2 does not only consume `mechanisms.jsonl`.
   It prefers `workspace/<chain>/docs/<chain>_claims.jsonl` when present and only falls back to `*_mechanisms.jsonl`.

2. Module 2 has two operating modes.
   The default mode is "rules-first" from doc claims into symbols.
   The `--code-first` mode builds code inventory and code-origin claims first, then optionally links doc claims back onto those symbols.

3. `symbols.jsonl` is much richer than the README-era schema.
   It includes claim-linking metadata, usage facts, call edges, provenance flags, and extraction hints.

4. Module 3 currently contains two distinct lanes.
   The extraction lane produces `*_extractions.jsonl`.
   The semantic graph lane produces the layered graph artifacts such as `*_canonical_symbols.jsonl`, `*_role_labels.jsonl`, and `*_mechanism_summary.jsonl`.

5. `*_mechanism_graphs.jsonl` is still written, but it is a compatibility artifact assembled after the layered outputs.
   It is not the only Module 3 output and should not be treated as the sole source of truth for the graph pipeline.

## Workspace Contract

All chain-local artifacts live under:

```text
workspace/<chain>/
  docs/
  cache/
  repos/
  indices/
```

For the code lane, the key docs artifacts are:

### Module 1 seed artifacts consumed by Module 2

- `<chain>_mechanisms.jsonl`
- `<chain>_claims.jsonl`

### Module 2 artifacts

- `<chain>_code_inventory.jsonl`
- `<chain>_symbols.jsonl`
- `<chain>_code_claims.jsonl`
- `<chain>_linked_claims.jsonl`
- `<chain>_docs_only_claims.jsonl`
- `<chain>_code_only_claims.jsonl`
- `<chain>_all_claims.jsonl`

Module 2 also writes cache artifacts used by Module 3:

- `workspace/<chain>/cache/const_index.json`
- structural cache files produced by `structural_cache.py`

### Module 3 extraction lane artifact

- `<chain>_extractions.jsonl`

### Module 3 semantic graph lane artifacts

- `<chain>_canonical_symbols.jsonl`
- `<chain>_role_labels.jsonl`
- `<chain>_relation_edges.jsonl`
- `<chain>_relation_hypotheses.jsonl`
- `<chain>_lineage_paths.jsonl`
- `<chain>_mechanism_summary.jsonl`
- `<chain>_review_queue.jsonl`
- `<chain>_training_examples.jsonl`
- `<chain>_verification_ready.jsonl`
- `<chain>_mechanism_graphs.jsonl`

## Stage Map

### Stage M2.0: Seed loading

Producer: `module2/pipeline.py`

Behavior:

- Load `*_claims.jsonl` if it exists.
- Otherwise load `*_mechanisms.jsonl`.
- If mechanisms are loaded, bridge them into canonical claims with `module1.claims.build_claims_from_mechanisms(...)`.

Meaning:

- Current Module 2 logic is claim-centric, not bare-mechanism-centric.
- Downstream matching and grouping generally expect claim-like records with `claim_id`, `claim_shape`, `comparison_mode`, and related fields.

### Stage M2.1: Code discovery and symbol generation

Producers:

- `module2/path_a_extractor.py` for `cosmos_sdk` and `substrate`
- `module2/path_b_extractor.py` for `unknown`
- `module2/code_inventory.py` in code-first mode

Behavior:

- Framework is fingerprinted from the repo.
- Path A uses deterministic extraction and can emit matched symbols plus unmatched placeholders.
- Path B uses keyword search plus semantic ranking.
- Code-first mode treats the code inventory itself as `symbols.jsonl`.

Core outputs:

- `*_symbols.jsonl`
- `cache/const_index.json`
- structural cache artifacts

### Stage M2.2: Claim linking and claim synthesis

Producers:

- `module2/docs_enricher.py`
- `module2/doc_code_linker.py`
- `module2/claims_bridge.py`
- `module2/code_claims.py`

Behavior:

- Enrich symbols with primary and candidate doc claim links.
- Synthesize code-origin claims from symbols.
- Build unified claim sets for downstream consumers.

Core outputs:

- `*_code_claims.jsonl`
- `*_linked_claims.jsonl`
- `*_docs_only_claims.jsonl`
- `*_code_only_claims.jsonl`
- `*_all_claims.jsonl`

### Stage M3.A: Extraction lane

Producers:

- `module3/layer1_rule_extractor.py`
- `module3/layer2_llama_extractor.py`
- `module3/layer3_needs_review.py`
- `module3/extraction_merger.py`

Behavior:

- For symbols that already carry Path A lineage or value information, the pipeline can pass them through as layer `0`.
- Otherwise:
  - Layer `1` uses regex and deterministic parsers.
  - Layer `2` uses LLaMA with a +-10 line snippet.
  - Layer `3` emits explicit `NEEDS_REVIEW`.

Output:

- `*_extractions.jsonl`

### Stage M3.B: Semantic graph lane

Producer: `module3/pipeline.py`

Behavior:

1. Load `*_symbols.jsonl` and `*_claims.jsonl`
2. Load or rebuild structural artifacts
3. Group symbols into mechanism candidates
4. Classify evidence types
5. Infer semantic roles
6. Trace const chains, call graphs, and data flow
7. Build function entities, typed edges, process edges, and processes
8. Canonicalize symbols
9. Build role labels, relation edges, lineage paths, mechanism summaries, review queue, training examples, verification-ready units
10. Assemble compatibility `mechanism_graphs`

Outputs:

- layered artifacts in `module3/schemas.py`
- compatibility `*_mechanism_graphs.jsonl`

## Actual Current Record Shapes

The sections below intentionally describe the current live record shapes rather than the older minimal schemas.

### Claims family

Used in:

- `*_claims.jsonl`
- `*_linked_claims.jsonl`
- `*_docs_only_claims.jsonl`
- `*_code_claims.jsonl`
- `*_code_only_claims.jsonl`
- `*_all_claims.jsonl`

Representative shape:

```json
{
  "claim_id": "064b89a893a8ae3f",
  "mechanism_id": "de721ed8-11ec-4e31-a6f5-31be9ab17208",
  "claim_origin": "docs",
  "mechanism_origin": "docs",
  "blockchain_name": "polkadot",
  "rule_id": "Polkadot Transaction Fee Calculation::base_fee",
  "rule_name": "Polkadot Transaction Fee Calculation",
  "mechanism_name": "Polkadot Transaction Fee Calculation",
  "description": "Calculates transaction fees based on base fee, transaction size, and computational complexity.",
  "rule_type": "transaction",
  "parameters": [
    {
      "name": "base_fee",
      "value": null,
      "unit": null,
      "code_hint": ["fee"]
    }
  ],
  "expected_behavior": "Fees are calculated based on the three components.",
  "related_code_hint": ["fee", "components"],
  "semantic_tags": ["fee", "transaction"],
  "governance_changeable": false,
  "evidence_text": "...",
  "confidence": 1.0,
  "needs_review": false,
  "claim_scope": "behavior",
  "claim_text": "Polkadot Transaction Fee Calculation::base_fee -> Fees are calculated based on the three components.",
  "claim_subject": "base_fee",
  "claim_relation": "describes",
  "claim_object_text": "Fees are calculated based on the three components.",
  "doc_value": null,
  "doc_unit": null,
  "value_type": "unknown",
  "claim_shape": "other",
  "mutability_hint": "unknown",
  "comparison_mode": "semantic_only",
  "doc_seed_terms": ["Polkadot Transaction Fee Calculation", "base_fee"],
  "expected_symbol_kinds": ["const", "storage", "config", "fn"],
  "expected_value_shape": "none"
}
```

Notes:

- Linked and unified claim files may additionally include `matched_symbol*` fields, `link_score`, `link_breakdown`, `alias_hits`, and `match_explanation`.
- Code-origin claims use the same broad schema family but set `claim_origin="code"` and usually have synthetic descriptions and evidence text.

### Symbols

Primary producer:

- Module 2

Representative shape:

```json
{
  "symbol_id": "substrate\\frame\\transaction-storage\\src\\lib.rs::DEFAULT_RETENTION_PERIOD",
  "rule_id": "default_retention_period",
  "param_name": "DEFAULT_RETENTION_PERIOD",
  "rule_name": "DEFAULT_RETENTION_PERIOD",
  "rule_type": "other",
  "unit": "other",
  "doc_value": null,
  "symbol": "DEFAULT_RETENTION_PERIOD",
  "framework": "substrate",
  "file": "substrate\\frame\\transaction-storage\\src\\lib.rs",
  "line": 61,
  "raw_value": "100800",
  "lineage": "HARDCODED",
  "confidence": 0.7,
  "label_source": "code_first",
  "training_candidate": true,
  "needs_extraction": false,
  "claim_origin": "code",
  "mechanism_origin_hint": "code",
  "candidate_source": "code_first",
  "discovery_source": "code_first",
  "used_in_functions": ["integrity_test", "default"],
  "usage_facts": [
    {"function": "integrity_test", "context": "definition_only", "line": 270}
  ],
  "call_edges": [
    {
      "caller": "integrity_test",
      "callee": "DEFAULT_RETENTION_PERIOD.into",
      "file": "substrate\\frame\\transaction-storage\\src\\lib.rs"
    }
  ],
  "linked_claim_ids": [],
  "primary_claim_id": null,
  "linked_doc_claim_ids": [],
  "primary_doc_claim_id": null,
  "assigned_doc_claim_ids": []
}
```

Notes:

- `symbols.jsonl` is both discovery output and the handoff into Module 3.
- In code-first mode, `*_code_inventory.jsonl` and `*_symbols.jsonl` are written from the same inventory data.
- Some records have `raw_value=null` and `needs_extraction=true`, which is the signal for the extraction lane to continue working.

### Extractions

Primary producer:

- Module 3 extraction lane

Actual shape:

```json
{
  "rule_id": "CODE_ONLY::ActiveEra",
  "param_name": "ActiveEra",
  "doc_value": null,
  "symbol": "ActiveEra",
  "framework": "substrate",
  "raw_value": null,
  "lineage": "GOVERNANCE_DYNAMIC",
  "extraction_layer": 0,
  "file": "substrate\\frame\\staking-async\\src\\pallet\\mod.rs",
  "line": 575,
  "confidence": 0.55,
  "onchain_query": true,
  "label_source": "code_first",
  "training_candidate": false,
  "rule_name": "ActiveEra",
  "rule_type": "other",
  "unit": "other",
  "needs_extraction": true,
  "discovery_source": "code_first"
}
```

Notes:

- Current extraction records contain more than the older minimal schema.
- Layer labels are:
  - `0`: passthrough
  - `1`: rule-based
  - `2`: llama
  - `3`: needs_review
- `onchain_query=true` is the bridge into the later normalization/on-chain verification path.

### Canonical symbol records

Producer:

- `module3/pipeline.py`

Schema source:

- `module3/schemas.py -> CanonicalSymbolRecord`

Fields:

- `symbol_id`
- `canonical_name`
- `symbol_kind`
- `language`
- `module_path`
- `raw_names`
- `decl`
- `references`
- `canonicalization_signals`
- `is_cross_file`
- `canonicalization_confidence`

### Role labels

Schema source:

- `module3/schemas.py -> RoleLabelRecord`

Fields:

- `symbol_id`
- `canonical_name`
- `role`
- `role_candidates`
- `role_features`
- `evidence`
- `teacher_signals`
- `final_confidence`
- `needs_review`

### Relation edges and hypotheses

Schema source:

- `module3/schemas.py -> RelationEdgeRecord`

Fields:

- `edge_id`
- `src_symbol`
- `dst_symbol`
- `relation`
- `relation_candidates`
- `direction`
- `operation`
- `path_type`
- `control_context`
- `scope_context`
- `structural_features`
- `evidence`
- `teacher_signals`
- `final_confidence`
- `needs_review`

Notes:

- `relation_edges.jsonl` currently stores the explicit evidence subset.
- `relation_hypotheses.jsonl` stores the non-explicit subset.

### Lineage paths

Schema source:

- `module3/schemas.py -> LineagePathRecord`

Fields:

- `lineage_id`
- `target_symbol`
- `target_name`
- `origin_chain`
- `path_summary`
- `origin_type`
- `path_files`
- `path_hops`
- `evidence`
- `final_confidence`
- `needs_review`

### Mechanism summary

Schema source:

- `module3/schemas.py -> MechanismSummaryRecord`

Fields:

- `mechanism_id`
- `mechanism_type`
- `mechanism_pattern`
- `title`
- `summary`
- `symbols`
- `relations`
- `lineage_refs`
- `control_profile`
- `evidence`
- `rule_alignment`
- `final_confidence`
- `needs_review`

### Review queue

Schema source:

- `module3/schemas.py -> ReviewQueueRecord`

Fields:

- `review_id`
- `review_type`
- `priority`
- `target_ref`
- `issue`
- `candidate_scores`
- `suggested_action`
- `evidence`
- `status`

### Training examples

Schema source:

- `module3/schemas.py -> TrainingExampleRecord`

Fields:

- `train_id`
- `task_type`
- `input`
- `label`
- `teacher`
- `supervision_level`
- `human_verified`

### Verification-ready records

Schema source:

- `module3/schemas.py -> VerificationReadyRecord`

Fields:

- `verification_unit_id`
- `rule_id`
- `rule_text`
- `matched_mechanisms`
- `matched_symbols`
- `evidence_bundle`
- `normalized_logic`
- `verification_status`
- `support_confidence`
- `needs_review`

### Compatibility mechanism graphs

Producer:

- `module3/pipeline.py -> assemble_mechanism_graph(...)`

This file is intentionally broader and more denormalized than `mechanism_summary.jsonl`.

It includes:

- doc claim snapshot
- node buckets such as `parameters`, `runtime_states`, `structural`, `semantic`
- raw `nodes`
- `entities`
- `const_chain`
- `graph_basis`
- `call_graph`
- `data_flow`
- `typed_edges`
- `process_edges`
- `processes`
- `analysis_summary`
- `analysis_flags`

This is useful for compatibility and debugging, but the smaller layered artifacts are easier to train on and validate independently.

## Control-Flow Summary

The current end-to-end code lane is:

```text
Module 1
  mechanisms.jsonl
  -> optional claims bridge
  -> claims.jsonl

Module 2
  claims.jsonl or mechanisms.jsonl
  + repo clone/index/fingerprint
  -> code inventory / symbols
  -> doc linking
  -> code claims
  -> all_claims
  -> const index + structural cache

Module 3 extraction lane
  symbols.jsonl
  + repo source
  -> extractions.jsonl

Module 3 semantic graph lane
  symbols.jsonl
  + claims.jsonl
  + structural cache
  -> canonical_symbols
  -> role_labels
  -> relation_edges / relation_hypotheses
  -> lineage_paths
  -> mechanism_summary
  -> review_queue
  -> training_examples
  -> verification_ready
  -> mechanism_graphs
```

## Operational Invariants

1. `claims.jsonl` is the preferred Module 2 semantic seed.
2. `symbols.jsonl` is the primary handoff between Module 2 and Module 3.
3. `all_claims.jsonl` is useful for downstream unified verification, but `module3/pipeline.py` currently reads `claims.jsonl`, not `all_claims.jsonl`.
4. The extraction lane and semantic graph lane are both active Module 3 responsibilities.
5. `mechanism_graphs.jsonl` is compatibility output, not a replacement for the layered artifacts.
6. Module 3 writes to `docs/` when possible and falls back to `codex_outputs/` only if the docs directory is not writable.

## Practical Use

When debugging a chain run, the fastest checkpoints are:

1. `*_claims.jsonl`
2. `*_symbols.jsonl`
3. `*_extractions.jsonl`
4. `*_canonical_symbols.jsonl`
5. `*_relation_edges.jsonl`
6. `*_mechanism_summary.jsonl`
7. `*_verification_ready.jsonl`

If these seven files exist and have reasonable counts, the code lane is usually healthy enough to inspect the deeper outputs.
