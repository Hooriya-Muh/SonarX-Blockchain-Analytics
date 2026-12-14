# Module 3 Re-Architecture

## Goal
Rebuild Module 3 as a layered semantic graph pipeline that reconstructs protocol mechanisms from code evidence instead of emitting a single mixed summary artifact.

## Principles
- GraphCodeBERT is a teacher representation layer, not the reasoning engine.
- Cross-file reasoning is handled by canonicalization, graph construction, relation typing, lineage assembly, and mechanism extraction.
- Evidence must survive every stage with file and line spans.
- Seed-guided expansion is preferred over full-project global inference.

## Stages
1. Ingest
2. Canonicalization
3. Structural Graph Build
4. Candidate Generation
5. Representation
6. Structured Classification
7. Lineage Assembly
8. Mechanism Extraction
9. Packaging

## Layered Outputs
- `*_canonical_symbols.jsonl`
- `*_role_labels.jsonl`
- `*_relation_edges.jsonl`
- `*_lineage_paths.jsonl`
- `*_mechanism_summary.jsonl`
- `*_review_queue.jsonl`
- `*_training_examples.jsonl`
- `*_verification_ready.jsonl`

## Compatibility
The legacy `*_mechanism_graphs.jsonl` output remains available for downstream consumers while the layered outputs become the new source of truth.
