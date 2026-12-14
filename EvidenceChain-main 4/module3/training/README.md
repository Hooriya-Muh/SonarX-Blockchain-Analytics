# Module 3 Training Plan

## Goal
Train lightweight classifiers that help Module 3 convert `symbols.jsonl` candidates into interpretable code evidence without relying on LLaMA by default.

The training pipeline focuses on three supervised tasks:

1. `evidence_type`
   - `scalar_parameter`
   - `runtime_state`
   - `structural_presence`
   - `semantic_rule`
   - `unknown`

2. `route`
   - `passthrough`
   - `rpc_only`
   - `regex_extract`
   - `needs_review`
   - `llama_fallback`

3. `mechanism_relatedness`
   - binary `same_mechanism` scorer for symbol pairs
   - intended as a lightweight student model for Module 3 hybrid grouping

4. `relation_label`
   - multiclass process-edge classifier
   - intended as a lightweight student model for Module 3 process relation typing

## Label Strategy
The first version uses weak labels generated from existing pipeline outputs.

### Evidence-Type Labels
- `claim_shape=runtime_state` -> `runtime_state`
- `claim_shape in {behavior_rule, distribution_rule}` -> `semantic_rule`
- numeric / simple literal `raw_value` present -> `scalar_parameter`
- state-like names (`Active*`, `Current*`, `*Era`, `*Session*`, `*Index*`, `*Keys`, `*Indices`) -> `runtime_state`
- list/struct-like on-chain shape -> `structural_presence`
- docs-seeded unresolved claims -> `semantic_rule`
- otherwise -> `unknown`

### Route Labels
- `extraction_layer=3` or `grounding_status=needs_review` -> `needs_review`
- `extraction_layer=2` -> `llama_fallback`
- `extraction_layer=1` -> `regex_extract`
- `scalar_parameter + raw_value present` -> `passthrough`
- `runtime_state + onchain_query=true` -> `rpc_only`
- `extraction_layer=0` -> `passthrough`

These labels are intentionally bootstrapped from existing outputs. After the first pass, a small reviewed set should replace weak labels for higher-value classes.

## Training Pipeline
### Input
- `workspace/{chain}/docs/{chain}_symbols.jsonl`
- `workspace/{chain}/docs/{chain}_extractions.jsonl` when available
- `workspace/{chain}/docs/{chain}_normalized.jsonl` when available

### Step 1: Dataset Build
Script: `module3/training/dataset_builder.py`

Produces one JSONL row per symbol candidate with:
- raw candidate metadata
- merged extraction / normalized hints
- training text
- weak `evidence_type_label`
- weak `route_label`

### Step 2: Evidence-Type Model
Script: `module3/training/train_models.py`

Current baseline:
- `TF-IDF + LogisticRegression`

Reason:
- cheap to iterate
- works with small weakly-labeled data
- gives a fast baseline before investing in CodeBERT fine-tuning

### Step 3: Route Model
Script: `module3/training/train_models.py`

Current baseline:
- `DictVectorizer + LogisticRegression`

Features:
- `symbol`
- `file`
- `lineage`
- `framework`
- `candidate_source`
- `docs_seeded`
- `has_raw_value`
- `onchain_query`
- `structural_relevance`
- `graph_hops`
- weak `evidence_type_label`

### Step 4: One-Command Training
Script: `module3/training/pipeline.py`

Runs:
1. dataset build
2. evidence-type model training
3. route model training
4. mechanism relatedness dataset build
5. mechanism relatedness student training
6. relation dataset build
7. relation student training
8. artifact write

## Outputs
Default artifact directory: `module3/training/artifacts/`

Files:
- `dataset.jsonl`
- `evidence_type_model.pkl`
- `route_model.pkl`
- `mechanism_dataset.jsonl`
- `mechanism_relatedness_model.pkl`
- `relation_dataset.jsonl`
- `relation_model.pkl`
- `metrics.json`

## Usage
Build dataset only:

```powershell
python -m module3.training.dataset_builder --chains polkadot polkadot_quickdebug
```

Train models on an existing dataset:

```powershell
python -m module3.training.train_models --dataset module3/training/artifacts/dataset.jsonl
```

Run the full training pipeline:

```powershell
python -m module3.training.pipeline --chains polkadot polkadot_quickdebug
```

Build only the mechanism relatedness dataset:

```powershell
python -m module3.training.mechanism_dataset_builder --chains polkadot
```

Train only the mechanism relatedness student:

```powershell
python -m module3.training.train_relatedness_student --dataset module3/training/artifacts/mechanism_dataset.jsonl
```

Build the relation label dataset:

```powershell
python -m module3.training.relation_dataset_builder --chains polkadot
```

Label relation rows with CodeBERT teacher:

```powershell
python -m module3.training.codebert_teacher_labeler --dataset module3/training/artifacts/relation_dataset.jsonl
```

Train a CodeBERT relation classifier directly on relation rows:

```powershell
python -m module3.training.train_codebert_relation_teacher --dataset module3/training/artifacts/relation_dataset.jsonl --artifacts-dir module3/training/artifacts/codebert_relation
```

Train the relation student:

```powershell
python -m module3.training.train_relation_student --dataset module3/training/artifacts/relation_dataset.jsonl
```

## Integration Plan For Module 3
At inference time, Module 3 should evolve toward:

1. `Context Harvest`
2. `Evidence-Type Prediction`
3. `Route Prediction`
4. selective execution:
   - `passthrough`
   - `rpc_only`
   - `regex_extract`
   - optional `llama_fallback`
   - `needs_review`

This keeps Path A / Path B candidate generation separate, but makes Module 3 source-agnostic once a candidate record exists.

## Future Upgrade Path
Once reviewed labels accumulate, replace the TF-IDF evidence-type model with a CodeBERT classifier.

Recommended order:
1. keep the route and relatedness student lightweight
2. use CodeBERT teacher labeling for relation rows and distill into `relation_model.pkl`
2a. or train `codebert_relation_model/` directly when GPU is available
3. upgrade evidence-type to CodeBERT when reviewed labels accumulate
4. optionally use CodeBERT only as a fallback teacher for ambiguous mechanism pairs
