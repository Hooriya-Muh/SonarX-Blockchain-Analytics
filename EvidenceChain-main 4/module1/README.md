# Module 1 — Rule Ingestion

Converts **any PoS blockchain documentation URL** into structured mechanism records.
The pipeline is fully blockchain-agnostic — `--blockchain-name` is only used as a file prefix.

Output is saved to `workspace/{blockchain_name}_mechanisms.json`.

---

## Quick Start

```bash
# 1. Get a tunnel URL from Google Colab (run ollama_connect.ipynb)

# 2. Run the pipeline with any blockchain doc URL
python module1/pipeline.py \
  --url "<any blockchain documentation URL>" \
  --ollama-url "https://xxxx.trycloudflare.com" \
  --blockchain-name "<chain_name>"

# Output:
#   workspace/<chain_name>/docs/<chain_name>_mechanisms.json   <- final result (JSON array)
#   workspace/<chain_name>/docs/<chain_name>_mechanisms.jsonl  <- incremental backup (crash-safe)
```

> **`--ollama-url`** accepts both the base tunnel URL (`https://xxxx.trycloudflare.com`)
> and the full endpoint URL (`.../api/generate`). `/api/generate` is appended automatically.

> **`--blockchain-name`** sets the workspace subdirectory name and file prefix.
> There is no chain-specific logic in the pipeline.

---

## Pipeline Steps

```
Any PoS blockchain doc URL
 │
 ▼ fetcher.py             — Fetch document via Docling, split into text chunks
 │                          (cache -> workspace/<chain>/cache/<chain>_raw_chunks.jsonl)
 ▼ chunk_classifier.py    — DeBERTa: keep technical chunks (label=1, threshold=0.35)
 │
 ▼ sentence_classifier.py — DeBERTa: keep rule sentences (confidence ≥ 0.80)
 │
 ▼ mapper.py              — LLaMA 3.1:8b: extract mechanism JSON from each sentence
 │
 ▼ workspace/<chain>/docs/<chain>_mechanisms.json
```

### Workspace layout (created automatically per run)

```
workspace/
└── <chain_name>/
    ├── docs/       <- mechanisms.json + mechanisms.jsonl  (Module 1 output)
    ├── cache/      <- raw chunk cache from Docling
    ├── repos/      <- cloned source repos                 (Module 2)
    └── indices/    <- file index JSONL per repo           (Module 2)
```

All steps are blockchain-agnostic:
- **DeBERTa** classifies general technical PoS content (not chain-specific patterns)
- **LLaMA prompt** extracts generic mechanism fields (rule_type, parameters, etc.)
- **Output schema** is identical regardless of which blockchain was analyzed

---

## File Reference

| File | Purpose |
|------|---------|
| `pipeline.py` | Single entry point — orchestrates all steps |
| `fetcher.py` | Downloads and chunks any documentation URL via Docling |
| `chunk_classifier.py` | DeBERTa chunk-level filter (label=1 = technical content) |
| `sentence_classifier.py` | DeBERTa sentence-level filter (rule sentences only) |
| `mapper.py` | LLaMA 3.1:8b extraction — rule sentence → mechanism JSON |
| `prompts/mechanism_extraction.txt` | LLaMA system prompt template (chain-agnostic) |
| `schema/mechanism_schema.json` | JSON schema for mechanism records |
| `my_blockchain_classifier/stage1_chunk_classifier/` | Stage 1 DeBERTa weights (chunk-level) + `best_threshold.txt` |
| `my_blockchain_classifier/stage2_sentence_classifier/` | Stage 2 DeBERTa weights (sentence-level) |
| `training/label_with_phi3.py` | Auto-label raw chunks with phi3:mini |
| `training/finetune_deberta.py` | Full DeBERTa training from labeled data |
| `training/update_model.py` | Incremental DeBERTa update with new chain data |

---

## Output Schema

Each record in `workspace/<chain_name>/docs/<chain_name>_mechanisms.json`:

```json
{
  "mechanism_name": "slash_double_sign",
  "description": "Validator stake is slashed if double signing is detected.",
  "rule_type": "penalty",
  "parameters": [
    { "name": "slash_fraction", "value": "0.05", "unit": null }
  ],
  "conditions": "double signing detected",
  "expected_behavior": "Validator loses 5% of bonded stake.",
  "related_code_hint": ["SlashFraction", "penaltyRate"],
  "source_chunk": "...",
  "evidence_text": "...",
  "confidence": 0.92,
  "needs_review": false,
  "inference_notes": "",
  "blockchain_name": "<chain_name>",
  "id": "uuid-..."
}
```

**Important field notes:**
- `value: null` is valid — means Module 2 must find the value in source code
- `related_code_hint` is used by Module 2 Path B as grep keyword seeds
- `needs_review: true` means LLaMA had to infer something — flag for manual check
- Never invent values not present in the source document

Valid `rule_type` values: `reward` `penalty` `consensus` `governance` `transaction` `other`

---

## Caching

Documents are cached to `workspace/<chain_name>/cache/<chain_name>_raw_chunks.jsonl` by default.
Use `--no-cache` to force a fresh fetch from the URL.

The JSONL output (`workspace/<chain_name>/docs/<chain_name>_mechanisms.jsonl`) is written incrementally.
If the pipeline is interrupted mid-run, restarting it will skip already-processed sentences.

---

## Training Pipeline

Training data lives in `training_data/module1_training/` at the project root.

The DeBERTa classifier is trained on **general technical PoS blockchain content**, not on
any single chain. Adding more chains to the training data improves generalization.

### Step 1 — Label new documents with phi3:mini

```bash
python module1/training/label_with_phi3.py \
  --input path/to/raw_chunks.jsonl \
  --ollama-url "https://xxxx.trycloudflare.com" \
  --blockchain-name "<chain_name>"

# Outputs:
#   training_data/module1_training/<chain_name>_labeled_docs.jsonl
#   training_data/module1_training/<chain_name>_filtered_chunks.jsonl
```

### Step 2a — Incremental update (recommended when adding a new chain)

```bash
# Stage 1 — chunk classifier
python module1/training/update_model.py \
  --stage 1 \
  --data training_data/module1_training/<chain_name>_labeled_docs.jsonl \
  --model module1/my_blockchain_classifier/stage1_chunk_classifier/ \
  --output module1/my_blockchain_classifier/stage1_chunk_classifier/

# Stage 2 — sentence classifier
python module1/training/update_model.py \
  --stage 2 \
  --data training_data/module1_training/<chain_name>_sentence_labels.jsonl \
  --model module1/my_blockchain_classifier/stage2_sentence_classifier/ \
  --output module1/my_blockchain_classifier/stage2_sentence_classifier/
```

- Uses LR=1e-5 and 5 epochs to avoid overwriting previously learned patterns
- Overwrites the model in place

### Step 2b — Full retrain (merge all chains)

```bash
# Stage 1 — chunk classifier (merges all *_labeled_docs.jsonl automatically)
python module1/training/finetune_deberta.py \
  --stage 1 \
  --data training_data/module1_training/
# Output: module1/my_blockchain_classifier/stage1_chunk_classifier/

# Stage 2 — sentence classifier
python module1/training/finetune_deberta.py \
  --stage 2 \
  --data training_data/module1_training/<chain_name>_sentence_labels.jsonl
# Output: module1/my_blockchain_classifier/stage2_sentence_classifier/
```

- Stage 1: LR=3e-5, 8 epochs, starting from `microsoft/deberta-v3-small`
- Stage 2: LR=2e-5, 3 epochs, starting from `microsoft/deberta-v3-small`
- Use `--base-model` to continue from existing weights instead of base

---

## Model Details

Both stages use `microsoft/deberta-v3-small` fine-tuned for binary classification (label=1 = keep).

| Setting | Stage 1 — Chunk Classifier | Stage 2 — Sentence Classifier |
|---------|---------------------------|-------------------------------|
| Output dir | `stage1_chunk_classifier/` | `stage2_sentence_classifier/` |
| Threshold | `0.35` (saved in `best_threshold.txt`) | `0.80` |
| Batch size (train) | 8 | 16 |
| Learning rate (full retrain) | 3e-5 | 2e-5 |
| Learning rate (incremental) | 1e-5 | 1e-5 |
| Epochs (full retrain) | 8 | 3 |
| Epochs (incremental) | 5 | 5 |
| Training data field | `label` in `*_labeled_docs.jsonl` | `label` in `*_sentence_labels.jsonl` |
| Loss | Weighted CrossEntropy | Weighted CrossEntropy |
| GPU | Google Colab T4 | Google Colab T4 |

> Stage 2 falls back to Stage 1 weights if `stage2_sentence_classifier/` does not exist.

---

## Ollama Setup

Every Colab session generates a new tunnel URL. Get it before each run:

1. Open `ollama_connect.ipynb` in the project root
2. Set runtime to **T4 GPU**
3. Run all cells
4. Copy the tunnel URL from the output (e.g. `https://xxxx.trycloudflare.com`)
5. Pass it as `--ollama-url` — **do not hardcode it anywhere**

Available models on Colab: `llama3.1:8b` (extraction), `phi3:mini` (labeling)

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `FileNotFoundError: my_blockchain_classifier` | Trained model is missing — run `finetune_deberta.py` first |
| `ImportError: docling` | Run `pip install docling` |
| Ollama timeout | Colab may have gone idle — re-run `ollama_connect.ipynb` to get a new URL |
| All chunks filtered out (0 results) | Try `--no-cache`, or check if the URL requires authentication |
| Low mechanism count | The doc may be mostly high-level — try a more technical sub-page |
| `needs_review: true` on many records | Normal for docs with implicit conditions — review manually |
