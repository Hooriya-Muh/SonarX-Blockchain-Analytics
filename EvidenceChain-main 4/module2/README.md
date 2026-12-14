# Module 2 — Code Indexing

Locates source code symbols that implement the PoS parameters extracted by Module 1.

## Quick Start

```bash
python module2/pipeline.py \
    --github-url https://github.com/paritytech/polkadot-sdk \
    --blockchain-name polkadot
```

**Input:** `workspace/polkadot/docs/polkadot_mechanisms.jsonl` (Module 1 output)
**Output:** `workspace/polkadot/docs/polkadot_symbols.jsonl`

Add `--no-clone` to skip re-cloning if the repo is already in `workspace/polkadot/repos/`.

---

## Pipeline Overview

```
User Input: --github-url + --blockchain-name
        ↓
[1] repo_cloner.py          → workspace/{chain}/repos/{org}__{repo}/
        ↓
[2] chain_fingerprinter.py  → cosmos_sdk | substrate | unknown
        ↓
    ┌───────────────────────────────┐
    │ Path A (cosmos_sdk/substrate) │  Path B (unknown)
    │ pattern_registry.json         │  Grep + CodeBERT
    │ + Tree-sitter AST             │  threshold = 0.80
    └───────────────────────────────┘
        ↓
[4] symbol_merger.py        → workspace/{chain}/docs/{chain}_symbols.jsonl
```

---

## File Reference

| File | Role |
|------|------|
| `pipeline.py` | Single entry point |
| `repo_cloner.py` | GitHub shallow clone (`--depth=1`) |
| `chain_fingerprinter.py` | Detect framework from go.mod / Cargo.toml |
| `path_a_extractor.py` | Tree-sitter AST walker for known frameworks |
| `path_b_extractor.py` | Grep + CodeBERT for unknown frameworks |
| `symbol_merger.py` | Merge Path A + B, write symbols.jsonl |
| `pattern_registry.json` | AST query patterns for Cosmos SDK and Substrate |
| `my_codebert_matcher/` | Trained MLP head weights *(gitignored)* |
| `training/label_with_llama.py` | LLaMA 3.1:8b candidate labeler |
| `training/finetune_codebert.py` | First-time head training |
| `training/update_model.py` | Incremental update (experience replay) |
| `prompts/label_candidate.txt` | LLaMA labeling prompt template |

---

## Output Schema (symbols.jsonl)

```json
{
  "rule_id": "slash_fraction_double_sign",
  "symbol": "DefaultSlashFractionDoubleSign",
  "framework": "cosmos_sdk",
  "file": "x/slashing/types/params.go",
  "line": 42,
  "raw_value": "sdk.NewDecWithPrec(5, 2)",
  "lineage": "HARDCODED",
  "confidence": 1.0,
  "label_source": "pattern_registry",
  "training_candidate": false
}
```

Path B (unknown framework) leaves `raw_value` and `lineage` as `null` — Module 3 fills them.

---

## Training Pipeline

### Step 1: Label candidates with LLaMA

Candidates are automatically saved to `workspace/{chain}/indices/{chain}_candidates.jsonl`
every time Path B runs. Label them:

```bash
python module2/training/label_with_llama.py \
    --candidates workspace/avalanche/indices/avalanche_candidates.jsonl \
    --ollama-url https://xxxx.trycloudflare.com \
    --blockchain-name avalanche
```

Output: `training_data/module2_training/avalanche_labeled_candidates.jsonl`

### Step 2a: First chain — train from scratch

```bash
python module2/training/finetune_codebert.py \
    --data training_data/module2_training/polkadot_labeled_candidates.jsonl \
    --output module2/my_codebert_matcher/
```

### Step 2b: New chain arrives — incremental update (experience replay)

```bash
python module2/training/update_model.py \
    --new-data training_data/module2_training/cosmos_labeled_candidates.jsonl \
    --model-dir module2/my_codebert_matcher/
```

Only the MLP head is retrained (CodeBERT stays frozen).
Past knowledge is preserved via `training_data/module2_training/core_set.jsonl`.

---

## Workspace Layout

```
workspace/{chain}/
    docs/
        {chain}_mechanisms.jsonl   ← Module 1 output (read-only)
        {chain}_symbols.jsonl      ← Module 2 output
    repos/
        {org}__{repo}/             ← shallow-cloned repository
    indices/
        {chain}_candidates.jsonl   ← Path B grep candidates (for labeling)
    framework_registry.json        ← cached fingerprint result
```

---

## Dependencies

```
pip install transformers torch tree-sitter tree-sitter-go tree-sitter-rust requests
```

Tree-sitter grammars are optional — the extractor degrades gracefully to regex if unavailable.
