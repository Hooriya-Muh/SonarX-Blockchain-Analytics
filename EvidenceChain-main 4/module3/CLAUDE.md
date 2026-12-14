# Module 3 — Value Extraction and Lineage Tracing

## Status
🔄 IN PROGRESS

## Goal
For each symbol in symbols.jsonl, determine its lineage type and extract raw_value.
Path A symbols (Cosmos/Substrate) already have these — pass through directly.
Path B symbols (unknown framework) go through three-layer extraction.

## Pipeline
```
symbols.jsonl →
  framework == cosmos_sdk/substrate → PASSTHROUGH → extractions.jsonl
  framework == unknown →
    Layer 1: Rule-based regex (~70%)
    Layer 2: LLaMA 10-line snippet (~20%)
    Layer 3: NEEDS_REVIEW (~10%)
→ extractions.jsonl
```

## Lineage Types
| Type | Meaning | onchain_query |
|---|---|---|
| HARDCODED | literal value in code (var x = 0.05) | null |
| GENESIS | loaded from genesis.json | null |
| CONFIG | loaded from config file (toml/yaml/json) | null |
| GOVERNANCE_DYNAMIC | governance param store, can change on-chain | true |
| NEEDS_REVIEW | could not determine — surface as NOT_FOUND in M5 | null |

## Layer 1 — Rule-based Regex (Deterministic)
Extract ±10 lines around the matched symbol line, then apply:

```python
# HARDCODED patterns
rf"{symbol}\s*[:=]+\s*([\d.]+)"        # var x = 0.05
rf"const\s+{symbol}\s*="               # const X =
rf"{symbol}\s*:=\s*([\d.]+)"           # x := 0.05

# GENESIS patterns
r"genesis|GenesisState|InitGenesis|DefaultGenesis"

# CONFIG patterns
r"config\.|cfg\.|viper\.|os\.Getenv"

# GOVERNANCE_DYNAMIC patterns
r"GetParams|paramstore|SetParam|governance|proposal"
```

If GENESIS or CONFIG matched → parse the actual file to get raw_value.

## Layer 2 — LLaMA Snippet (Non-deterministic, ~300 tokens)
Only called when Layer 1 fails. Pass ±10 lines to LLaMA.

Prompt output format (strict JSON):
```json
{
  "lineage": "HARDCODED|CONFIG|GENESIS|GOVERNANCE_DYNAMIC|NEEDS_REVIEW",
  "raw_value": "0.05 or null",
  "reasoning": "one sentence"
}
```

- Ollama endpoint: http://localhost:11434/api/generate
- Model: llama3.1:8b
- Max tokens: ~300 (10 lines ≈ 100 tokens + prompt ≈ 200 tokens)
- Store result: label_source="llama", training_candidate=true

## Layer 3 — NEEDS_REVIEW
When both Layer 1 and Layer 2 fail (e.g. value from external library call).
```json
{
  "lineage": "NEEDS_REVIEW",
  "raw_value": null,
  "onchain_query": null,
  "review_reason": "value depends on external function call"
}
```
→ Module 5 will show this as NOT_FOUND in audit report.

## Output: extractions.jsonl
```json
{
  "rule_id": "slash_fraction_double_sign",
  "symbol": "penaltyRate",
  "framework": "unknown",
  "raw_value": "0.05",
  "lineage": "HARDCODED",
  "extraction_layer": 1,
  "file": "consensus/clique/clique.go",
  "line": 89,
  "confidence": 1.0,
  "onchain_query": null,
  "label_source": "rule_based",
  "training_candidate": true
}
```

## Key Files to Create
- `layer1_rule_extractor.py` — regex-based lineage + raw_value extraction
- `layer2_llama_extractor.py` — LLaMA 10-line snippet classification
- `layer3_needs_review.py` — fallback handler
- `genesis_parser.py` — parse genesis.json for GENESIS symbols
- `config_parser.py` — parse toml/yaml/json config files
- `extraction_merger.py` — merge Path A passthrough + Path B layers

## Jira Stories
- DQ-62: Layer 1 — Rule-based Value Extraction
- DQ-63: Layer 2 — LLaMA Snippet Lineage Extraction
- DQ-64: Layer 3 — NEEDS_REVIEW Handling
- DQ-65: Lineage Record Construction
- DQ-66: Multi-Language Support — All Frameworks

## Important Rules
- Path A symbols (cosmos_sdk/substrate) → skip all layers, passthrough directly
- Layer 2 LLaMA gets ONLY ±10 lines — NEVER the full file
- GOVERNANCE_DYNAMIC always sets onchain_query: true → Module 4 queries on-chain
- extraction_layer field: 0=passthrough, 1=regex, 2=llama, 3=needs_review
- training_candidate: true for all Layer 1, 2, 3 results (future fine-tuning)
- Do NOT try to resolve NEEDS_REVIEW — leave it for the audit report
