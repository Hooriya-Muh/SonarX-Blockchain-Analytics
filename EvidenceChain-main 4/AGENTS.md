# Evidence-Chain — DataQuake Capstone Project

## Project Overview
- Universal PoS blockchain protocol analysis system
- Code is PRIMARY source. Documentation (mechanisms.jsonl) is the GUIDE only.
- Pipeline: mechanisms.jsonl → symbols.jsonl → extractions.jsonl → normalized.jsonl → evidence_chain.jsonl

## Tech Stack
- Language: Python 3.11
- LLM: LLaMA 3.1:8b via Ollama (running on Google Colab T4 GPU)
- Classifier: microsoft/deberta-v3-small
- Semantic matching: microsoft/codebert-base
- Code parsing: Tree-sitter (Go, Rust)
- Training: Google Colab T4 GPU
- Data format: JSONL (one record per line)

## Module Structure
- Module 1: Rule Ingestion → mechanisms.jsonl ✅ DONE
- Module 2: Code Indexing → symbols.jsonl
  - Path A: Cosmos SDK / Substrate → Pattern Registry + Tree-sitter
  - Path B: Unknown framework → Grep + CodeBERT
- Module 3: Value Extraction → extractions.jsonl
  - Layer 1: Rule-based regex (~70% coverage)
  - Layer 2: LLaMA snippet 10-line context (~20% coverage)
  - Layer 3: NEEDS_REVIEW (~10%)
- Module 4: Normalization + On-Chain → normalized.jsonl
- Module 5: Verification + Report → evidence_chain.jsonl

## Ollama Setup (IMPORTANT — Read Before Using LLaMA)

### Architecture
LLaMA 3.1:8b runs on Google Colab T4 GPU, NOT locally.
Local Python code connects to Colab via a Cloudflare tunnel URL.

```
Google Colab T4 GPU
  → Ollama server running LLaMA 3.1:8b
  → Cloudflare tunnel exposes it as public URL

Local Python code
  → OLLAMA_URL = "https://xxxx.trycloudflare.com/api/generate"
  → sends requests to Colab GPU
```

### How to Start Ollama (Every Session)
1. Open `ollama_connect.ipynb` in Google Colab
2. Set runtime to T4 GPU (Runtime → Change runtime type → T4 GPU)
3. Run the single cell
4. Wait for output like:
   ```
   ✨ CONNECTION READY! ✨
   OLLAMA_URL = "https://xxxx-xxxx.trycloudflare.com/api/generate"
   ```
5. Copy that URL and update `OLLAMA_URL` in your Python script

### OLLAMA_URL Usage in Code
```python
# At the top of any file that calls LLaMA
OLLAMA_URL = "https://xxxx-xxxx.trycloudflare.com/api/generate"  # paste from Colab

response = requests.post(
    OLLAMA_URL,
    json={
        "model": "llama3.1:8b",
        "prompt": prompt,
        "stream": False,
        "format": "json"
    },
    timeout=300
)
```

### Important Notes
- URL changes every Colab session — always re-run ollama_connect.ipynb first
- If Colab disconnects, re-run the notebook to get a new URL
- Do NOT hardcode the URL — it expires
- Colab free tier has usage limits — long runs may disconnect
- `nvidia-smi` cell in the notebook checks GPU usage (Tesla T4, 15360 MiB)

### Files Related to Ollama
- `ollama_connect.ipynb` — run this in Colab to start the tunnel
- `mapping/map_docs_to_json.py` — Module 1 LLaMA caller (update OLLAMA_URL here)
- `module3/layer2_llama_extractor.py` — Module 3 Layer 2 LLaMA caller
- `module4/chain_query_discovery.py` — Module 4 LLaMA on-chain discovery
- `module5/narrative_generator.py` — Module 5 LLaMA narrative caller

## Key Design Decisions
- Chain Fingerprinter: go.mod → cosmos_sdk, Cargo.toml → substrate, else unknown
- CodeBERT used for semantic matching (Path B), no fine-tuning needed initially
- LLaMA used ONLY for:
  - M1: rule extraction from filtered sentences
  - M3 Layer 2: 10-line snippet lineage classification (~300 tokens max)
  - M4: on-chain query endpoint discovery
  - M5: plain-English narrative generation
- All verdicts are deterministic Python — LLaMA never does numeric reasoning
- training_candidate: true on all LLaMA/CodeBERT outputs (future fine-tuning)

## JSONL Schemas
- mechanisms.jsonl: mechanism_name, rule_type, parameters[{name,value,unit}], related_code_hint[], confidence
- symbols.jsonl: rule_id, symbol, framework, file, line, raw_value, lineage, confidence, label_source, training_candidate
- extractions.jsonl: rule_id, symbol, framework, raw_value, lineage, extraction_layer, file, line, confidence, onchain_query, label_source, training_candidate
- normalized.jsonl: rule_id, doc_value, code_value, onchain_value, scale_log, source
- evidence_chain.jsonl: rule_id, verdict, doc_value, code_value, onchain_value, explanation

## Coding Rules
- Always read existing files before modifying
- Never change JSONL schema without updating all downstream modules
- Use pathlib.Path, not os.path
- All file I/O: utf-8 encoding
- All LLaMA calls: timeout=300, stream=False, format="json"
- Model name in all scripts: "llama3.1:8b"

## Jira Project
- Project key: DQ
- Epic: DQ-4
- Board: dataquake.atlassian.net
- Confluence: dataquake.atlassian.net/wiki/x/AwBwAw

## GitHub Communication

Single repo **EvidenceChain** with branches `module1`–`module5`, each checked out as a git worktree in its own subdirectory. All remote operations go through **`@modelcontextprotocol/server-github`** MCP.

### Structure
```
EvidenceChain/
├── .Codex/settings.json   ← MCP config
├── module1/                ← worktree: branch module1
├── module2/                ← worktree: branch module2
├── module3/                ← worktree: branch module3
├── module4/                ← worktree: branch module4
└── module5/                ← worktree: branch module5
```

### MCP Config (`.Codex/settings.json`)
```json
{
  "mcpServers": {
    "github": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": { "GITHUB_PERSONAL_ACCESS_TOKEN": "<your-token>" }
    }
  }
}
```

### Workflow
- **Local commits:** `git -C moduleN add . && git -C moduleN commit -m "msg"`
- **Remote push/PR:** use MCP tools (`create_or_update_file`, `create_pull_request`, etc.) with `branch: "moduleN"`
- **Worktree setup (one-time):** `git worktree add moduleN moduleN` for each module

### Rules
- Always run from `EvidenceChain/` root
- Local staging/commits → `git CLI` · Remote push/PRs → `MCP`
- Run `git worktree list` to verify branch mapping before working