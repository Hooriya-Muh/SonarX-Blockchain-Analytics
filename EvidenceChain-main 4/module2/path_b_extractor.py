"""
path_b_extractor.py — Grep + CodeBERT (Unknown Frameworks)

For repositories that do not match a known framework (cosmos_sdk / substrate),
we use a five-step pipeline:
    1. Extract keywords from mechanisms.jsonl (related_code_hint + param name)
    2. Repo-wide grep on all source files (.go/.rs/.py/.ts)
    3. Tree-sitter refinement — keep only declaration nodes
    4. CodeBERT cosine similarity between rule description and code snippet
    5. Threshold: score > 0.80 → include, else NOT_FOUND

All candidates (including those below threshold) are saved to
workspace/{chain}/indices/{chain}_candidates.jsonl for LLaMA labeling.
"""

import json
import re
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

# ---------------------------------------------------------------------------
# Tree-sitter — optional, degrades gracefully
# ---------------------------------------------------------------------------
try:
    import tree_sitter_go as ts_go
    import tree_sitter_rust as ts_rust
    from tree_sitter import Language, Parser

    _TS_PARSERS = {
        ".go": Parser(Language(ts_go.language())),
        ".rs": Parser(Language(ts_rust.language())),
    }
    TREE_SITTER_OK = True
except ImportError:
    _TS_PARSERS = {}
    TREE_SITTER_OK = False
    print("[path_b] WARNING: tree-sitter not installed — skipping AST refinement")

# Source file extensions to search
SOURCE_EXTENSIONS = {".go", ".rs", ".py", ".ts", ".js", ".sol"}

# CodeBERT model name
CODEBERT_MODEL = "microsoft/codebert-base"

# Similarity threshold — candidates below this become NOT_FOUND
CONFIDENCE_THRESHOLD = 0.80

# Lines of context around each grep match (±N lines)
CONTEXT_LINES = 10

# Trained MLP head directory — produced by finetune_codebert.py / update_model.py
# Run training with: --output module2/codebert_matcher/
MODEL_DIR = Path(__file__).resolve().parent / "codebert_matcher"


# ---------------------------------------------------------------------------
# CodeBERT encoder (singleton — loaded once per process)
# ---------------------------------------------------------------------------
_codebert_tokenizer = None
_codebert_model = None
_trained_head_model = None   # set after first successful head load


def _load_codebert():
    """Lazy-load CodeBERT tokenizer and model (frozen, no fine-tuning)."""
    global _codebert_tokenizer, _codebert_model
    if _codebert_tokenizer is None:
        print(f"[path_b] Loading {CODEBERT_MODEL} ...")
        _codebert_tokenizer = AutoTokenizer.from_pretrained(CODEBERT_MODEL)
        _codebert_model = AutoModel.from_pretrained(CODEBERT_MODEL)
        _codebert_model.eval()
    return _codebert_tokenizer, _codebert_model


def _encode(text: str) -> torch.Tensor:
    """Return a normalized [CLS] embedding vector for the given text."""
    tokenizer, model = _load_codebert()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )
    with torch.no_grad():
        outputs = model(**inputs)
    # CLS token embedding
    embedding = outputs.last_hidden_state[:, 0, :]
    return torch.nn.functional.normalize(embedding, dim=-1)


def _cosine_similarity(vec_a: torch.Tensor, vec_b: torch.Tensor) -> float:
    return float(torch.sum(vec_a * vec_b).item())


# ---------------------------------------------------------------------------
# Trained MLP head — inference only (mirrors finetune_codebert.py architecture)
# ---------------------------------------------------------------------------

class _HeadClassifier(torch.nn.Module):
    """Frozen CodeBERT + trained MLP head for binary candidate scoring."""

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Sequential(
            torch.nn.Linear(768, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(256, 1),
            torch.nn.Sigmoid(),
        )

    def forward(self, cls_embedding: torch.Tensor) -> torch.Tensor:
        return self.head(cls_embedding).squeeze(-1)


def _load_trained_head() -> "_HeadClassifier | None":
    """Lazy-load the trained MLP head from MODEL_DIR/head_weights.pt.

    Returns None if no trained head exists yet — caller falls back to cosine.
    """
    global _trained_head_model
    if _trained_head_model is not None:
        return _trained_head_model

    head_path = MODEL_DIR / "head_weights.pt"
    if not head_path.exists():
        return None

    model = _HeadClassifier()
    model.head.load_state_dict(
        torch.load(head_path, map_location="cpu", weights_only=True)
    )
    model.eval()
    _trained_head_model = model
    print(f"[path_b] Loaded trained head from {head_path}")
    return _trained_head_model


def _score_with_head(rule_description: str, snippet: str) -> float:
    """Score a (rule, code) pair using the trained MLP head.

    Concatenates rule_description and snippet the same way the training
    dataset does: '{rule_description} [SEP] {snippet}'.
    """
    tokenizer, base_model = _load_codebert()
    head = _load_trained_head()  # guaranteed non-None by caller
    text = f"{rule_description} [SEP] {snippet}"
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )
    with torch.no_grad():
        outputs = base_model(**inputs)
    cls_emb = outputs.last_hidden_state[:, 0, :]
    cls_emb = torch.nn.functional.normalize(cls_emb, dim=-1)
    return float(head(cls_emb).item())


# ---------------------------------------------------------------------------
# Step 1: Keyword extraction from mechanism
# ---------------------------------------------------------------------------

def _expand_keywords(raw: list[str]) -> list[str]:
    """
    Expand a list of raw strings into all naming convention variants used in code.

    Transformations applied per phrase:
    - Split on spaces and underscores into individual words
    - Each word: lowercase, Capitalized
    - Multi-word phrases: PascalCase, camelCase, SCREAMING_SNAKE, snake_case
    - Single words: PascalCase, UPPER, camelCase (if snake_case input)

    This allows keyword matching against code symbols even when docs contain
    only plain English phrases with no explicit code identifiers.
    """
    result: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        t = term.strip()
        if t and len(t) > 1 and t not in seen:
            seen.add(t)
            result.append(t)

    for phrase in raw:
        if not phrase:
            continue

        add(phrase)  # keep original

        words = re.split(r"[\s_]+", phrase)
        words = [w for w in words if w and len(w) > 1]
        if not words:
            continue

        for w in words:
            add(w.lower())
            add(w.capitalize())

        if len(words) > 1:
            add("".join(w.capitalize() for w in words))                          # PascalCase
            add(words[0].lower() + "".join(w.capitalize() for w in words[1:]))  # camelCase
            add("_".join(w.upper() for w in words))                              # SCREAMING_SNAKE
            add("_".join(w.lower() for w in words))                              # snake_case
        else:
            add(words[0].upper())
            if "_" in phrase:
                camel = re.sub(r"_([a-z])", lambda m: m.group(1).upper(), phrase)
                add(camel)
                add(camel[0].upper() + camel[1:])  # PascalCase from snake

    return result


def _extract_keywords(mech: dict) -> list[str]:
    """
    Build a keyword list from a mechanism record, expanded into all naming
    convention variants. Includes mechanism_name, parameter names,
    related_code_hint, and semantic_tags.
    """
    raw: list[str] = []
    if mech.get("rule_name"):
        raw.append(mech["rule_name"])
    if mech.get("mechanism_name"):
        raw.append(mech["mechanism_name"])
    if mech.get("claim_text"):
        raw.append(mech["claim_text"])
    for param in mech.get("parameters", []):
        if param.get("name"):
            raw.append(param["name"])
    for term in mech.get("doc_seed_terms", []):
        raw.append(term)
    for hint in mech.get("related_code_hint", []):
        raw.append(hint)
    for tag in mech.get("semantic_tags", []):
        raw.append(tag)
    return _expand_keywords(raw)


def _extract_keywords_for_param(mech: dict, param: dict) -> list[str]:
    """
    Build a focused keyword list for a single parameter, expanded into all
    naming convention variants. Includes mechanism_name, parameter name,
    param-level code hints, mechanism-level hints, and semantic_tags.
    """
    raw: list[str] = []
    if mech.get("rule_name"):
        raw.append(mech["rule_name"])
    if mech.get("mechanism_name"):
        raw.append(mech["mechanism_name"])
    if mech.get("claim_text"):
        raw.append(mech["claim_text"])
    pname = param.get("name", "")
    if pname:
        raw.append(pname)
    for term in mech.get("doc_seed_terms", []):
        raw.append(term)
    for hint in param.get("code_hint", []):
        raw.append(hint)
    for hint in mech.get("related_code_hint", []):
        raw.append(hint)
    for tag in mech.get("semantic_tags", []):
        raw.append(tag)
    return _expand_keywords(raw)


def _build_rule_description_for_param(mech: dict, param: dict) -> str:
    """Construct a parameter-focused natural language description for CodeBERT scoring."""
    parts = []
    if mech.get("claim_text"):
        parts.append(mech["claim_text"])
    if mech.get("mechanism_name"):
        parts.append(mech["mechanism_name"].replace("_", " "))
    pname = param.get("name", "")
    pvalue = param.get("value")
    punit = param.get("unit", "")
    if pname and pvalue is not None:
        parts.append(f"{pname} = {pvalue} {punit}".strip())
    elif pname:
        parts.append(pname.replace("_", " "))
    for hint in param.get("code_hint", []):
        parts.append(hint)
    for hint in mech.get("related_code_hint", []):
        parts.append(hint)
    for tag in mech.get("semantic_tags", []):
        parts.append(tag)
    for term in mech.get("doc_seed_terms", []):
        parts.append(term)
    return " | ".join(parts)


_CARRY_FIELDS = (
    "claim_id",
    "mechanism_id",
    "claim_origin",
    "mechanism_origin",
    "blockchain_name",
    "claim_scope",
    "claim_text",
    "claim_subject",
    "claim_relation",
    "claim_object_text",
    "value_type",
    "claim_shape",
    "mutability_hint",
    "comparison_mode",
    "doc_seed_terms",
    "expected_symbol_kinds",
    "expected_value_shape",
    "description",
    "parameter_type",
    "expected_range",
    "governance_changeable",
)


def _carry_rule_fields(record: dict, mech: dict) -> dict:
    for field in _CARRY_FIELDS:
        if field in mech and field not in record:
            record[field] = mech[field]
    return record


def _match_param_for_hit(hit: dict, mech: dict) -> tuple[str, object]:
    """Infer which parameter a code hit corresponds to. Returns (param_name, doc_value)."""
    text = (hit.get("keyword", "") + " " + hit.get("snippet", "")).lower()
    for param in mech.get("parameters", []):
        pname = param.get("name", "")
        if not pname:
            continue
        if pname.lower().replace("_", "") in text.replace("_", ""):
            return pname, param.get("value")
        for hint in param.get("code_hint", []):
            if hint.lower() in text:
                return pname, param.get("value")
    params = mech.get("parameters", [])
    if len(params) == 1:
        return params[0].get("name", ""), params[0].get("value")
    return "", None


# ---------------------------------------------------------------------------
# Step 2: Index-based grep
# ---------------------------------------------------------------------------

def _load_index(index_path: Path) -> list[dict]:
    """
    Load the file index built by repo_cloner.build_index().
    Returns only entries whose extension is in SOURCE_EXTENSIONS.
    """
    if not index_path.exists():
        return []
    entries = []
    with index_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("ext") in SOURCE_EXTENSIONS:
                entries.append(rec)
    return entries


def _grep_from_index(
    repo_dir: Path,
    index_path: Path,
    keywords: list[str],
) -> list[dict]:
    """
    Search source files for any keyword, using the pre-built index.

    Two-pass strategy:
      Pass 1 — keyword found in 300-char preview  → read file immediately (high priority)
      Pass 2 — keyword not in preview             → read file anyway (keyword may be deeper)

    This ordering means early results appear faster on large repos with
    blobless clones (--filter=blob:none), since blob fetches happen on read().
    Files already excluded by the index (EXCLUDE_DIRS, large files, wrong ext)
    are skipped without touching the filesystem.
    """
    entries = _load_index(index_path)
    if not entries:
        # Fallback: no index available — walk repo directly
        print("[path_b] WARNING: index not found, falling back to rglob")
        return _grep_rglob(repo_dir, keywords)

    # Sort: files whose preview already contains a keyword come first
    kw_set = set(keywords)

    def _priority(entry: dict) -> int:
        preview_lower = entry.get("preview", "").lower()
        return 0 if any(kw in preview_lower for kw in kw_set) else 1

    entries.sort(key=_priority)
    print(f"[path_b] Grepping {len(entries)} indexed source files ...")

    hits = []
    for entry in entries:
        src_file = repo_dir / entry["relpath"]
        try:
            # For blobless clones, this read() triggers the blob fetch from GitHub
            lines = src_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue

        for i, line in enumerate(lines):
            line_lower = line.lower()
            for kw in keywords:
                if kw in line_lower:
                    start = max(0, i - CONTEXT_LINES)
                    end = min(len(lines), i + CONTEXT_LINES + 1)
                    snippet = "\n".join(lines[start:end])
                    hits.append({
                        "file": str(src_file),
                        "line": i + 1,
                        "snippet": snippet,
                        "keyword": kw,
                    })
                    break  # one keyword match per line is enough

    return hits


def _grep_rglob(repo_dir: Path, keywords: list[str]) -> list[dict]:
    """Fallback grep using rglob (used when no index is available)."""
    hits = []
    for src_file in repo_dir.rglob("*"):
        if src_file.suffix not in SOURCE_EXTENSIONS:
            continue
        if ".git" in src_file.parts:
            continue
        try:
            lines = src_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for i, line in enumerate(lines):
            line_lower = line.lower()
            for kw in keywords:
                if kw in line_lower:
                    start = max(0, i - CONTEXT_LINES)
                    end = min(len(lines), i + CONTEXT_LINES + 1)
                    hits.append({
                        "file": str(src_file),
                        "line": i + 1,
                        "snippet": "\n".join(lines[start:end]),
                        "keyword": kw,
                    })
                    break
    return hits


# ---------------------------------------------------------------------------
# Step 3: Tree-sitter refinement — keep declaration nodes only
# ---------------------------------------------------------------------------

_DECLARATION_NODE_TYPES = {
    # Go
    "function_declaration", "method_declaration",
    "var_declaration", "const_declaration", "short_var_declaration",
    # Rust
    "function_item", "const_item", "static_item", "let_declaration",
    # Generic
    "assignment_statement", "assignment_expression",
}


def _is_declaration_line(src_file: Path, line_no: int) -> bool:
    """
    Return True if the given line sits inside a declaration AST node.
    Falls back to True (keep) when Tree-sitter is unavailable.
    """
    if not TREE_SITTER_OK:
        return True

    parser = _TS_PARSERS.get(src_file.suffix)
    if parser is None:
        return True  # unsupported language — keep the candidate

    try:
        src = src_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return True

    tree = parser.parse(src.encode("utf-8"))
    target_row = line_no - 1  # 0-indexed

    def check(node) -> bool:
        if node.type in _DECLARATION_NODE_TYPES:
            start_row = node.start_point[0]
            end_row = node.end_point[0]
            if start_row <= target_row <= end_row:
                return True
        return any(check(child) for child in node.children)

    return check(tree.root_node)


# ---------------------------------------------------------------------------
# Step 4 + 5: CodeBERT scoring and threshold
# ---------------------------------------------------------------------------

def _build_rule_description(mech: dict) -> str:
    """Construct a natural-language description of the mechanism for CodeBERT."""
    parts = []
    if mech.get("mechanism_name"):
        parts.append(mech["mechanism_name"].replace("_", " "))
    for param in mech.get("parameters", []):
        if param.get("name") and param.get("value") is not None:
            parts.append(f"{param['name']} = {param['value']} {param.get('unit', '')}".strip())
    for hint in mech.get("related_code_hint", []):
        parts.append(hint)
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def extract_path_b(
    mechanisms: list[dict],
    repo_dir: Path,
    index_path: Path,
    chain: str,
    chain_dir: Path,
    framework: str = "unknown",
) -> list[dict]:
    """
    Run Path B extraction (Grep + CodeBERT) for unknown frameworks.

    Uses the pre-built file index (index.jsonl) from repo_cloner to avoid
    full rglob traversal. On blobless clones, file contents are fetched from
    GitHub on demand as each file is read.

    Saves ALL candidates (including below-threshold) to
    workspace/{chain}/indices/{chain}_candidates.jsonl for LLaMA labeling.

    Args:
        mechanisms:   List of mechanism records from mechanisms.jsonl.
        repo_dir:     Cloned repository root.
        index_path:   Path to index.jsonl built by repo_cloner.
        chain:        Blockchain name (e.g. "avalanche").
        chain_dir:    workspace/{chain}/ directory.

    Returns:
        List of symbol dicts conforming to symbols.jsonl schema.
    """
    indices_dir = chain_dir / "indices"
    indices_dir.mkdir(parents=True, exist_ok=True)
    candidates_path = indices_dir / f"{chain}_candidates.jsonl"

    symbols: list[dict] = []
    all_candidates: list[dict] = []

    # Load head once — no repeated disk I/O inside the per-parameter loop
    head = _load_trained_head()
    scoring_method = "head" if head is not None else "cosine"

    for mech in mechanisms:
        rule_id = mech.get("rule_id", mech.get("mechanism_name", "unknown"))
        rule_name = mech.get("rule_name", mech.get("mechanism_name", rule_id))
        params = mech.get("parameters") or [{}]

        for param in params:
            param_name = param.get("name", "")
            doc_value  = param.get("value")
            keywords = _extract_keywords_for_param(mech, param)
            rule_description = _build_rule_description_for_param(mech, param)

            # Step 2: index-based grep (triggers blob fetch on blobless clones)
            grep_hits = _grep_from_index(repo_dir, index_path, keywords)

            if not grep_hits:
                symbols.append(_not_found(mech, param))
                continue

            # Step 3: Tree-sitter refinement
            refined = [
                h for h in grep_hits
                if _is_declaration_line(Path(h["file"]), h["line"])
            ]
            if not refined:
                refined = grep_hits  # if all filtered out, keep originals

            # Step 4: score each candidate
            rule_vec = None if head is not None else _encode(rule_description)

            best_symbol: dict | None = None
            best_score = 0.0

            for hit in refined:
                if head is not None:
                    score = _score_with_head(rule_description, hit["snippet"])
                else:
                    code_vec = _encode(hit["snippet"])
                    score = _cosine_similarity(rule_vec, code_vec)

                candidate = {
                    "rule_id": rule_id,
                    "claim_id": mech.get("claim_id"),
                    "param_name": param_name,
                    "rule_description": rule_description,
                    "symbol": _extract_symbol_name(hit["snippet"], hit["keyword"]),
                    "file": str(Path(hit["file"]).relative_to(repo_dir)),
                    "line": hit["line"],
                    "code_snippet": hit["snippet"],
                    "keyword": hit["keyword"],
                    "codebert_score": round(score, 4),
                    "scoring_method": scoring_method,
                    "passed_threshold": score > CONFIDENCE_THRESHOLD,
                    "training_candidate": True,
                    "candidate_source": "path_b",
                    "claim_origin": mech.get("claim_origin", "docs"),
                    "mechanism_origin_hint": mech.get("mechanism_origin", mech.get("claim_origin", "docs")),
                    "parameters": [p.get("name", "") for p in mech.get("parameters", []) if p.get("name")],
                    "related_code_hint": mech.get("related_code_hint", []),
                }
                all_candidates.append(candidate)

                if score > best_score:
                    best_score = score
                    best_symbol = candidate

            # Step 5: threshold gate
            if best_symbol and best_score > CONFIDENCE_THRESHOLD:
                symbol_record = {
                    "rule_id": rule_id,
                    "param_name": param_name,
                    "rule_name": rule_name,
                    "rule_type": mech.get("rule_type", "other"),
                    "unit": param.get("unit") or mech.get("doc_unit") or "other",
                    "doc_value": doc_value,
                    "symbol": best_symbol["symbol"],
                    "framework": framework,
                    "file": best_symbol["file"],
                    "line": best_symbol["line"],
                    "raw_value": None,       # filled by Module 3
                    "lineage": None,         # filled by Module 3
                    "confidence": best_score,
                    "label_source": "codebert",
                    "training_candidate": True,
                    "claim_origin": mech.get("claim_origin", "docs"),
                    "mechanism_origin_hint": mech.get("mechanism_origin", mech.get("claim_origin", "docs")),
                    "candidate_source": "path_b",
                }
                symbols.append(_carry_rule_fields(symbol_record, mech))
            else:
                symbols.append(_not_found(mech, param))

    # Save all candidates for LLaMA labeling (training pipeline)
    with candidates_path.open("w", encoding="utf-8") as f:
        for c in all_candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"[path_b] {len(all_candidates)} candidates saved to {candidates_path}")

    total_params = sum(len(mech.get("parameters") or [{}]) for mech in mechanisms)
    found = sum(1 for s in symbols if s["symbol"] != "NOT_FOUND")
    print(f"[path_b] Matched: {found} / {total_params} parameters across {len(mechanisms)} mechanisms "
          f"(threshold={CONFIDENCE_THRESHOLD})")
    return symbols


def _not_found(mech: dict, param: dict | None = None) -> dict:
    param = param or {}
    record = {
        "rule_id": mech.get("rule_id", mech.get("mechanism_name", "unknown")),
        "param_name": param.get("name", ""),
        "rule_name": mech.get("rule_name", mech.get("mechanism_name", "unknown")),
        "rule_type": mech.get("rule_type", "other"),
        "unit": param.get("unit") or mech.get("doc_unit") or "other",
        "doc_value": param.get("value"),
        "symbol": "NOT_FOUND",
        "framework": mech.get("framework", "unknown"),
        "file": None,
        "line": None,
        "raw_value": None,
        "lineage": None,
        "confidence": 0.0,
        "label_source": "codebert",
        "training_candidate": False,
        "claim_origin": mech.get("claim_origin", "docs"),
        "mechanism_origin_hint": mech.get("mechanism_origin", mech.get("claim_origin", "docs")),
        "candidate_source": "path_b",
    }
    return _carry_rule_fields(record, mech)


def _extract_symbol_name(snippet: str, keyword: str) -> str:
    """
    Best-effort extraction of a symbol name from a code snippet.
    Returns the keyword itself as fallback.
    """
    # Try: const FOO = / var FOO = / func FOO(
    patterns = [
        r"(?:const|var|let|pub const)\s+(\w+)",
        r"func\s+(\w+)\s*\(",
        r"fn\s+(\w+)\s*[(<]",
        r"(\w+)\s*:=",
        r"(\w+)\s*=",
    ]
    for pat in patterns:
        m = re.search(pat, snippet)
        if m:
            return m.group(1)
    return keyword
