# mapper.py
# Maps sentence-classification output to structured mechanism JSON using LLaMA 3.1:8b.
#
# Key design decisions:
#   - Reads sentence classification results from a JSONL file in workspace/docs/
#   - Maintains a separate mapping cache in workspace/cache/ for resume-safe restarts
#   - Writes mechanism records incrementally to JSONL and rebuilds the final JSON array
#   - LLaMA never does numeric reasoning; normalization remains deterministic Python

import hashlib
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests

MODULE1_DIR = Path(__file__).resolve().parent
PROMPT_PATH = MODULE1_DIR / "prompts" / "mechanism_extraction.txt"
SCHEMA_PATH = MODULE1_DIR / "schema" / "mechanism_schema.json"
MODEL = "llama3.1:8b"

_PROMPT_TEMPLATE: str = PROMPT_PATH.read_text(encoding="utf-8")

# ---------------------------------------------------------------------------
# Regex-based identifier extractor
# Runs deterministically on every sentence BEFORE LLaMA.
# Captures all identifier styles found in real PoS blockchain docs & source code.
# ---------------------------------------------------------------------------

# Each entry is (compiled_pattern, group_index)
# group_index=1 means use match.group(1), group_index=0 means full match.group(0)
_IDENTIFIER_PATTERNS: list[tuple[re.Pattern, int]] = [
    (re.compile(r"`([^`\n]{2,60})`"), 1),
    (re.compile(r'"([a-zA-Z_][a-zA-Z0-9_]{2,40})"'), 1),
    (re.compile(r"'([a-zA-Z_][a-zA-Z0-9_]{2,40})'"), 1),
    (re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*){1,5})\b"), 1),
    (re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*){1,5})\b"), 1),
    (
        re.compile(
            r"\b(\d[\d_]*(?:\.\d+)?)\s*"
            r"(eras?|epochs?|blocks?|slots?|rounds?|sessions?|days?|hours?|minutes?|seconds?"
            r"|percent|%|DOT|KSM|ETH|ATOM|AVAX|NEAR|SOL|ADA|planck|milli|micro|nano"
            r"|validators?|nominators?|delegators?)",
            re.IGNORECASE,
        ),
        0,
    ),
    (re.compile(r"\b(0x[0-9A-Fa-f]{1,16})\b"), 1),
    (re.compile(r"\b([A-Z][a-z][a-zA-Z0-9]*(?:[A-Z][a-z0-9][a-zA-Z0-9]*)+)\b"), 1),
    (re.compile(r"\b([A-Z][A-Z0-9]{1,}(?:_[A-Z0-9]{2,})+)\b"), 1),
    (re.compile(r"\b([A-Z]{3,20})\b"), 1),
    (re.compile(r"\b([a-z][a-z0-9]{1,}(?:_[a-z0-9]{2,})+)\b"), 1),
    (re.compile(r"\b([a-z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b"), 1),
    (re.compile(r"\b([A-Z][a-zA-Z0-9]+(?:_[A-Z][a-zA-Z0-9]+)+)\b"), 1),
    (re.compile(r"\b([A-Z][a-zA-Z0-9]+(?:<[A-Za-z][A-Za-z0-9_, ]{1,40}>)+)\b"), 1),
    (re.compile(r"\b(T::[A-Z][a-zA-Z0-9]+)\b"), 1),
    (re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]{2,40})\s*\("), 1),
    (re.compile(r"\b([a-z][a-z0-9_]{2,40})(?:\s*[:=])"), 1),
    (re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]{2,40})\s+\(in\s+(?:blocks?|eras?|epochs?|seconds?)\)"), 1),
]

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "not",
        "are",
        "can",
        "has",
        "its",
        "via",
        "any",
        "all",
        "per",
        "new",
        "set",
        "get",
        "use",
        "may",
        "will",
        "this",
        "that",
        "from",
        "with",
        "they",
        "them",
        "than",
        "then",
        "when",
        "each",
        "also",
        "into",
        "only",
        "been",
        "such",
        "more",
        "some",
        "have",
        "were",
        "both",
        "even",
        "most",
        "very",
        "just",
        "over",
        "under",
        "after",
        "before",
        "about",
        "above",
        "below",
        "other",
        "these",
        "those",
        "their",
        "there",
        "where",
        "which",
        "while",
        "whose",
        "since",
        "until",
        "during",
        "within",
        "without",
        "note",
        "see",
        "ref",
        "doc",
        "docs",
        "link",
        "click",
        "here",
        "true",
        "false",
        "none",
        "null",
        "yes",
        "no",
        "http",
        "https",
        "www",
        "com",
        "org",
        "net",
        "io",
        "node",
        "peer",
        "hash",
        "key",
        "id",
        "tx",
        "op",
    }
)


def _extract_identifiers(text: str) -> list[str]:
    seen: set[str] = set()
    results: list[str] = []

    for pattern, group_idx in _IDENTIFIER_PATTERNS:
        for match in pattern.finditer(text):
            token = (match.group(group_idx) if group_idx else match.group(0)).strip()

            if not token or len(token) < 2:
                continue
            if token.lower() in _STOPWORDS:
                continue
            if re.fullmatch(r"[\d_]+", token):
                continue
            if token in seen:
                continue

            seen.add(token)
            results.append(token)

    return results


def _read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    if not path.exists():
        return records

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _append_jsonl_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def _build_prompt(text: str) -> str:
    return _PROMPT_TEMPLATE.replace("{TEXT}", text.strip())


def _call_ollama(prompt: str, ollama_urls: list[str]) -> Optional[str]:
    for i, url in enumerate(ollama_urls):
        label = "Colab" if i == 0 else "local"
        try:
            response = requests.post(
                url,
                json={"model": MODEL, "prompt": prompt, "stream": False, "format": "json"},
                timeout=300,
            )
            response.raise_for_status()
            return response.json()["response"]
        except requests.exceptions.ReadTimeout:
            print(f"[ERROR] Ollama ({label}) timed out")
        except Exception as exc:
            print(f"[ERROR] Ollama ({label}) failed: {exc}")
        if i < len(ollama_urls) - 1:
            print(f"[WARN] Falling back to {ollama_urls[i + 1]} ...")
    return None


def _extract_json_block(text: str) -> Optional[str]:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else None


def _normalize_parameters(parameters) -> list:
    if parameters is None:
        return []
    normalized = []
    if isinstance(parameters, list):
        for item in parameters:
            if isinstance(item, str):
                normalized.append({"name": item, "value": None, "unit": None, "code_hint": []})
            elif isinstance(item, dict):
                code_hint = item.get("code_hint", [])
                if not isinstance(code_hint, list):
                    code_hint = [str(code_hint)] if code_hint else []
                normalized.append(
                    {
                        "name": str(item.get("name", "")),
                        "value": item.get("value", None),
                        "unit": item.get("unit", None),
                        "code_hint": [str(hint).strip() for hint in code_hint if str(hint).strip()],
                    }
                )
    return normalized


def _normalize_result(parsed: dict, source_text: str) -> dict:
    parsed["mechanism_name"] = str(parsed.get("mechanism_name", "")).strip()
    parsed["description"] = str(parsed.get("description", "")).strip()

    rule_type = str(parsed.get("rule_type", "other")).strip().lower()
    if rule_type not in {"reward", "penalty", "consensus", "governance", "transaction", "other"}:
        rule_type = "other"
    parsed["rule_type"] = rule_type

    parsed["parameters"] = _normalize_parameters(parsed.get("parameters", []))

    conditions = parsed.get("conditions", None)
    if isinstance(conditions, str) and conditions.strip().lower() in {"", "null", "none"}:
        conditions = None
    elif isinstance(conditions, (dict, list)):
        if isinstance(conditions, dict):
            conditions = "; ".join(f"{key}: {value}" if value else str(key) for key, value in conditions.items()) or None
        else:
            conditions = "; ".join(str(item) for item in conditions) or None
        parsed["needs_review"] = True
    elif conditions is not None and not isinstance(conditions, str):
        conditions = str(conditions)
        parsed["needs_review"] = True
    parsed["conditions"] = conditions

    parsed["expected_behavior"] = str(parsed.get("expected_behavior", "")).strip()

    hints = parsed.get("related_code_hint", [])
    if not isinstance(hints, list):
        hints = [str(hints)]
    llama_hints = [str(item).strip() for item in hints if str(item).strip()]
    regex_hints = _extract_identifiers(source_text)

    merged: list[str] = list(regex_hints)
    regex_set = set(regex_hints)
    for hint in llama_hints:
        if hint not in regex_set:
            merged.append(hint)
    parsed["related_code_hint"] = merged

    tags = parsed.get("semantic_tags", [])
    if not isinstance(tags, list):
        tags = [str(tags)] if tags else []
    parsed["semantic_tags"] = [str(tag).lower().strip() for tag in tags if str(tag).strip()]

    parameter_type = parsed.get("parameter_type", None)
    if parameter_type is not None:
        parameter_type = str(parameter_type).upper().strip()
        if parameter_type not in {"RATE", "DURATION", "COUNT", "AMOUNT", "BOOLEAN"}:
            parameter_type = None
    parsed["parameter_type"] = parameter_type

    expected_range = parsed.get("expected_range", None)
    if isinstance(expected_range, dict):
        try:
            range_min = float(expected_range["min"]) if expected_range.get("min") is not None else None
            range_max = float(expected_range["max"]) if expected_range.get("max") is not None else None
            expected_range = {"min": range_min, "max": range_max}
        except (TypeError, ValueError, KeyError):
            expected_range = None
    elif expected_range is not None:
        expected_range = None
    parsed["expected_range"] = expected_range

    parsed["governance_changeable"] = bool(parsed.get("governance_changeable", False))
    parsed["source_chunk"] = str(parsed.get("source_chunk", "")).strip() or source_text.strip()
    parsed["evidence_text"] = str(parsed.get("evidence_text", "")).strip() or source_text.strip()

    try:
        confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
    except (TypeError, ValueError):
        confidence = 0.5
    parsed["confidence"] = confidence

    parsed["needs_review"] = bool(parsed.get("needs_review", False))
    parsed["inference_notes"] = str(parsed.get("inference_notes", "")).strip()

    if isinstance(parsed["conditions"], str) and parsed["conditions"] not in source_text:
        parsed["needs_review"] = True
        if not parsed["inference_notes"]:
            parsed["inference_notes"] = "Condition may be inferred rather than explicitly stated."

    parsed["id"] = str(uuid.uuid4())
    return parsed


def _validate(parsed: dict) -> bool:
    required = [
        "mechanism_name",
        "description",
        "rule_type",
        "parameters",
        "conditions",
        "expected_behavior",
        "related_code_hint",
        "source_chunk",
        "evidence_text",
        "confidence",
        "needs_review",
        "inference_notes",
    ]
    for field in required:
        if field not in parsed:
            print(f"[WARN] Missing required field: {field}")
            return False
    if not parsed["mechanism_name"] or not parsed["description"]:
        return False
    return True


def _build_mapping_key(row: dict) -> str:
    raw = f"{row.get('text', '').strip()}\n{row.get('source_url', '')}\n{row.get('chunk_index', -1)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load_success_mapping_keys(cache_path: Path) -> set[str]:
    processed: set[str] = set()
    for record in _read_jsonl(cache_path):
        if record.get("status") == "success":
            key = str(record.get("mapping_key", "")).strip()
            if key:
                processed.add(key)
    return processed


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rebuild_final_json(output_jsonl_path: Path, final_output_path: Path) -> list[dict]:
    mechanisms = _read_jsonl(output_jsonl_path)
    final_output_path.parent.mkdir(parents=True, exist_ok=True)
    with final_output_path.open("w", encoding="utf-8") as handle:
        json.dump(mechanisms, handle, ensure_ascii=False, indent=2)
    return mechanisms


def map_sentence(text: str, ollama_urls: list[str]) -> Optional[dict]:
    raw = _call_ollama(_build_prompt(text), ollama_urls)
    if not raw:
        return None

    json_text = _extract_json_block(raw)
    if not json_text:
        print("[ERROR] No JSON block found in model response")
        return None

    try:
        parsed = json.loads(json_text)
    except Exception as exc:
        print(f"[ERROR] JSON parse failed: {exc}")
        return None

    parsed = _normalize_result(parsed, text)
    return parsed if _validate(parsed) else None


def map_sentences_from_file(
    input_path: Path,
    ollama_urls: list[str],
    output_path: Path,
    cache_path: Path,
    blockchain_name: str,
    final_output_path: Optional[Path] = None,
) -> list[dict]:
    """
    Map sentence-classification JSONL rows to mechanism records.

    Successful mappings are skipped on re-run using cache_path.
    Failed mappings are recorded in the cache but retried on future runs.
    """
    sentence_rows = _read_jsonl(input_path)
    success_keys = _load_success_mapping_keys(cache_path)
    results: list[dict] = []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(sentence_rows, start=1):
        text = str(row.get("text", "")).strip()
        if not text:
            continue

        mapping_key = _build_mapping_key(row)
        if mapping_key in success_keys:
            continue

        preview = text[:60].encode("ascii", errors="replace").decode("ascii")
        print(f"\n[{idx}/{len(sentence_rows)}] {preview}...")

        mapped = map_sentence(text, ollama_urls)
        cache_record = {
            "mapping_key": mapping_key,
            "text": text,
            "source_url": row.get("source_url", ""),
            "chunk_index": row.get("chunk_index", -1),
            "status": "failed",
            "cached_at": _now_iso(),
            "error": None,
        }

        if not mapped:
            cache_record["error"] = "mapping_failed"
            _append_jsonl_record(cache_path, cache_record)
            time.sleep(0.5)
            continue

        mapped["blockchain_name"] = blockchain_name
        if "sentence_confidence" in row:
            mapped["sentence_classifier_confidence"] = row["sentence_confidence"]
        if row.get("source_chunk_text"):
            mapped["source_chunk"] = str(row["source_chunk_text"]).strip()

        _append_jsonl_record(output_path, mapped)
        results.append(mapped)

        cache_record["status"] = "success"
        cache_record["mechanism_id"] = mapped["id"]
        cache_record["error"] = None
        _append_jsonl_record(cache_path, cache_record)
        success_keys.add(mapping_key)
        time.sleep(0.5)

    if final_output_path is not None:
        all_mechanisms = _rebuild_final_json(output_path, final_output_path)
        print(f"\n[Mapper] Done - {len(results)} new mechanisms written, {len(all_mechanisms)} total")
        return all_mechanisms

    print(f"\n[Mapper] Done - {len(results)} new mechanisms written to {output_path}")
    return results
