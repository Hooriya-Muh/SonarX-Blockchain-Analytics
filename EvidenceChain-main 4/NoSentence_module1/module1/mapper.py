# mapper.py — NoSentence branch
# Maps filtered chunks (NOT individual sentences) to structured mechanism JSON
# using LLaMA 3.1:8b via Ollama.
#
# Key changes from main branch:
#   - Input is chunks (from ChunkClassifier), not sentences (SentenceClassifier removed)
#   - Each chunk can produce MULTIPLE mechanisms (LLaMA returns a JSON array)
#   - Identifier extractor output is injected into the prompt
#   - related_code_hint is populated from actual identifiers found in the chunk
#
# Design decisions:
#   - ollama_url is always passed as a parameter — never hardcoded
#   - Results are written to JSONL incrementally (safe against interruption)
#   - Already-processed chunks are skipped on re-run (idempotent)

import json
import re
import time
import uuid
from pathlib import Path
from typing import Optional

import requests

from identifier_extractor import extract_identifiers, format_identifiers_for_prompt

MODULE1_DIR = Path(__file__).resolve().parent
PROMPT_PATH = MODULE1_DIR / "prompts" / "mechanism_extraction.txt"
MODEL = "llama3.1:8b"


def _load_prompt_template() -> str:
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def _build_prompt(chunk_text: str, identifiers_str: str) -> str:
    """Inject chunk text and extracted identifiers into the prompt template."""
    template = _load_prompt_template()
    return template.replace("{TEXT}", chunk_text.strip()).replace("{IDENTIFIERS}", identifiers_str.strip())


def _call_ollama(prompt: str, ollama_url: str) -> Optional[str]:
    """Send a prompt to the Ollama API and return the raw response string."""
    try:
        resp = requests.post(
            ollama_url,
            json={"model": MODEL, "prompt": prompt, "stream": False, "format": "json"},
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["response"]
    except requests.exceptions.ReadTimeout:
        print("[ERROR] Ollama request timed out")
        return None
    except Exception as e:
        print(f"[ERROR] Ollama call failed: {e}")
        return None


def _extract_json(text: str) -> Optional[list | dict]:
    """
    Extract JSON from the model response.
    Handles: bare array, bare object, markdown-wrapped JSON.
    Returns a list of mechanism dicts (wraps single object in a list).
    """
    text = text.strip()

    # Try parsing directly
    for candidate in [text]:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                return [parsed]
        except json.JSONDecodeError:
            pass

    # Try extracting array
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass

    # Try extracting single object
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return [parsed]
        except json.JSONDecodeError:
            pass

    return None


def _normalize_parameters(parameters) -> list:
    """Ensure parameters is always a list of {name, value, unit} dicts."""
    if parameters is None:
        return []
    normalized = []
    if isinstance(parameters, list):
        for item in parameters:
            if isinstance(item, str):
                normalized.append({"name": item, "value": None, "unit": None})
            elif isinstance(item, dict):
                name = str(item.get("name", "")).strip()
                if name:  # skip empty-name parameters
                    normalized.append({
                        "name": name,
                        "value": item.get("value", None),
                        "unit": item.get("unit", None),
                    })
    return normalized


def _normalize_mechanism_name(name: str) -> str:
    """
    Normalize mechanism_name to consistent snake_case.
    "Validator Block Reward" → "validator_block_reward"
    "validator_selection" → "validator_selection"
    "ValidatorReward" → "validator_reward"
    """
    if not name:
        return ""
    # PascalCase → snake_case
    name = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', name)
    # Spaces/hyphens → underscores
    name = re.sub(r'[\s\-]+', '_', name)
    # Lowercase and collapse multiple underscores
    name = re.sub(r'_+', '_', name.lower().strip('_'))
    return name


def _normalize_result(parsed: dict, source_text: str, extracted_identifiers: list[str]) -> dict:
    """
    Deterministic post-processing of LLaMA output.
    Ensures consistent naming, validates fields, and filters code hints.
    """
    # Normalize mechanism name to snake_case
    raw_name = str(parsed.get("mechanism_name", "")).strip()
    parsed["mechanism_name"] = _normalize_mechanism_name(raw_name)

    parsed["description"] = str(parsed.get("description", "")).strip()

    # Enforce valid rule_type
    rule_type = str(parsed.get("rule_type", "other")).strip().lower()
    if rule_type not in {"reward", "penalty", "consensus", "governance", "transaction", "other"}:
        rule_type = "other"
    parsed["rule_type"] = rule_type

    parsed["parameters"] = _normalize_parameters(parsed.get("parameters", []))

    # Normalize conditions
    conditions = parsed.get("conditions", None)
    if isinstance(conditions, str) and conditions.strip().lower() in {"", "null", "none"}:
        conditions = None
    elif isinstance(conditions, (dict, list)):
        if isinstance(conditions, dict):
            conditions = "; ".join(f"{k}: {v}" if v else str(k) for k, v in conditions.items()) or None
        else:
            conditions = "; ".join(str(x) for x in conditions) or None
        parsed["needs_review"] = True
    parsed["conditions"] = conditions

    parsed["expected_behavior"] = str(parsed.get("expected_behavior", "")).strip()

    # Filter related_code_hint: ONLY keep identifiers actually found in the chunk
    hints = parsed.get("related_code_hint", [])
    if not isinstance(hints, list):
        hints = [str(hints)]
    # Cross-reference with extracted identifiers (case-insensitive)
    id_lower = {x.lower() for x in extracted_identifiers}
    filtered_hints = []
    for h in hints:
        h_str = str(h).strip()
        if h_str and h_str.lower() in id_lower:
            filtered_hints.append(h_str)
    # If LLaMA didn't match any, use the extracted identifiers directly
    if not filtered_hints and extracted_identifiers:
        filtered_hints = extracted_identifiers[:10]
    parsed["related_code_hint"] = filtered_hints

    # semantic_tags
    tags = parsed.get("semantic_tags", [])
    if not isinstance(tags, list):
        tags = [str(tags)] if tags else []
    parsed["semantic_tags"] = [str(t).lower().strip() for t in tags if str(t).strip()]

    # parameter_type
    ptype = parsed.get("parameter_type", None)
    if ptype is not None:
        ptype = str(ptype).upper().strip()
        if ptype not in {"RATE", "DURATION", "COUNT", "AMOUNT", "BOOLEAN"}:
            ptype = None
    parsed["parameter_type"] = ptype

    # expected_range
    er = parsed.get("expected_range", None)
    if isinstance(er, dict):
        try:
            er_min = float(er["min"]) if er.get("min") is not None else None
            er_max = float(er["max"]) if er.get("max") is not None else None
            er = {"min": er_min, "max": er_max}
        except (TypeError, ValueError, KeyError):
            er = None
    elif er is not None:
        er = None
    parsed["expected_range"] = er

    # governance_changeable
    parsed["governance_changeable"] = bool(parsed.get("governance_changeable", False))

    # Source text fields
    parsed["source_chunk"] = str(parsed.get("source_chunk", "")).strip() or source_text.strip()[:500]
    parsed["evidence_text"] = str(parsed.get("evidence_text", "")).strip() or source_text.strip()[:200]

    # Confidence
    try:
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
    except (TypeError, ValueError):
        conf = 0.5
    parsed["confidence"] = conf

    parsed["needs_review"] = bool(parsed.get("needs_review", False))
    parsed["inference_notes"] = str(parsed.get("inference_notes", "")).strip()

    # Unique ID
    parsed["id"] = str(uuid.uuid4())
    return parsed


def _validate(parsed: dict) -> bool:
    """Ensure required fields are present and key fields are non-empty."""
    if not parsed.get("mechanism_name"):
        return False
    if not parsed.get("description"):
        return False
    # Skip entries where mechanism_name is clearly garbage
    if parsed["mechanism_name"] in ("none", "null", "unknown", "n_a", "na"):
        return False
    return True


def map_chunk(chunk_text: str, ollama_url: str, extracted_identifiers: list[str]) -> list[dict]:
    """
    Map a single chunk to one or more mechanism JSON records.
    Returns empty list if LLaMA fails or no valid mechanisms found.
    """
    from identifier_extractor import extract_identifiers as _extract, format_identifiers_for_prompt as _format
    ids = _extract(chunk_text)
    id_str = _format(ids)
    all_code_ids = list(dict.fromkeys(ids.backtick_code + ids.pascal_case + ids.screaming_snake))

    prompt = _build_prompt(chunk_text, id_str)
    raw = _call_ollama(prompt, ollama_url)
    if not raw:
        return []

    parsed_list = _extract_json(raw)
    if not parsed_list:
        print("[ERROR] No valid JSON found in model response")
        return []

    results = []
    for parsed in parsed_list:
        if not isinstance(parsed, dict):
            continue
        normalized = _normalize_result(parsed, chunk_text, all_code_ids)
        if _validate(normalized):
            results.append(normalized)

    return results


def map_chunks(
    chunks: list[dict],
    ollama_url: str,
    output_path: Path,
    blockchain_name: str,
) -> list[dict]:
    """
    Map filtered chunks to mechanism records and write to JSONL.

    Each chunk can produce multiple mechanisms. Results are written
    incrementally — safe to restart if interrupted.

    Args:
        chunks:           Output of ChunkClassifier.classify().
        ollama_url:       Full Ollama API endpoint URL.
        output_path:      JSONL file path for incremental output.
        blockchain_name:  Added to each record for traceability.

    Returns:
        List of all mechanism dicts extracted.
    """
    # Build set of already-processed chunk texts for restart safety
    processed_chunks: set[int] = set()
    existing_results: list[dict] = []
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    existing_results.append(rec)
                    # Track by chunk_index to avoid reprocessing
                    if "chunk_index" in rec:
                        processed_chunks.add(rec["chunk_index"])
                except Exception:
                    continue

    results = list(existing_results)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "a", encoding="utf-8") as f_out:
        for idx, chunk in enumerate(chunks, start=1):
            chunk_text = chunk.get("chunk_text", "").strip()
            chunk_index = chunk.get("chunk_index", -1)

            if not chunk_text or chunk_index in processed_chunks:
                continue

            preview = chunk_text[:80].encode("ascii", errors="replace").decode("ascii")
            print(f"\n[{idx}/{len(chunks)}] {preview}...")

            mechanisms = map_chunk(chunk_text, ollama_url, [])

            for mech in mechanisms:
                mech["blockchain_name"] = blockchain_name
                mech["chunk_index"] = chunk_index
                if "chunk_confidence" in chunk:
                    mech["chunk_classifier_confidence"] = chunk["chunk_confidence"]

                f_out.write(json.dumps(mech, ensure_ascii=False) + "\n")
                f_out.flush()
                results.append(mech)

            processed_chunks.add(chunk_index)
            time.sleep(0.3)

    print(f"\n[Mapper] Done — {len(results)} total mechanisms in {output_path}")
    return results
