from __future__ import annotations

import hashlib
import json
from pathlib import Path


_STATE_MARKERS = ("active", "current", "epoch", "era", "session", "index", "indices", "keys", "next", "last")
_STRUCTURE_MARKERS = ("list", "set", "map", "authorities", "keys", "indices", "validators")
_SEMANTIC_MARKERS = ("reward", "slash", "elect", "election", "payout", "claim", "commission", "bond", "stake")


def _stable_id(*parts: object) -> str:
    payload = "||".join(str(part or "").strip() for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _claim_shape(symbol: dict) -> str:
    if symbol.get("raw_value") is not None:
        return "scalar_parameter"
    name = str(symbol.get("symbol") or "").lower()
    if any(marker in name for marker in _STATE_MARKERS):
        return "runtime_state"
    if any(marker in name for marker in _STRUCTURE_MARKERS):
        return "structural_presence"
    if any(marker in name for marker in _SEMANTIC_MARKERS):
        return "semantic_rule"
    return "unknown"


def _comparison_mode(claim_shape: str, symbol: dict) -> str:
    if claim_shape == "runtime_state":
        return "not_comparable"
    if claim_shape == "scalar_parameter" and symbol.get("raw_value") is not None:
        return "scalar"
    if claim_shape == "structural_presence":
        return "structural"
    return "semantic_only"


def _expected_symbol_kinds(claim_shape: str) -> list[str]:
    if claim_shape == "scalar_parameter":
        return ["const", "config", "storage"]
    if claim_shape == "runtime_state":
        return ["storage"]
    if claim_shape == "structural_presence":
        return ["storage", "struct", "type"]
    if claim_shape == "semantic_rule":
        return ["fn", "storage", "const"]
    return ["const", "storage", "config", "fn"]


def _expected_value_shape(claim_shape: str, symbol: dict) -> str:
    if claim_shape in {"scalar_parameter", "runtime_state"}:
        return "scalar"
    if claim_shape == "structural_presence":
        return "struct"
    raw = symbol.get("raw_value")
    if isinstance(raw, bool):
        return "bool"
    return "none"


def synthesize_code_claims(symbols: list[dict], blockchain_name: str) -> list[dict]:
    claims: list[dict] = []
    seen: set[str] = set()
    for symbol in symbols:
        rule_id = str(symbol.get("rule_id") or "")
        sym_name = str(symbol.get("symbol") or "")
        if symbol.get("claim_origin", "docs") != "code" or not sym_name or sym_name == "NOT_FOUND":
            continue

        claim_shape = _claim_shape(symbol)
        comparison_mode = _comparison_mode(claim_shape, symbol)
        mechanism_id = _stable_id(blockchain_name, sym_name, symbol.get("file"))
        claim_id = _stable_id(blockchain_name, rule_id, symbol.get("file"), symbol.get("line"))
        if claim_id in seen:
            continue
        seen.add(claim_id)

        file_hint = str(symbol.get("file") or "")
        subject = sym_name
        relation = {
            "scalar_parameter": "defines",
            "runtime_state": "tracks",
            "structural_presence": "contains",
            "semantic_rule": "implements",
        }.get(claim_shape, "describes")
        object_text = {
            "scalar_parameter": f"{sym_name} defines a runtime parameter",
            "runtime_state": f"{sym_name} tracks live runtime state",
            "structural_presence": f"{sym_name} represents runtime structure",
            "semantic_rule": f"{sym_name} participates in protocol behavior",
        }.get(claim_shape, f"{sym_name} is a code-discovered protocol element")
        record = {
            "claim_id": claim_id,
            "mechanism_id": mechanism_id,
            "claim_origin": "code",
            "mechanism_origin": "code",
            "blockchain_name": blockchain_name,
            "rule_id": rule_id,
            "rule_name": sym_name,
            "mechanism_name": sym_name,
            "description": f"Code-origin claim synthesized from {sym_name} in {file_hint}" if file_hint else f"Code-origin claim synthesized from {sym_name}",
            "rule_type": symbol.get("rule_type", "other"),
            "parameters": [{
                "name": sym_name,
                "value": None,
                "unit": symbol.get("unit"),
                "code_hint": [sym_name],
            }],
            "conditions": None,
            "expected_behavior": object_text,
            "related_code_hint": [sym_name],
            "semantic_tags": [claim_shape],
            "parameter_type": symbol.get("unit"),
            "expected_range": None,
            "governance_changeable": bool(symbol.get("lineage") == "GOVERNANCE_DYNAMIC"),
            "source_chunk": file_hint,
            "evidence_text": object_text,
            "confidence": symbol.get("confidence", 0.55),
            "needs_review": False,
            "inference_notes": "Synthetic code-origin claim generated from Module 2 candidate.",
            "claim_scope": "state" if claim_shape == "runtime_state" else "behavior" if claim_shape == "semantic_rule" else "parameter",
            "claim_text": object_text,
            "claim_subject": subject,
            "claim_relation": relation,
            "claim_object_text": object_text,
            "doc_value": None,
            "doc_unit": symbol.get("unit"),
            "value_type": "unknown",
            "claim_shape": claim_shape,
            "mutability_hint": "runtime_evolving" if claim_shape == "runtime_state" else "unknown",
            "comparison_mode": comparison_mode,
            "doc_seed_terms": [sym_name],
            "expected_symbol_kinds": _expected_symbol_kinds(claim_shape),
            "expected_value_shape": _expected_value_shape(claim_shape, symbol),
        }
        claims.append(record)
    return claims


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
