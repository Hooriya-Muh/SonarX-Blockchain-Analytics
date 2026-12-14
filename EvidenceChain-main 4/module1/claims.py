from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


_RUNTIME_STATE_TERMS = (
    "current",
    "current era",
    "current session",
    "session index",
    "epoch index",
    "active era",
    "last session",
    "next session",
    "latest",
)
_BEHAVIOR_TERMS = (
    "must",
    "eligible",
    "subject to",
    "paid equally",
    "receive",
    "distribute",
    "loss of stake",
    "reward",
    "slash",
)
_DYNAMIC_TERMS = (
    "dynamic",
    "adjust",
    "governance",
    "proposal",
    "runtime upgrade",
    "can change",
    "on-chain voting",
)
_STRUCTURE_TERMS = (
    "set of",
    "list of",
    "keys",
    "authorities",
    "state transitions",
)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_:-]{1,63}")


def infer_module_hints(claim_text: str, mechanism_name: str) -> list[str]:
    """
    Infer pallet/module path hints from claim text and mechanism name.
    Used by docs_enricher.py for same_pallet scoring.
    """
    text = (claim_text + " " + mechanism_name).lower()
    hints: list[str] = []

    if "staking" in text:
        hints.extend(["frame/staking", "pallets/staking", "x/staking", "x/distribution"])
    if "slash" in text:
        hints.extend(["frame/staking", "frame/slashing", "x/slashing"])
    if "election" in text:
        hints.extend(["frame/election-provider-support"])
    if "governance" in text or "proposal" in text:
        hints.extend(["frame/democracy", "frame/collective", "x/gov"])
    if "inflation" in text or "mint" in text or "reward" in text:
        hints.extend(["frame/staking", "x/mint", "x/distribution"])
    if "fee" in text or "gas" in text:
        hints.extend(["frame/transaction-payment", "x/bank", "x/auth"])

    return list(dict.fromkeys(hints))


def _stable_id(*parts: object) -> str:
    payload = "||".join(str(part or "").strip() for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _clean_text(value: object) -> str:
    return str(value or "").strip()


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        token = item.strip()
        if token and token not in seen:
            seen.add(token)
            result.append(token)
    return result


def _to_snake_words(text: str) -> list[str]:
    return [token.lower() for token in _WORD_RE.findall(text)]


def _value_type(param: dict, mechanism: dict) -> str:
    raw_type = _clean_text(mechanism.get("parameter_type")).lower()
    if raw_type in {"rate", "duration", "count", "amount", "boolean"}:
        return raw_type
    value = param.get("value")
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "count"
    return "unknown"


def _claim_shape(mechanism: dict, param: dict) -> str:
    text = " ".join(
        [
            _clean_text(mechanism.get("mechanism_name")),
            _clean_text(param.get("name")),
            _clean_text(mechanism.get("description")),
            _clean_text(mechanism.get("expected_behavior")),
            _clean_text(mechanism.get("evidence_text")),
        ]
    ).lower()
    compact = text.replace("_", " ")
    strong_state = any(term in compact for term in _RUNTIME_STATE_TERMS)
    state_blockers = ("duration", "threshold", "commission", "bond", "fee", "reward", "validator set")
    value = param.get("value")
    raw_type = _clean_text(mechanism.get("parameter_type")).lower()
    if strong_state and not any(term in compact for term in state_blockers):
        return "runtime_state"
    if isinstance(value, bool):
        return "boolean_flag"
    if raw_type == "boolean":
        return "boolean_flag"
    if isinstance(value, (int, float)):
        return "scalar_value"
    if any(term in text for term in _STRUCTURE_TERMS):
        return "structural_rule"
    if any(term in text for term in _BEHAVIOR_TERMS):
        if "equal" in text or "share" in text or "distribution" in text:
            return "distribution_rule"
        return "behavior_rule"
    if raw_type in {"rate", "duration", "count", "amount"}:
        return "scalar_value"
    if any(term in text for term in _DYNAMIC_TERMS):
        return "scalar_value"
    return "other"


def _mutability_hint(mechanism: dict, claim_shape: str) -> str:
    text = " ".join(
        [
            _clean_text(mechanism.get("mechanism_name")),
            _clean_text(mechanism.get("description")),
            _clean_text(mechanism.get("expected_behavior")),
            _clean_text(mechanism.get("evidence_text")),
            _clean_text(mechanism.get("inference_notes")),
        ]
    ).lower()
    if claim_shape == "runtime_state":
        return "runtime_evolving"
    if mechanism.get("governance_changeable") or any(term in text for term in _DYNAMIC_TERMS):
        return "governance_mutable"
    if any(param.get("value") is not None for param in mechanism.get("parameters", [])):
        return "constant"
    return "unknown"


def _comparison_mode(claim_shape: str, param: dict) -> str:
    if claim_shape == "runtime_state":
        return "not_comparable"
    if claim_shape == "boolean_flag":
        return "boolean"
    if claim_shape == "scalar_value":
        return "scalar"
    if claim_shape in {"structural_rule"}:
        return "structural"
    if claim_shape in {"distribution_rule", "behavior_rule"}:
        return "semantic_only"
    return "semantic_only"


def _expected_symbol_kinds(claim_shape: str, mutability_hint: str) -> list[str]:
    if claim_shape == "runtime_state":
        return ["storage"]
    if claim_shape == "boolean_flag":
        return ["const", "config", "storage"]
    if mutability_hint == "governance_mutable":
        return ["storage", "config", "const"]
    if claim_shape == "scalar_value":
        return ["const", "config", "storage"]
    if claim_shape in {"behavior_rule", "distribution_rule"}:
        return ["fn", "const", "storage"]
    if claim_shape == "structural_rule":
        return ["storage", "struct", "type"]
    return ["const", "storage", "config", "fn"]


def _expected_value_shape(claim_shape: str, param: dict) -> str:
    if claim_shape == "runtime_state":
        return "scalar"
    if claim_shape == "boolean_flag":
        return "bool"
    if claim_shape == "scalar_value":
        return "scalar"
    if claim_shape == "structural_rule":
        return "struct"
    if isinstance(param.get("value"), bool):
        return "bool"
    return "none"


def _claim_scope(claim_shape: str) -> str:
    if claim_shape in {"scalar_value", "boolean_flag"}:
        return "parameter"
    if claim_shape == "runtime_state":
        return "state"
    if claim_shape == "structural_rule":
        return "structure"
    return "behavior"


def _claim_relation(mechanism: dict, param: dict, mutability_hint: str) -> str:
    evidence = _clean_text(mechanism.get("evidence_text")).lower()
    if param.get("value") is not None:
        return "equals"
    if mutability_hint == "governance_mutable":
        return "can_change"
    if "must" in evidence:
        return "must"
    if "eligible" in evidence:
        return "eligibility"
    if "paid" in evidence or "reward" in evidence:
        return "pays"
    if "subject to" in evidence:
        return "subject_to"
    if "tracks" in evidence or "index" in evidence:
        return "tracks"
    return "describes"


def _claim_object_text(mechanism: dict, param: dict, relation: str) -> str:
    value = param.get("value")
    unit = _clean_text(param.get("unit"))
    if value is not None:
        return f"{value} {unit}".strip()
    if relation == "can_change":
        return "dynamic"
    if mechanism.get("expected_behavior"):
        return _clean_text(mechanism.get("expected_behavior"))
    return _clean_text(mechanism.get("evidence_text"))


def _doc_seed_terms(mechanism: dict, param: dict, claim_shape: str) -> list[str]:
    raw_terms: list[str] = []
    for value in (
        mechanism.get("mechanism_name"),
        mechanism.get("description"),
        mechanism.get("expected_behavior"),
        mechanism.get("evidence_text"),
        param.get("name"),
    ):
        text = _clean_text(value)
        if text:
            raw_terms.append(text)

    for hint in mechanism.get("related_code_hint", []):
        raw_terms.append(_clean_text(hint))
    for hint in param.get("code_hint", []):
        raw_terms.append(_clean_text(hint))
    for tag in mechanism.get("semantic_tags", []):
        raw_terms.append(_clean_text(tag))
    if claim_shape == "runtime_state":
        raw_terms.append("storage")
    return _dedupe(
        raw_terms
        + [word for text in raw_terms for word in _to_snake_words(text) if len(word) > 2]
    )[:24]


def _claim_text(mechanism: dict, param: dict, object_text: str) -> str:
    mech_name = _clean_text(mechanism.get("mechanism_name")) or "Unnamed mechanism"
    param_name = _clean_text(param.get("name"))
    if param_name:
        return f"{mech_name}::{param_name} -> {object_text}".strip()
    return f"{mech_name} -> {object_text}".strip()


def _build_rule_id(mechanism_name: str, param_name: str) -> str:
    return f"{mechanism_name}::{param_name}" if param_name else mechanism_name


def _claim_parameters(param: dict) -> list[dict]:
    if not param:
        return []
    return [{
        "name": _clean_text(param.get("name")),
        "value": param.get("value"),
        "unit": param.get("unit"),
        "code_hint": list(param.get("code_hint", [])),
    }]


def _iter_claim_params(mechanism: dict) -> list[dict]:
    params = mechanism.get("parameters") or []
    if params:
        return params
    return [{"name": "", "value": None, "unit": None, "code_hint": []}]


def build_claims_from_mechanisms(
    mechanisms: list[dict],
    blockchain_name: str,
) -> list[dict]:
    claims: list[dict] = []
    for mechanism in mechanisms:
        mechanism_name = _clean_text(mechanism.get("mechanism_name")) or "unknown"
        mechanism_id = _clean_text(mechanism.get("id")) or _stable_id(
            blockchain_name,
            mechanism_name,
            mechanism.get("evidence_text"),
        )
        for param in _iter_claim_params(mechanism):
            param_name = _clean_text(param.get("name"))
            claim_shape = _claim_shape(mechanism, param)
            mutability_hint = _mutability_hint(mechanism, claim_shape)
            relation = _claim_relation(mechanism, param, mutability_hint)
            object_text = _claim_object_text(mechanism, param, relation)
            rule_id = _build_rule_id(mechanism_name, param_name)
            claim_id = _stable_id(
                blockchain_name,
                mechanism_id,
                rule_id,
                mechanism.get("evidence_text"),
            )
            module_hints = infer_module_hints(
                _clean_text(mechanism.get("evidence_text")) + " " + _clean_text(mechanism.get("description")),
                mechanism_name,
            )
            claim_record = {
                "claim_id": claim_id,
                "mechanism_id": mechanism_id,
                "claim_origin": "docs",
                "mechanism_origin": "docs",
                "blockchain_name": blockchain_name,
                "rule_id": rule_id,
                "rule_name": mechanism_name,
                "mechanism_name": mechanism_name,
                "description": _clean_text(mechanism.get("description")),
                "rule_type": _clean_text(mechanism.get("rule_type")) or "other",
                "parameters": _claim_parameters(param),
                "conditions": mechanism.get("conditions"),
                "expected_behavior": _clean_text(mechanism.get("expected_behavior")),
                "related_code_hint": list(mechanism.get("related_code_hint", [])),
                "semantic_tags": list(mechanism.get("semantic_tags", [])),
                "parameter_type": mechanism.get("parameter_type"),
                "expected_range": mechanism.get("expected_range"),
                "governance_changeable": bool(mechanism.get("governance_changeable", False)),
                "source_chunk": _clean_text(mechanism.get("source_chunk")),
                "evidence_text": _clean_text(mechanism.get("evidence_text")),
                "confidence": mechanism.get("confidence", 0.5),
                "needs_review": bool(mechanism.get("needs_review", False)),
                "inference_notes": _clean_text(mechanism.get("inference_notes")),
                "claim_scope": _claim_scope(claim_shape),
                "claim_text": _claim_text(mechanism, param, object_text),
                "claim_subject": param_name or mechanism_name,
                "claim_relation": relation,
                "claim_object_text": object_text,
                "doc_value": param.get("value"),
                "doc_unit": param.get("unit"),
                "value_type": _value_type(param, mechanism),
                "claim_shape": claim_shape,
                "mutability_hint": mutability_hint,
                "comparison_mode": _comparison_mode(claim_shape, param),
                "doc_seed_terms": _doc_seed_terms(mechanism, param, claim_shape),
                "module_hints": module_hints,
                "expected_symbol_kinds": _expected_symbol_kinds(claim_shape, mutability_hint),
                "expected_value_shape": _expected_value_shape(claim_shape, param),
            }
            claims.append(claim_record)
    return claims


def write_claims_jsonl(path: Path, claims: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for claim in claims:
            handle.write(json.dumps(claim, ensure_ascii=False) + "\n")
