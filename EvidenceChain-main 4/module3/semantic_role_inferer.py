from __future__ import annotations

import re
from typing import Any


_DURATION_TOKENS = {"duration", "period", "era", "session", "delay", "offset", "retention", "unbond"}
_THRESHOLD_TOKENS = {"threshold", "min", "max", "limit", "count", "bound", "quota", "size", "entry", "entries", "cap"}
_SCALE_TOKENS = {"fraction", "ratio", "multiplier", "weight", "fee", "rate", "reward", "slash"}
_FUNCTION_TOKENS = {"on", "apply", "update", "convert", "reward", "slash", "withdraw", "bond", "unbond"}


def _tokenize(text: str | None) -> set[str]:
    if not text:
        return set()
    normalized = str(text).replace("_", " ")
    pieces = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", normalized)
    return {tok.lower() for tok in pieces if tok}


def infer_semantic_role(symbol: dict[str, Any]) -> tuple[str, float]:
    tokens = _tokenize(symbol.get("symbol")) | _tokenize(symbol.get("rule_name")) | _tokenize(symbol.get("file"))
    evidence_type = symbol.get("evidence_type", "semantic")
    lineage = symbol.get("lineage") or ""
    usage_facts = symbol.get("usage_facts", []) or []
    used_in_comparison = any(str(fact.get("context") or "") == "threshold_check" for fact in usage_facts)
    if evidence_type == "scalar_parameter":
        if tokens & {"entry", "entries", "count", "size", "cap", "limit", "quota", "bound"}:
            return "parameter.threshold", 0.86
        if tokens & _DURATION_TOKENS:
            return "parameter.duration", 0.86
        if tokens & _SCALE_TOKENS:
            if "weight" in tokens and "fee" in tokens:
                return "parameter.conversion", 0.8
            return "parameter.multiplier", 0.82
        if tokens & _THRESHOLD_TOKENS:
            return "parameter.threshold", 0.84
        return "parameter.scalar", 0.7
    if evidence_type == "runtime_state":
        if used_in_comparison and (tokens & _THRESHOLD_TOKENS or "bond" in tokens):
            return "parameter.threshold", 0.83
        if used_in_comparison and tokens & _DURATION_TOKENS:
            return "parameter.duration", 0.82
        if "queue" in tokens or "pending" in tokens:
            return "state.queue", 0.8
        if tokens & {"rewarded", "exposure", "nominators", "backing", "backing"}:
            return "accumulator", 0.77
        if tokens & {"validators", "nominators", "keys"}:
            return "state.membership", 0.78
        if tokens & {"active", "current", "last"}:
            return "state.current", 0.8
        if lineage == "GOVERNANCE_DYNAMIC":
            return "state.governed", 0.74
        return "state.runtime", 0.68
    if evidence_type == "structural_presence":
        if tokens & {"map", "keys", "set", "list"}:
            return "structure.index", 0.76
        return "structure.presence", 0.7
    if tokens & {"convert", "weight", "fee"}:
        return "function.calculation", 0.76
    if tokens & {"reward", "payout"}:
        return "handler.reward", 0.78
    if tokens & {"slash", "offence", "equivocation"}:
        return "handler.slash", 0.8
    if "threshold" in tokens:
        return "function.guard", 0.72
    if tokens & _FUNCTION_TOKENS:
        return "function.transition", 0.68
    return "semantic.other", 0.55


def annotate_semantic_roles(groups: list[dict[str, Any]]) -> None:
    for group in groups:
        for sym in group.get("symbols", []):
            role, confidence = infer_semantic_role(sym)
            sym["semantic_role"] = role
            sym["role_confidence"] = round(confidence, 4)
