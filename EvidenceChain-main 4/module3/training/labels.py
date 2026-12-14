from __future__ import annotations

import re
from typing import Any


EVIDENCE_TYPES = (
    "scalar_parameter",
    "runtime_state",
    "structural_presence",
    "semantic_rule",
    "unknown",
)

ROUTE_LABELS = (
    "passthrough",
    "rpc_only",
    "regex_extract",
    "needs_review",
    "llama_fallback",
)


_STATE_MARKERS = (
    "active",
    "current",
    "session",
    "epoch",
    "era",
    "index",
    "indices",
    "keys",
    "next",
    "last",
)

_STRUCTURAL_MARKERS = (
    "keys",
    "indices",
    "list",
    "map",
    "authorities",
    "points",
    "rewards",
    "claims",
)


def is_docs_seeded(record: dict[str, Any]) -> bool:
    return not str(record.get("rule_id", "")).startswith("CODE_ONLY::")


def has_usable_raw_value(value: Any) -> bool:
    if value is None:
        return False
    v = str(value).strip()
    if not v:
        return False
    for prefix in ('b"', "b'", 'hex!(', 'vec![', '"', "'"):
        if v.startswith(prefix):
            return False
    if any(c in v for c in ("{", "::", "(")):
        return False
    return bool(re.match(r"^[+-]?[\d][\d_]*(?:\.[\d_]+)?(?:[eE][+-]?[\d]+)?%?$", v))


def _symbol_text(record: dict[str, Any]) -> str:
    return " ".join(
        str(x or "")
        for x in (
            record.get("symbol"),
            record.get("rule_name"),
            record.get("rule_id"),
            record.get("claim_text"),
        )
    ).lower()


def infer_evidence_type(record: dict[str, Any]) -> str:
    claim_shape = str(record.get("claim_shape") or "").strip().lower()
    if claim_shape == "runtime_state":
        return "runtime_state"
    if claim_shape in {"behavior_rule", "distribution_rule"}:
        return "semantic_rule"
    if claim_shape == "structural_presence":
        return "structural_presence"
    if has_usable_raw_value(record.get("raw_value")):
        return "scalar_parameter"

    symbol_text = _symbol_text(record)
    onchain_shape = str(record.get("onchain_shape") or "").strip().lower()

    if any(marker in symbol_text for marker in _STATE_MARKERS):
        return "runtime_state"
    if onchain_shape in {"list", "struct"}:
        if any(marker in symbol_text for marker in _STATE_MARKERS):
            return "runtime_state"
        return "structural_presence"
    if any(marker in symbol_text for marker in _STRUCTURAL_MARKERS):
        if is_docs_seeded(record):
            return "semantic_rule"
        return "structural_presence"
    if is_docs_seeded(record):
        return "semantic_rule"
    return "unknown"


def infer_route_label(record: dict[str, Any], evidence_type: str | None = None) -> str:
    evidence_type = evidence_type or infer_evidence_type(record)
    extraction_layer = record.get("extraction_layer")
    grounding_status = str(record.get("grounding_status") or "").strip().lower()

    if extraction_layer == 3 or grounding_status == "needs_review":
        return "needs_review"
    if extraction_layer == 2:
        return "llama_fallback"
    if extraction_layer == 1:
        return "regex_extract"
    if evidence_type == "scalar_parameter" and has_usable_raw_value(record.get("raw_value")):
        return "passthrough"
    if evidence_type == "runtime_state" and bool(record.get("onchain_query")):
        return "rpc_only"
    if extraction_layer == 0:
        return "passthrough"
    return "needs_review"

