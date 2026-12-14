from __future__ import annotations

import re
from typing import Any


def _infer_edge_type(source: dict[str, Any], operation: str) -> str:
    role = source.get("semantic_role") or ""
    if operation == "write":
        return "writes"
    if operation == "read":
        return "reads"
    if operation == "gate":
        if role.startswith("parameter.threshold"):
            return "limits"
        return "guards"
    if operation == "emit_event":
        return "emits"
    if role.startswith("handler.reward") or role.startswith("handler.slash"):
        return "emits"
    if role.startswith("parameter.multiplier"):
        return "scales"
    if role.startswith("parameter.conversion"):
        return "converts"
    if role.startswith("parameter.duration"):
        return "controls"
    if role.startswith("state.queue"):
        return "queues"
    if role.startswith("structure.index"):
        return "indexes"
    return "derived_from"


def _edge_type_from_call(source: dict[str, Any], callee: str | None) -> str:
    role = source.get("semantic_role") or ""
    callee_text = (callee or "").lower()
    if role.startswith("parameter.threshold") or re.search(r"\bensure\b|\bcheck\b|\bvalidate\b", callee_text):
        return "guards"
    if role.startswith("parameter.multiplier"):
        return "scales"
    if role.startswith("parameter.conversion") or "convert" in callee_text:
        return "converts"
    if role.startswith("parameter.duration"):
        return "controls"
    if role.startswith("state.queue"):
        return "queues"
    if role.startswith("structure.index"):
        return "indexes"
    if role.startswith("state."):
        return "reads"
    return "derived_from"


def build_typed_edges(groups: list[dict[str, Any]]) -> None:
    for group in groups:
        typed_edges: list[dict[str, Any]] = []
        symbol_by_name = {
            str(sym.get("symbol")): sym
            for sym in group.get("symbols", [])
            if sym.get("symbol")
        }
        for flow in group.get("data_flow", []):
            source_symbol = symbol_by_name.get(str(flow.get("from")))
            if not source_symbol:
                continue
            typed_edges.append({
                "from": flow.get("from"),
                "from_symbol_id": source_symbol.get("symbol_id"),
                "to": flow.get("to"),
                "type": _infer_edge_type(source_symbol, flow.get("operation", "read")),
                "source": "data_flow",
                "in_function": flow.get("in_function"),
                "confidence": round(source_symbol.get("role_confidence", 0.55), 4),
            })
        for sym in group.get("symbols", []):
            for edge in sym.get("call_edges", []):
                typed_edges.append({
                    "from": sym.get("symbol"),
                    "from_symbol_id": sym.get("symbol_id"),
                    "to": edge.get("callee"),
                    "type": _edge_type_from_call(sym, edge.get("callee")),
                    "source": "call_graph",
                    "in_function": edge.get("caller"),
                    "confidence": round(max(0.55, float(sym.get("role_confidence", 0.55)) - 0.05), 4),
                })
        seen: set[tuple[str, str, str, str]] = set()
        deduped: list[dict[str, Any]] = []
        for edge in typed_edges:
            key = (str(edge.get("from")), str(edge.get("to")), str(edge.get("type")), str(edge.get("in_function")))
            if key not in seen:
                seen.add(key)
                deduped.append(edge)
        group["typed_edges"] = deduped
