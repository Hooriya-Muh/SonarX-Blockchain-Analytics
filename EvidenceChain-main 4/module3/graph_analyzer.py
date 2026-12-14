from __future__ import annotations

from collections import Counter
from typing import Any


def _score_node(sym: dict[str, Any]) -> float:
    score = 0.0
    if sym.get("raw_value") is not None:
        score += 2.0
    if sym.get("lineage") == "GOVERNANCE_DYNAMIC":
        score += 1.2
    score += min(2.0, 0.15 * len(sym.get("usage_facts", [])))
    score += min(2.0, 0.08 * len(sym.get("call_edges", [])))
    score += float(sym.get("role_confidence", 0.0))
    return round(score, 3)


def _top_nodes(symbols: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    ranked = sorted(symbols, key=_score_node, reverse=True)[:limit]
    return [
        {
            "symbol": sym.get("symbol"),
            "symbol_id": sym.get("symbol_id"),
            "semantic_role": sym.get("semantic_role"),
            "lineage": sym.get("lineage"),
            "raw_value": sym.get("raw_value"),
            "score": _score_node(sym),
        }
        for sym in ranked
    ]


def _derive_mechanism_focus(symbols: list[dict[str, Any]]) -> str:
    role_prefixes = [str(sym.get("semantic_role", "")).split(".", 1)[0] for sym in symbols if sym.get("semantic_role")]
    if not role_prefixes:
        return "mixed"
    prefix = Counter(role_prefixes).most_common(1)[0][0]
    return prefix or "mixed"


def _collect_files(symbols: list[dict[str, Any]], limit: int = 5) -> list[str]:
    counter = Counter(sym.get("file") for sym in symbols if sym.get("file"))
    return [path for path, _ in counter.most_common(limit)]


def _collect_functions(group: dict[str, Any], limit: int = 6) -> list[str]:
    counter: Counter[str] = Counter()
    for call in group.get("call_graph", []):
        fn = call.get("function")
        if fn:
            counter[fn] += len(call.get("uses", [])) + max(1, len(call.get("calls", [])))
    for flow in group.get("data_flow", []):
        fn = flow.get("in_function")
        if fn:
            counter[fn] += 1
    return [fn for fn, _ in counter.most_common(limit)]


def _relationship_summary(typed_edges: list[dict[str, Any]], limit: int = 6) -> list[str]:
    phrases: list[str] = []
    for edge in typed_edges[:limit]:
        src = edge.get("from")
        dst = edge.get("to")
        etype = edge.get("type")
        if src and dst and etype:
            phrases.append(f"{src} -> {etype} -> {dst}")
    return phrases


def _value_resolution(symbols: list[dict[str, Any]]) -> dict[str, Any]:
    resolved = [sym.get("symbol") for sym in symbols if sym.get("raw_value") is not None]
    unresolved = [sym.get("symbol") for sym in symbols if sym.get("raw_value") is None]
    return {
        "resolved_symbols": resolved[:8],
        "unresolved_symbols": unresolved[:8],
        "resolved_count": len(resolved),
        "unresolved_count": len(unresolved),
    }


def _build_narrative(group: dict[str, Any], focus: str, top_nodes: list[dict[str, Any]], edge_counter: Counter[str]) -> str:
    mechanism_name = group.get("resolved_mechanism_name") or group.get("mechanism_name") or group.get("mechanism_id") or "mechanism"
    primary = top_nodes[0]["symbol"] if top_nodes else "no primary symbol"
    edge_bits = ", ".join(f"{etype}={count}" for etype, count in edge_counter.most_common(3)) or "no typed edges"
    docs_linked = "docs-linked" if group.get("primary_claim_id") else "code-only"
    return (
        f"{mechanism_name} is a {docs_linked} {focus}-focused mechanism group centered on {primary}; "
        f"the strongest observed relations are {edge_bits}."
    )


def summarize_group(group: dict[str, Any]) -> dict[str, Any]:
    symbols = group.get("symbols", [])
    typed_edges = group.get("typed_edges", [])
    edge_counter = Counter(edge.get("type") for edge in typed_edges if edge.get("type"))
    role_counter = Counter(sym.get("semantic_role") for sym in symbols if sym.get("semantic_role"))
    top_nodes = _top_nodes(symbols)
    docs_linked = bool(group.get("primary_claim_id"))
    focus = _derive_mechanism_focus(symbols)
    files = _collect_files(symbols)
    functions = _collect_functions(group)
    value_resolution = _value_resolution(symbols)
    return {
        "node_count": len(symbols),
        "typed_edge_count": len(typed_edges),
        "top_edge_types": dict(edge_counter.most_common(5)),
        "top_roles": dict(role_counter.most_common(5)),
        "focus": focus,
        "docs_linked": docs_linked,
        "files": files,
        "functions": functions,
        "value_resolution": value_resolution,
        "relationship_summary": _relationship_summary(typed_edges),
        "key_nodes": top_nodes,
        "narrative": _build_narrative(group, focus, top_nodes, edge_counter),
    }


def flags_for_group(group: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    symbols = group.get("symbols", [])
    if len(symbols) == 1:
        flags.append("singleton_group")
    if not group.get("typed_edges"):
        flags.append("no_typed_edges")
    if not group.get("data_flow"):
        flags.append("no_data_flow")
    if not group.get("call_graph"):
        flags.append("no_call_graph")
    if not group.get("primary_claim_id"):
        flags.append("code_only_group")
    if all(sym.get("raw_value") is None for sym in symbols):
        flags.append("no_resolved_values")
    return flags
