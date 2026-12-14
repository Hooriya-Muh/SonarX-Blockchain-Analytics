"""
module3/data_flow_tracer.py — Convert usage_facts into data flow edges.

Symbols whose all usage_facts are 'definition_only' are excluded.
"""

from __future__ import annotations

import re


_OPERATION_MAP: dict[str, str] = {
    "multiplicative_factor": "multiply",
    "threshold_check":       "gate",
    "state_read":            "read",
    "state_write":           "write",
    "function_param":        "pass",
}


def _clean_identifier(text: str | None, fallback: str = "unknown") -> str:
    if not text:
        return fallback
    cleaned = str(text).replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    match = re.search(r"([A-Za-z_][A-Za-z0-9_:]*)", cleaned)
    if not match:
        return fallback
    candidate = match.group(1).strip(":")
    return candidate or fallback


def _infer_data_flow_to(
    symbol: str,
    usage_fact: dict,
    file_lines: list[str],
) -> str:
    """
    Infer the 'to' field of a data flow edge from surrounding lines.
    Best-effort: falls back to {fn}_output.
    """
    ctx = usage_fact.get("context", "")
    fn = _clean_identifier(usage_fact.get("function"), "unknown")
    line_no = usage_fact.get("line") or 1
    idx = line_no - 1
    window = file_lines[max(0, idx - 1) : idx + 3]
    text = "\n".join(window)
    s = re.escape(symbol)

    if ctx == "multiplicative_factor":
        m = re.search(rf"(?:let\s+(?:mut\s+)?(\w+)|(\w+)\s*[+*]?=)[^\n]*\b{s}\b", text)
        if m:
            return m.group(1) or m.group(2) or f"{fn}_amount"
        return f"{fn}_amount"

    if ctx == "threshold_check":
        return f"{fn}_gate"

    if ctx == "state_read":
        m = re.search(rf"(?:let\s+(?:mut\s+)?(\w+)|(\w+)\s*=)[^\n]*{s}", text)
        if m:
            return m.group(1) or m.group(2) or f"{fn}_input"
        return f"{fn}_input"

    if ctx == "state_write":
        return f"{fn}_storage"

    if ctx == "function_param":
        m = re.search(rf"(\w+)\s*\([^)]*\b{s}\b", text)
        return _clean_identifier(m.group(1), fn) if m else fn

    return f"{fn}_output"


def trace_data_flows(groups: list[dict], file_content_cache: dict | None = None) -> None:
    """
    Populate 'data_flow' on each group in-place.

    data_flow: [
      {
        "from": symbol_name,
        "to": inferred_target,
        "operation": str,
        "in_function": fn_name
      },
      ...
    ]

    Symbols where all usage_facts.context == "definition_only" are skipped.
    """
    if file_content_cache is None:
        file_content_cache = {}

    for group in groups:
        data_flow: list[dict] = []
        seen_edges: set[tuple] = set()

        structural_edges = group.get("structural_edges", [])
        if structural_edges:
            for edge in structural_edges:
                edge_type = str(edge.get("edge_type") or "")
                if edge_type == "assigned_to":
                    operation = "write"
                elif edge_type == "compared_with":
                    operation = "gate"
                elif edge_type == "passed_to":
                    operation = "pass"
                elif edge_type == "state_read":
                    operation = "read"
                elif edge_type == "state_write":
                    operation = "write"
                else:
                    continue
                src = str(edge.get("source_symbol") or "")
                dst = str(edge.get("target_symbol") or "")
                fn_name = _clean_identifier(edge.get("function"), "unknown")
                edge_key = (src, dst, operation, fn_name)
                if src and dst and edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    data_flow.append({
                        "from": src,
                        "to": dst,
                        "operation": operation,
                        "in_function": fn_name,
                    })
            if data_flow:
                group["data_flow"] = data_flow
                continue

        for sym in group.get("symbols", []):
            sym_name = sym.get("symbol") or ""
            if not sym_name or sym_name == "NOT_FOUND":
                continue

            usage_facts = sym.get("usage_facts", [])
            # Skip symbols where every fact is definition_only
            non_def = [f for f in usage_facts if f.get("context") != "definition_only"]
            if not non_def:
                continue

            sym_file = sym.get("file") or ""
            # Lazy-load file lines for 'to' inference
            lines: list[str] = []
            if sym_file and sym_file not in file_content_cache:
                # Cache miss — caller should pre-populate if efficiency matters
                pass
            lines = file_content_cache.get(sym_file, [])

            for fact in non_def:
                ctx = fact.get("context", "")
                operation = _OPERATION_MAP.get(ctx)
                if not operation:
                    continue
                fn_name = _clean_identifier(fact.get("function"), "unknown")
                to_target = _infer_data_flow_to(sym_name, fact, lines)

                edge_key = (sym_name, to_target, operation, fn_name)
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)

                data_flow.append({
                    "from": sym_name,
                    "to": to_target,
                    "operation": operation,
                    "in_function": fn_name,
                })

        group["data_flow"] = data_flow
