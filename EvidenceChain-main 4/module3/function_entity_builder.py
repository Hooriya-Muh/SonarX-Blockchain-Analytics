from __future__ import annotations

import re
from collections import Counter
from typing import Any


_READ_OPS = {"get", "exists", "contains", "lookup", "find", "current", "load"}
_WRITE_OPS = {"insert", "put", "set", "append", "store", "write"}
_REMOVE_OPS = {"remove", "kill", "clear", "take", "drain", "prune"}
_SCHEDULE_OPS = {"schedule", "queue", "plan"}
_EMIT_OPS = {"deposit_event", "emit", "event"}


def _clean(text: str | None, fallback: str = "unknown") -> str:
    if not text:
        return fallback
    cleaned = str(text).replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    match = re.search(r"([A-Za-z_][A-Za-z0-9_:]*)", cleaned)
    if not match:
        return fallback
    return match.group(1).strip(":") or fallback


def _tokenize(text: str | None) -> set[str]:
    if not text:
        return set()
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text))
    return {tok.lower() for tok in re.findall(r"[A-Za-z0-9_]+", normalized)}


def _function_role(name: str, operations: set[str]) -> str:
    tokens = _tokenize(name)
    if tokens & {"validate", "check", "ensure", "should", "verify"}:
        return "function.guard"
    if "initialize" in tokens or "default" in tokens:
        return "function.initialization"
    if "session" in tokens and ("new" in tokens or "rotate" in tokens):
        return "function.rotation"
    if "session" in tokens and "for" in tokens:
        return "function.lookup"
    if operations & _REMOVE_OPS:
        return "function.pruning"
    if operations & _WRITE_OPS:
        return "function.update"
    if operations & _READ_OPS:
        return "function.lookup"
    if operations & _SCHEDULE_OPS:
        return "function.scheduling"
    return "function.other"


def _snippet_for_function(file_lines: list[str], function: str, fallback_line: int | None = None) -> str | None:
    if not file_lines:
        return None
    pattern = re.compile(rf"\b{re.escape(function)}\b")
    for idx, line in enumerate(file_lines):
        if pattern.search(line):
            start = max(0, idx - 1)
            end = min(len(file_lines), idx + 4)
            return "\n".join(file_lines[start:end]).strip()
    if fallback_line:
        idx = max(0, fallback_line - 1)
        start = max(0, idx - 1)
        end = min(len(file_lines), idx + 4)
        return "\n".join(file_lines[start:end]).strip()
    return None


def _collect_graph_symbols(fn_info: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for field in ("refs", "params"):
        for item in fn_info.get(field, []) or []:
            if item:
                names.add(str(item))
    for assignment in fn_info.get("assignments", []) or []:
        for field in ("lhs", "rhs"):
            for item in assignment.get(field, []) or []:
                if item:
                    names.add(str(item))
    for comp in fn_info.get("comparisons", []) or []:
        for item in comp.get("identifiers", []) or []:
            if item:
                names.add(str(item))
    for call in fn_info.get("call_arguments", []) or []:
        for item in call.get("identifiers", []) or []:
            if item:
                names.add(str(item))
    for state_op in fn_info.get("state_ops", []) or []:
        for item in state_op.get("identifiers", []) or []:
            if item:
                names.add(str(item))
    for ret in fn_info.get("returns", []) or []:
        for item in ret.get("identifiers", []) or []:
            if item:
                names.add(str(item))
    return names


def build_function_entities(groups: list[dict[str, Any]], file_content_cache: dict[str, list[str]]) -> None:
    for group in groups:
        fn_map: dict[tuple[str, str], dict[str, Any]] = {}
        symbol_names = {
            str(sym.get("symbol"))
            for sym in group.get("symbols", [])
            if sym.get("symbol")
        }

        for sym in group.get("symbols", []):
            file_path = sym.get("file") or ""
            for fact in sym.get("usage_facts", []):
                fn_name = _clean(fact.get("function"))
                if fn_name == "unknown":
                    continue
                key = (file_path, fn_name)
                entry = fn_map.setdefault(key, {
                    "id": fn_name,
                    "entity_type": "function",
                    "role": "function.other",
                    "file": file_path,
                    "lines": [],
                    "uses_symbols": set(),
                    "called_helpers": set(),
                    "observed_operations": set(),
                    "snippet": None,
                })
                entry["uses_symbols"].add(sym.get("symbol"))
                if fact.get("line"):
                    entry["lines"].append(int(fact["line"]))
                context = fact.get("context") or ""
                if context == "state_read":
                    entry["observed_operations"].add("get")
                elif context == "state_write":
                    entry["observed_operations"].add("set")
                elif context == "threshold_check":
                    entry["observed_operations"].add("check")
                elif context == "multiplicative_factor":
                    entry["observed_operations"].add("multiply")

            for edge in sym.get("call_edges", []):
                caller = _clean(edge.get("caller"))
                callee = _clean(edge.get("callee"))
                if caller == "unknown":
                    continue
                key = (file_path, caller)
                entry = fn_map.setdefault(key, {
                    "id": caller,
                    "entity_type": "function",
                    "role": "function.other",
                    "file": file_path,
                    "lines": [],
                    "uses_symbols": set(),
                    "called_helpers": set(),
                    "observed_operations": set(),
                    "snippet": None,
                })
                entry["uses_symbols"].add(sym.get("symbol"))
                if callee != "unknown":
                    entry["called_helpers"].add(callee)
                    entry["observed_operations"].update(tok for tok in _tokenize(callee) if tok)

        for edge in group.get("structural_edges", []):
            file_path = str(edge.get("file") or "")
            fn_name = _clean(edge.get("function") or edge.get("via_function"))
            if fn_name == "unknown":
                continue
            key = (file_path, fn_name)
            entry = fn_map.setdefault(key, {
                "id": fn_name,
                "entity_type": "function",
                "role": "function.other",
                "file": file_path,
                "lines": [],
                "uses_symbols": set(),
                "called_helpers": set(),
                "observed_operations": set(),
                "snippet": None,
            })
            source_symbol = edge.get("source_symbol") or edge.get("from")
            if source_symbol:
                entry["uses_symbols"].add(source_symbol)
            if edge.get("line"):
                entry["lines"].append(int(edge["line"]))

            edge_type = str(edge.get("edge_type") or edge.get("relation") or "")
            if edge_type == "compared_with":
                entry["observed_operations"].add("check")
            elif edge_type in {"assigned_to", "state_write"}:
                entry["observed_operations"].add("set")
            elif edge_type == "state_read":
                entry["observed_operations"].add("get")
            elif edge_type == "returned_from":
                entry["observed_operations"].add("return")

            target_kind = str(edge.get("target_kind") or edge.get("to_entity_type") or "")
            target_symbol = _clean(edge.get("target_symbol") or edge.get("to"))
            if target_symbol != "unknown" and target_kind in {"function", "accessor"}:
                entry["called_helpers"].add(target_symbol)
                entry["observed_operations"].update(tok for tok in _tokenize(target_symbol) if tok)

        for file_graph in group.get("file_graphs", []):
            file_path = str(file_graph.get("file") or "")
            functions = (file_graph.get("graph", {}) or {}).get("functions", {}) or {}
            for fn_name, fn_info in functions.items():
                key = (file_path, str(fn_name))
                entry = fn_map.setdefault(key, {
                    "id": str(fn_name),
                    "entity_type": "function",
                    "role": "function.other",
                    "file": file_path,
                    "lines": [],
                    "uses_symbols": set(),
                    "called_helpers": set(),
                    "observed_operations": set(),
                    "snippet": None,
                })
                entry["lines"].append(int(fn_info.get("line") or 0))
                mentioned = _collect_graph_symbols(fn_info) & symbol_names
                entry["uses_symbols"].update(mentioned)
                entry["called_helpers"].update(str(call) for call in (fn_info.get("calls") or []) if call)
                if fn_info.get("comparisons"):
                    entry["observed_operations"].add("check")
                if fn_info.get("assignments"):
                    entry["observed_operations"].add("set")
                if fn_info.get("state_ops"):
                    for state_op in fn_info.get("state_ops", []) or []:
                        kind = str(state_op.get("kind") or "")
                        if kind == "read":
                            entry["observed_operations"].add("get")
                        elif kind == "write":
                            entry["observed_operations"].add("set")
                if fn_info.get("returns"):
                    entry["observed_operations"].add("return")
                for helper in fn_info.get("calls", []) or []:
                    entry["observed_operations"].update(tok for tok in _tokenize(helper) if tok)

        function_entities: list[dict[str, Any]] = []
        for (file_path, fn_name), entry in sorted(fn_map.items()):
            ops = {op for op in entry["observed_operations"] if op}
            entry["role"] = _function_role(fn_name, ops)
            lines = sorted(set(entry["lines"]))
            file_lines = file_content_cache.get(file_path, [])
            snippet = _snippet_for_function(file_lines, fn_name, lines[0] if lines else None)
            function_entities.append({
                "id": entry["id"],
                "entity_type": "function",
                "role": entry["role"],
                "file": file_path,
                "lines": lines[:6],
                "uses_symbols": sorted(sym for sym in entry["uses_symbols"] if sym),
                "called_helpers": sorted(entry["called_helpers"])[:15],
                "observed_operations": sorted(ops),
                "snippet": snippet,
            })

        group["function_entities"] = function_entities
        group["function_index"] = {
            fn["id"]: fn for fn in function_entities
        }


def summarize_function_operations(function_entity: dict[str, Any]) -> dict[str, int]:
    counter = Counter(function_entity.get("observed_operations", []))
    return dict(counter)
