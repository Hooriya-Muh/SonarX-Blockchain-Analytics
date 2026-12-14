from __future__ import annotations

import re
from typing import Any

from relation_classifier import RelationClassifier

_LIMIT_TOKENS = {"max", "min", "limit", "bound", "quota", "entry", "entries", "count", "size", "cap"}
_DELAY_TOKENS = {"duration", "period", "delay", "era", "session", "offset", "retention", "unbond"}
_SCALE_TOKENS = {"reward", "ratio", "fraction", "weight", "fee", "rate", "multiplier"}
_STATE_HINTS = {"map", "queue", "index", "session", "validator", "nominator", "bonded", "era", "storage"}


def _tokenize(text: str | None) -> set[str]:
    if not text:
        return set()
    normalized = str(text).replace("_", " ")
    pieces = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", normalized)
    return {tok.lower() for tok in pieces if tok}


def _normalize_function_name(text: str | None) -> str:
    if not text:
        return ""
    return str(text).split("(")[0].strip()


def _graph_identifiers(fn_info: dict[str, Any]) -> set[str]:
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
    for ret in fn_info.get("returns", []) or []:
        for item in ret.get("identifiers", []) or []:
            if item:
                names.add(str(item))
    for state_op in fn_info.get("state_ops", []) or []:
        for item in state_op.get("identifiers", []) or []:
            if item:
                names.add(str(item))
    return names


def _structural_pair_support(group: dict[str, Any]) -> set[tuple[str, str, str]]:
    support: set[tuple[str, str, str]] = set()
    for edge in group.get("structural_edges", []):
        fn_name = _normalize_function_name(edge.get("function") or edge.get("via_function"))
        edge_type = str(edge.get("edge_type") or edge.get("relation") or "")
        src_name = str(edge.get("source_symbol") or edge.get("from") or "")
        dst_name = str(edge.get("target_symbol") or edge.get("to") or "")
        if not fn_name or not src_name or not dst_name:
            continue
        support.add((fn_name, src_name, dst_name))
        if edge_type == "compared_with":
            support.add((fn_name, dst_name, src_name))
    return support


def _entity_from_symbol(sym: dict[str, Any]) -> dict[str, Any]:
    role = sym.get("semantic_role") or ""
    entity_type = _entity_type_from_symbol(sym)
    return {
        "id": sym.get("symbol"),
        "symbol_id": sym.get("symbol_id"),
        "entity_type": entity_type,
        "role": role,
        "file": sym.get("file"),
        "line": sym.get("line"),
        "raw_value": sym.get("raw_value"),
        "lineage": sym.get("lineage"),
    }


def _entity_type_from_symbol(sym: dict[str, Any]) -> str:
    role = str(sym.get("semantic_role") or "")
    evidence_type = str(sym.get("evidence_type") or "")
    tokens = _tokenize(sym.get("symbol")) | _tokenize(sym.get("rule_name")) | _tokenize(sym.get("file"))
    if (
        role.startswith("parameter.")
        or evidence_type == "scalar_parameter"
        or bool(tokens & (_LIMIT_TOKENS | _DELAY_TOKENS | _SCALE_TOKENS))
    ):
        entity_type = "parameter"
    elif role.startswith("state.") or evidence_type == "runtime_state":
        entity_type = "state"
    elif role.startswith("structure.") or evidence_type == "structural_presence":
        entity_type = "structural"
    else:
        entity_type = "symbol"
    return entity_type


def _is_limit_parameter(sym: dict[str, Any]) -> bool:
    tokens = _tokenize(sym.get("symbol")) | _tokenize(sym.get("rule_name")) | _tokenize(sym.get("file"))
    role = sym.get("semantic_role") or ""
    return bool(tokens & _LIMIT_TOKENS) or role == "parameter.threshold"


def _relation_for_parameter(symbol: dict[str, Any], state: dict[str, Any], function_entity: dict[str, Any]) -> str:
    role = symbol.get("semantic_role") or ""
    fn_ops = set(function_entity.get("observed_operations", []))
    symbol_tokens = _tokenize(symbol.get("symbol")) | _tokenize(symbol.get("rule_name"))
    state_tokens = _tokenize(state.get("symbol"))
    if role.startswith("parameter.threshold") or _is_limit_parameter(symbol):
        return "used_as_limit_for"
    if role.startswith("parameter.duration") or symbol_tokens & _DELAY_TOKENS:
        return "used_as_delay_for"
    if role.startswith("parameter.multiplier") or role.startswith("parameter.conversion") or symbol_tokens & _SCALE_TOKENS:
        return "used_as_scale_for"
    if fn_ops & {"remove", "kill", "insert", "set", "put"} or state_tokens & _STATE_HINTS:
        return "used_as_threshold_for"
    return "consulted_in"


def _relation_for_state(function_entity: dict[str, Any]) -> str:
    fn_id = str(function_entity.get("id") or "")
    fn_role = str(function_entity.get("role") or "")
    ops = set(function_entity.get("observed_operations", []))
    if "initialize" in _tokenize(fn_id) or fn_role == "function.initialization":
        return "initialized_in"
    if ops & {"remove", "kill", "clear", "prune", "drain"}:
        return "pruned_by"
    if ops & {"insert", "put", "set", "append", "store", "write"}:
        return "updated_in"
    if ops & {"get", "exists", "contains", "lookup", "find"} or fn_role == "function.lookup":
        return "queried_by"
    return "consulted_in"


def _build_process_entities(group: dict[str, Any]) -> list[dict[str, Any]]:
    entities = [_entity_from_symbol(sym) for sym in group.get("symbols", []) if sym.get("symbol")]
    entities.extend(group.get("function_entities", []))
    return entities


def _collect_symbol_function_links(group: dict[str, Any]) -> dict[str, set[str]]:
    links: dict[str, set[str]] = {}
    for sym in group.get("symbols", []):
        sym_name = sym.get("symbol")
        if not sym_name:
            continue
        linked_functions = links.setdefault(sym_name, set())
        for fact in sym.get("usage_facts", []):
            fn = fact.get("function")
            if fn:
                linked_functions.add(_normalize_function_name(fn))
        for edge in sym.get("call_edges", []):
            if edge.get("caller"):
                linked_functions.add(_normalize_function_name(edge["caller"]))
        for fn in sym.get("used_in_functions", []):
            clean = _normalize_function_name(fn)
            if clean:
                linked_functions.add(clean)
    for edge in group.get("structural_edges", []):
        fn_name = _normalize_function_name(edge.get("function") or edge.get("via_function"))
        if not fn_name:
            continue
        src_name = str(edge.get("source_symbol") or edge.get("from") or "")
        dst_name = str(edge.get("target_symbol") or edge.get("to") or "")
        if src_name in links:
            links[src_name].add(fn_name)
        if dst_name in links and str(edge.get("target_kind") or edge.get("to_entity_type") or "") not in {"function", "accessor"}:
            links[dst_name].add(fn_name)
    for file_graph in group.get("file_graphs", []):
        graph = file_graph.get("graph", {})
        for fn_name, fn_info in (graph.get("functions", {}) or {}).items():
            mentioned = _graph_identifiers(fn_info)
            if not mentioned:
                continue
            for sym_name, linked_functions in links.items():
                if sym_name in mentioned:
                    linked_functions.add(str(fn_name))
    return links


def _append_edge(process_edges: list[dict[str, Any]], seen: set[tuple[str, str, str, str]], edge: dict[str, Any], classifier: RelationClassifier | None) -> None:
    edge["heuristic_relation"] = edge.get("relation")
    if classifier is not None:
        predicted_relation, score = classifier.predict(edge)
        edge["relation"] = predicted_relation
        edge["relation_confidence"] = round(score, 6)
    key = (
        str(edge.get("from")),
        str(edge.get("to")),
        str(edge.get("relation")),
        str(edge.get("via_function")),
    )
    if key in seen:
        return
    seen.add(key)
    process_edges.append(edge)


def build_process_edges(groups: list[dict[str, Any]], classifier: RelationClassifier | None = None) -> None:
    for group in groups:
        entities = _build_process_entities(group)
        group["entities"] = entities
        function_index = group.get("function_index", {})
        symbol_function_links = _collect_symbol_function_links(group)
        pair_support = _structural_pair_support(group)

        process_edges: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str, str]] = set()
        states = [sym for sym in group.get("symbols", []) if _entity_type_from_symbol(sym) == "state"]
        parameters = [sym for sym in group.get("symbols", []) if _entity_type_from_symbol(sym) == "parameter"]

        for state in states:
            for fn_name in symbol_function_links.get(state.get("symbol"), set()):
                function_entity = function_index.get(fn_name)
                if not function_entity:
                    continue
                relation = _relation_for_state(function_entity)
                key = (state.get("symbol"), fn_name, relation, function_entity.get("file") or "")
                if key in seen:
                    continue
                _append_edge(process_edges, seen, {
                    "from": state.get("symbol"),
                    "from_entity_type": "state",
                    "source_role": state.get("semantic_role"),
                    "to": fn_name,
                    "to_entity_type": "function",
                    "target_role": function_entity.get("role"),
                    "relation": relation,
                    "via_function": fn_name,
                    "file": function_entity.get("file"),
                    "snippet": function_entity.get("snippet"),
                    "evidence": {
                        "source": "function_membership",
                        "function_role": function_entity.get("role"),
                        "operations": function_entity.get("observed_operations", []),
                        "uses_symbols": function_entity.get("uses_symbols", []),
                    },
                }, classifier)

        for param in parameters:
            param_functions = symbol_function_links.get(param.get("symbol"), set())
            for fn_name in param_functions:
                function_entity = function_index.get(fn_name)
                if not function_entity:
                    continue
                key = (param.get("symbol"), fn_name, "consulted_in", function_entity.get("file") or "")
                if key not in seen:
                    _append_edge(process_edges, seen, {
                        "from": param.get("symbol"),
                        "from_entity_type": "parameter",
                        "source_role": param.get("semantic_role"),
                        "to": fn_name,
                        "to_entity_type": "function",
                        "target_role": function_entity.get("role"),
                        "relation": "consulted_in",
                        "via_function": fn_name,
                        "file": function_entity.get("file"),
                        "snippet": function_entity.get("snippet"),
                        "evidence": {
                            "source": "function_membership",
                            "function_role": function_entity.get("role"),
                            "operations": function_entity.get("observed_operations", []),
                            "uses_symbols": function_entity.get("uses_symbols", []),
                        },
                    }, classifier)
                for state in states:
                    if fn_name not in symbol_function_links.get(state.get("symbol"), set()):
                        continue
                    supported = (str(fn_name), str(param.get("symbol")), str(state.get("symbol"))) in pair_support
                    # Skip genesis-scope co-occurrences: BuildGenesisConfig::build() is the
                    # only Substrate function named exactly "build" and it has no expression-level
                    # data flow from config params to storage items.
                    if not supported and fn_name == "build":
                        continue
                    relation = _relation_for_parameter(param, state, function_entity)
                    key = (param.get("symbol"), state.get("symbol"), relation, fn_name)
                    if key in seen:
                        continue
                    _append_edge(process_edges, seen, {
                        "from": param.get("symbol"),
                        "from_entity_type": "parameter",
                        "source_role": param.get("semantic_role"),
                        "to": state.get("symbol"),
                        "to_entity_type": "state",
                        "target_role": state.get("semantic_role"),
                        "relation": relation,
                        "via_function": fn_name,
                        "file": function_entity.get("file"),
                        "snippet": function_entity.get("snippet"),
                        "evidence": {
                            "source": "structural_projection" if supported else "function_cooccurrence",
                            "function_role": function_entity.get("role"),
                            "operations": function_entity.get("observed_operations", []),
                            "supported_by_structural_edge": supported,
                        },
                    }, classifier)

        for symbol_name, chain in (group.get("const_chain") or {}).items():
            if not chain:
                continue
            root = chain[0]
            fqname = root.get("fqname")
            if not fqname:
                continue
            relation = "derived_from_const"
            key = (symbol_name, fqname, relation, "const_chain")
            if key in seen:
                continue
            _append_edge(process_edges, seen, {
                "from": symbol_name,
                "from_entity_type": "symbol",
                "source_role": next((sym.get("semantic_role") for sym in group.get("symbols", []) if sym.get("symbol") == symbol_name), ""),
                "to": fqname,
                "to_entity_type": "constant_source",
                "target_role": "constant_source",
                "relation": relation,
                "via_function": None,
                "file": None,
                "snippet": root.get("value_expr"),
                "evidence": {
                    "source": "const_chain",
                    "chain_length": len(chain),
                    "value_expr": root.get("value_expr"),
                },
            }, classifier)

        group["process_edges"] = process_edges
