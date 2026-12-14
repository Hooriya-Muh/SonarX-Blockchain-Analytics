from __future__ import annotations

import json
import itertools
import re
from pathlib import Path
from typing import Any

try:
    from .path_a_extractor import _enrich_symbol_usage
    from .reference_graph import build_file_graph
except ImportError:
    from path_a_extractor import _enrich_symbol_usage
    from reference_graph import build_file_graph


def _jsonl_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_file_lines(abs_path: Path, file_content_cache: dict[str, list[str]]) -> list[str]:
    key = str(abs_path)
    if key not in file_content_cache:
        try:
            file_content_cache[key] = abs_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            file_content_cache[key] = []
    return file_content_cache[key]


def _snippet(file_rel: str, line_no: int, repo_dir: Path, file_content_cache: dict[str, list[str]]) -> str:
    abs_path = repo_dir / file_rel
    lines = _load_file_lines(abs_path, file_content_cache)
    if not lines:
        return ""
    idx = max(0, line_no - 1)
    start = max(0, idx - 2)
    end = min(len(lines), idx + 3)
    return "\n".join(lines[start:end]).strip()


def _file_symbol_names(symbols: list[dict[str, Any]]) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for symbol in symbols:
        file_rel = str(symbol.get("file") or "")
        name = str(symbol.get("symbol") or "")
        if not file_rel or not name or name == "NOT_FOUND":
            continue
        mapping.setdefault(file_rel, set()).add(name)
    return mapping


def _symbol_index(symbols: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for symbol in symbols:
        file_rel = str(symbol.get("file") or "")
        name = str(symbol.get("symbol") or "")
        if file_rel and name and name != "NOT_FOUND":
            result[(file_rel, name)] = symbol
    return result


def _matched_names(names: list[str], local_names: set[str]) -> list[str]:
    return [name for name in names if name in local_names]


def _resolve_local_target(preferred: str | None, fallback: str | None, local_symbol_names: set[str]) -> tuple[str, str]:
    owner = str(preferred or "").strip()
    callee = str(fallback or "").strip()
    if owner and owner in local_symbol_names:
        return owner, "symbol"
    if owner and owner[:1].isupper():
        return owner, "symbol_candidate"
    if callee and callee in local_symbol_names:
        return callee, "symbol"
    return callee, "function"


_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_COMPARE_RE = re.compile(r"(<=|>=|==|!=|<|>)")


def _build_assignment_sources(fn_info: dict[str, Any], local_symbol_names: set[str]) -> dict[str, list[dict[str, Any]]]:
    sources: dict[str, list[dict[str, Any]]] = {}
    assignments = sorted(fn_info.get("assignments", []) or [], key=lambda row: int(row.get("line") or 0))
    for assignment in assignments:
        line_no = int(assignment.get("line") or 0)
        rhs_tokens = [str(item) for item in (assignment.get("rhs") or []) if item]
        resolved: set[str] = set(_matched_names(rhs_tokens, local_symbol_names))
        for token in rhs_tokens:
            for prior in sources.get(token, []):
                if int(prior.get("line") or 0) < line_no:
                    resolved.update(str(sym) for sym in (prior.get("symbols") or []) if sym)
        if not resolved:
            continue
        for lhs_name in (assignment.get("lhs") or []):
            if not lhs_name:
                continue
            sources.setdefault(str(lhs_name), []).append({
                "line": line_no,
                "symbols": sorted(resolved),
            })
    return sources


def _resolve_identifier_sources(
    identifiers: list[str],
    line_no: int,
    assignment_sources: dict[str, list[dict[str, Any]]],
    local_symbol_names: set[str],
) -> list[str]:
    resolved: set[str] = set()
    for identifier in identifiers:
        clean = str(identifier)
        if clean in local_symbol_names:
            resolved.add(clean)
        for prior in assignment_sources.get(clean, []):
            if int(prior.get("line") or 0) < line_no:
                resolved.update(str(sym) for sym in (prior.get("symbols") or []) if sym)
    return sorted(resolved)


def _text_comparisons_for_function(
    file_rel: str,
    fn_info: dict[str, Any],
    repo_dir: Path,
    file_content_cache: dict[str, list[str]],
    local_symbol_names: set[str],
    assignment_sources: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    abs_path = repo_dir / file_rel
    lines = _load_file_lines(abs_path, file_content_cache)
    if not lines:
        return []
    start_line = int(fn_info.get("line") or 0)
    end_line = int(fn_info.get("end_line") or start_line)
    rows: list[dict[str, Any]] = []
    for line_no in range(start_line, min(end_line, len(lines)) + 1):
        text = lines[line_no - 1]
        match = _COMPARE_RE.search(text)
        if not match:
            continue
        operator = match.group(1)
        lhs_text = text[:match.start()]
        rhs_text = text[match.end():]
        lhs_identifiers = _IDENT_RE.findall(lhs_text)
        rhs_identifiers = _IDENT_RE.findall(rhs_text)
        lhs_sources = _resolve_identifier_sources(lhs_identifiers, line_no, assignment_sources, local_symbol_names)
        rhs_sources = _resolve_identifier_sources(rhs_identifiers, line_no, assignment_sources, local_symbol_names)
        if not lhs_sources or not rhs_sources:
            continue
        rows.append({
            "line": line_no,
            "lhs_symbols": lhs_sources,
            "rhs_symbols": rhs_sources,
            "operator": operator,
        })
    return rows


def _structural_edges_for_file(
    file_rel: str,
    file_graph: dict[str, Any],
    repo_dir: Path,
    local_symbol_names: set[str],
    file_content_cache: dict[str, list[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    counter = itertools.count(1)
    for function_name, fn_info in file_graph.get("functions", {}).items():
        assignment_sources = _build_assignment_sources(fn_info, local_symbol_names)
        seen_comp_keys: set[tuple[int, str, str, str]] = set()
        for comp in fn_info.get("comparisons", []):
            line_no = int(comp.get("line") or fn_info.get("line") or 0)
            lhs_symbols = _resolve_identifier_sources(list(comp.get("lhs", [])), line_no, assignment_sources, local_symbol_names)
            rhs_symbols = _resolve_identifier_sources(list(comp.get("rhs", [])), line_no, assignment_sources, local_symbol_names)
            for src_name in lhs_symbols:
                for dst_name in rhs_symbols:
                    if src_name == dst_name:
                        continue
                    key = (line_no, src_name, dst_name, str(comp.get("operator") or ""))
                    if key in seen_comp_keys:
                        continue
                    seen_comp_keys.add(key)
                    rows.append({
                        "structural_edge_id": f"sedge_{next(counter):06d}",
                        "file": file_rel,
                        "function": function_name,
                        "line": line_no,
                        "edge_type": "compared_with",
                        "operator": comp.get("operator"),
                        "source_symbol": src_name,
                        "target_symbol": dst_name,
                        "snippet": _snippet(file_rel, line_no, repo_dir, file_content_cache),
                    })
        for comp in _text_comparisons_for_function(
            file_rel=file_rel,
            fn_info=fn_info,
            repo_dir=repo_dir,
            file_content_cache=file_content_cache,
            local_symbol_names=local_symbol_names,
            assignment_sources=assignment_sources,
        ):
            for src_name in comp.get("lhs_symbols", []):
                for dst_name in comp.get("rhs_symbols", []):
                    if src_name == dst_name:
                        continue
                    key = (int(comp.get("line") or 0), src_name, dst_name, str(comp.get("operator") or ""))
                    if key in seen_comp_keys:
                        continue
                    seen_comp_keys.add(key)
                    rows.append({
                        "structural_edge_id": f"sedge_{next(counter):06d}",
                        "file": file_rel,
                        "function": function_name,
                        "line": int(comp.get("line") or fn_info.get("line") or 0),
                        "edge_type": "compared_with",
                        "operator": comp.get("operator"),
                        "source_symbol": src_name,
                        "target_symbol": dst_name,
                        "snippet": _snippet(file_rel, int(comp.get("line") or fn_info.get("line") or 0), repo_dir, file_content_cache),
                    })
        for assignment in fn_info.get("assignments", []):
            lhs = _matched_names(list(assignment.get("lhs", [])), local_symbol_names)
            rhs = _resolve_identifier_sources(
                list(assignment.get("rhs", [])),
                int(assignment.get("line") or fn_info.get("line") or 0),
                assignment_sources,
                local_symbol_names,
            )
            for src_name in rhs:
                for dst_name in lhs:
                    if src_name == dst_name:
                        continue
                    rows.append({
                        "structural_edge_id": f"sedge_{next(counter):06d}",
                        "file": file_rel,
                        "function": function_name,
                        "line": int(assignment.get("line") or fn_info.get("line") or 0),
                        "edge_type": "assigned_to",
                        "operator": assignment.get("operator"),
                        "source_symbol": src_name,
                        "target_symbol": dst_name,
                        "snippet": _snippet(file_rel, int(assignment.get("line") or fn_info.get("line") or 0), repo_dir, file_content_cache),
                    })
        for call in fn_info.get("call_arguments", []):
            matched = _matched_names(list(call.get("identifiers", [])), local_symbol_names)
            target_symbol, target_kind = _resolve_local_target(
                call.get("callee_owner"),
                call.get("callee"),
                local_symbol_names,
            )
            for src_name in matched:
                rows.append({
                    "structural_edge_id": f"sedge_{next(counter):06d}",
                    "file": file_rel,
                    "function": function_name,
                    "line": int(call.get("line") or fn_info.get("line") or 0),
                    "edge_type": "passed_to",
                    "operator": None,
                    "source_symbol": src_name,
                    "target_symbol": target_symbol,
                    "target_kind": target_kind,
                    "snippet": _snippet(file_rel, int(call.get("line") or fn_info.get("line") or 0), repo_dir, file_content_cache),
                })
        for ret in fn_info.get("returns", []):
            matched = _matched_names(list(ret.get("identifiers", [])), local_symbol_names)
            for src_name in matched:
                rows.append({
                    "structural_edge_id": f"sedge_{next(counter):06d}",
                    "file": file_rel,
                    "function": function_name,
                    "line": int(ret.get("line") or fn_info.get("line") or 0),
                    "edge_type": "returned_from",
                    "operator": None,
                    "source_symbol": src_name,
                    "target_symbol": function_name,
                    "target_kind": "function",
                    "snippet": _snippet(file_rel, int(ret.get("line") or fn_info.get("line") or 0), repo_dir, file_content_cache),
                })
        fn_state_ops = fn_info.get("state_ops", [])
        for state_op in fn_state_ops:
            matched = _matched_names(list(state_op.get("identifiers", [])), local_symbol_names)
            target_symbol, target_kind = _resolve_local_target(
                state_op.get("callee_owner"),
                state_op.get("callee"),
                local_symbol_names,
            )
            for src_name in matched:
                rows.append({
                    "structural_edge_id": f"sedge_{next(counter):06d}",
                    "file": file_rel,
                    "function": function_name,
                    "line": int(state_op.get("line") or fn_info.get("line") or 0),
                    "edge_type": "state_write" if state_op.get("kind") == "write" else "state_read",
                    "operator": None,
                    "source_symbol": src_name,
                    "target_symbol": target_symbol,
                    "target_kind": "symbol" if target_kind == "symbol" else "accessor",
                    "snippet": _snippet(file_rel, int(state_op.get("line") or fn_info.get("line") or 0), repo_dir, file_content_cache),
                })
        # Co-function state flow: when a known storage item is read and another is written
        # in the same function, pair them as state_read edges (data-flow from read to write).
        # This captures patterns like EpochConfig::get() → NextEpochConfig::set(...)
        # where no argument carries the symbol name between the two calls.
        fn_reads = [
            op for op in fn_state_ops
            if op.get("kind") == "read" and str(op.get("callee_owner") or "") in local_symbol_names
        ]
        fn_writes = [
            op for op in fn_state_ops
            if op.get("kind") == "write" and str(op.get("callee_owner") or "") in local_symbol_names
        ]
        seen_state_flow: set[tuple[str, str]] = set()
        for read_op in fn_reads:
            for write_op in fn_writes:
                src_name = str(read_op.get("callee_owner") or "")
                dst_name = str(write_op.get("callee_owner") or "")
                if src_name == dst_name:
                    continue
                flow_key = (src_name, dst_name)
                if flow_key in seen_state_flow:
                    continue
                seen_state_flow.add(flow_key)
                line_no = int(read_op.get("line") or fn_info.get("line") or 0)
                rows.append({
                    "structural_edge_id": f"sedge_{next(counter):06d}",
                    "file": file_rel,
                    "function": function_name,
                    "line": line_no,
                    "edge_type": "state_read",
                    "operator": None,
                    "source_symbol": src_name,
                    "target_symbol": dst_name,
                    "target_kind": "symbol",
                    "snippet": _snippet(file_rel, line_no, repo_dir, file_content_cache),
                })
    return rows


def build_structural_artifacts(
    symbols: list[dict[str, Any]],
    repo_dir: Path,
    framework: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    file_graph_cache: dict[str, dict[str, Any]] = {}
    file_content_cache: dict[str, list[str]] = {}
    file_symbol_names = _file_symbol_names(symbols)
    symbol_by_file_and_name = _symbol_index(symbols)

    # Build all file graphs first and pre-populate file_graph_cache so that
    # _enrich_symbol_usage() (called below) always finds graphs cached. Without
    # this, _enrich_symbol_usage() attempts a module-relative import of
    # build_file_graph that fails from the module3 calling context, silently
    # producing empty graphs and making used_in_functions=[] for every symbol.
    file_graph_rows: list[dict[str, Any]] = []
    structural_edges: list[dict[str, Any]] = []
    for file_rel, names in sorted(file_symbol_names.items()):
        abs_path = repo_dir / file_rel
        if not abs_path.exists():
            continue
        graph = build_file_graph(abs_path, framework)
        file_graph_cache[str(abs_path)] = graph
        file_graph_rows.append({
            "file": file_rel,
            "framework": framework,
            "graph": graph,
        })
        structural_edges.extend(
            _structural_edges_for_file(
                file_rel=file_rel,
                file_graph=graph,
                repo_dir=repo_dir,
                local_symbol_names=names,
                file_content_cache=file_content_cache,
            )
        )

    symbol_contexts: list[dict[str, Any]] = []
    for symbol in symbols:
        symbol_name = str(symbol.get("symbol") or "")
        file_rel = str(symbol.get("file") or "")
        if not file_rel or not symbol_name or symbol_name == "NOT_FOUND":
            continue
        usage_facts, call_edges, used_in_functions = _enrich_symbol_usage(
            symbol_name=symbol_name,
            def_line=int(symbol.get("line") or 0),
            file_rel=file_rel,
            repo_dir=repo_dir,
            framework=framework,
            file_content_cache=file_content_cache,
            file_graph_cache=file_graph_cache,
        )
        symbol_contexts.append({
            "symbol_id": symbol.get("symbol_id"),
            "symbol": symbol_name,
            "file": file_rel,
            "line": symbol.get("line"),
            "usage_facts": usage_facts,
            "call_edges": call_edges,
            "used_in_functions": used_in_functions,
        })

    # Attach symbol ids when the source/target symbols are known in-file.
    for edge in structural_edges:
        source_symbol = edge.get("source_symbol")
        target_symbol = edge.get("target_symbol")
        edge["source_symbol_id"] = symbol_by_file_and_name.get((edge["file"], source_symbol), {}).get("symbol_id")
        edge["target_symbol_id"] = symbol_by_file_and_name.get((edge["file"], target_symbol), {}).get("symbol_id")

    return file_graph_rows, symbol_contexts, structural_edges


def save_structural_artifacts(chain_dir: Path, chain: str, file_graphs: list[dict[str, Any]], symbol_contexts: list[dict[str, Any]], structural_edges: list[dict[str, Any]]) -> None:
    cache_dir = chain_dir / "cache"
    _jsonl_write(cache_dir / f"{chain}_file_graphs.jsonl", file_graphs)
    _jsonl_write(cache_dir / f"{chain}_symbol_contexts.jsonl", symbol_contexts)
    _jsonl_write(cache_dir / f"{chain}_structural_edges.jsonl", structural_edges)
