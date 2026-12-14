from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

try:
    from io_utils import read_jsonl
except ModuleNotFoundError:
    from module3.io_utils import read_jsonl


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _cache_paths(chain_dir: Path, chain: str) -> tuple[Path, Path, Path]:
    cache_dir = chain_dir / "cache"
    return (
        cache_dir / f"{chain}_file_graphs.jsonl",
        cache_dir / f"{chain}_symbol_contexts.jsonl",
        cache_dir / f"{chain}_structural_edges.jsonl",
    )


def ensure_structural_artifacts(
    chain: str,
    chain_dir: Path,
    repo_dir: Path | None,
    framework: str,
    symbols: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    file_graphs_path, symbol_contexts_path, structural_edges_path = _cache_paths(chain_dir, chain)
    if file_graphs_path.exists() and symbol_contexts_path.exists() and structural_edges_path.exists():
        return (
            read_jsonl(file_graphs_path),
            read_jsonl(symbol_contexts_path),
            read_jsonl(structural_edges_path),
        )

    if repo_dir is None or framework not in {"substrate", "cosmos_sdk"}:
        return [], [], []

    from module2.structural_cache import build_structural_artifacts, save_structural_artifacts

    file_graphs, symbol_contexts, structural_edges = build_structural_artifacts(
        symbols=symbols,
        repo_dir=repo_dir,
        framework=framework,
    )
    save_structural_artifacts(chain_dir, chain, file_graphs, symbol_contexts, structural_edges)
    return file_graphs, symbol_contexts, structural_edges


def merge_symbol_contexts(
    symbols: list[dict[str, Any]],
    symbol_contexts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_exact: dict[tuple[str, str], dict[str, Any]] = {}
    by_id: dict[str, dict[str, Any]] = {}
    for item in symbol_contexts:
        file_rel = str(item.get("file") or "")
        symbol = str(item.get("symbol") or "")
        if file_rel and symbol:
            by_exact[(file_rel, symbol)] = item
        if item.get("symbol_id"):
            by_id[str(item["symbol_id"])] = item

    merged: list[dict[str, Any]] = []
    for symbol in symbols:
        context = None
        symbol_id = symbol.get("symbol_id")
        if symbol_id and str(symbol_id) in by_id:
            context = by_id[str(symbol_id)]
        else:
            context = by_exact.get((str(symbol.get("file") or ""), str(symbol.get("symbol") or "")))
        if context:
            merged.append({
                **symbol,
                "used_in_functions": context.get("used_in_functions", symbol.get("used_in_functions", [])),
                "usage_facts": context.get("usage_facts", symbol.get("usage_facts", [])),
                "call_edges": context.get("call_edges", symbol.get("call_edges", [])),
            })
        else:
            merged.append(symbol)
    return merged


def attach_file_graphs_to_groups(groups: list[dict[str, Any]], file_graph_rows: list[dict[str, Any]]) -> None:
    graphs_by_file: dict[str, dict[str, Any]] = {
        str(row.get("file") or ""): row
        for row in file_graph_rows
        if row.get("file")
    }
    for group in groups:
        file_names = sorted({
            str(sym.get("file") or "")
            for sym in group.get("symbols", [])
            if sym.get("file")
        })
        group["file_graphs"] = [
            graphs_by_file[file_rel]
            for file_rel in file_names
            if file_rel in graphs_by_file
        ]


def attach_structural_edges_to_groups(groups: list[dict[str, Any]], structural_edges: list[dict[str, Any]]) -> None:
    edges_by_file: dict[str, list[dict[str, Any]]] = {}
    for edge in structural_edges:
        edges_by_file.setdefault(str(edge.get("file") or ""), []).append(edge)

    for group in groups:
        symbol_names = {str(sym.get("symbol") or "") for sym in group.get("symbols", []) if sym.get("symbol")}
        file_names = {str(sym.get("file") or "") for sym in group.get("symbols", []) if sym.get("file")}
        attached: list[dict[str, Any]] = []
        seen: set[str] = set()
        for file_rel in file_names:
            for edge in edges_by_file.get(file_rel, []):
                src = str(edge.get("source_symbol") or "")
                dst = str(edge.get("target_symbol") or "")
                if src in symbol_names or dst in symbol_names:
                    edge_id = str(edge.get("structural_edge_id") or "")
                    if edge_id not in seen:
                        seen.add(edge_id)
                        attached.append(edge)
        group["structural_edges"] = attached
