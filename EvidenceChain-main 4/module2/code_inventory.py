from __future__ import annotations

import json
from pathlib import Path

from code_first_extractor import extract_code_first
from path_a_extractor import (
    TREE_SITTER_OK,
    _enrich_symbol_usage,
    _is_test_file,
    _regex_extract_go,
    _regex_extract_rust,
    _ts_extract_go,
    _ts_extract_rust,
)


def _collect_all_hits(repo_dir: Path, framework: str, module2_dir: Path) -> list[dict]:
    registry_path = module2_dir / "pattern_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    fw_config = registry[framework]
    patterns = fw_config["patterns"]
    extensions = fw_config["source_extensions"]

    source_files = [
        f for ext in extensions for f in repo_dir.rglob(f"*{ext}")
        if ".git" not in f.parts and not _is_test_file(f)
    ]
    print(f"[code_inventory] Scanning {len(source_files)} {framework} source files")

    all_hits: list[dict] = []
    for src_file in source_files:
        try:
            src = src_file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        if framework == "cosmos_sdk":
            hits = _ts_extract_go(src, src_file, patterns) if TREE_SITTER_OK else _regex_extract_go(src, src_file, patterns)
        else:
            hits = _ts_extract_rust(src, src_file, patterns) if TREE_SITTER_OK else _regex_extract_rust(src, src_file, patterns)
        all_hits.extend(hits)

    print(f"[code_inventory] Total AST hits: {len(all_hits)}")
    return all_hits


def _enrich_inventory(symbols: list[dict], repo_dir: Path, framework: str) -> list[dict]:
    file_content_cache: dict[str, list[str]] = {}
    file_graph_cache: dict[str, dict] = {}

    enriched: list[dict] = []
    for symbol in symbols:
        if symbol.get("symbol") in (None, "", "NOT_FOUND"):
            enriched.append(symbol)
            continue

        file_rel = symbol.get("file") or ""
        usage_facts, call_edges, used_in_functions = _enrich_symbol_usage(
            symbol_name=symbol.get("symbol", ""),
            def_line=symbol.get("line", 0),
            file_rel=file_rel,
            repo_dir=repo_dir,
            framework=framework,
            file_content_cache=file_content_cache,
            file_graph_cache=file_graph_cache,
        )
        enriched.append({
            **symbol,
            "used_in_functions": used_in_functions,
            "usage_facts": usage_facts,
            "call_edges": call_edges,
        })
    return enriched


def extract_code_inventory(repo_dir: Path, framework: str, module2_dir: Path) -> tuple[list[dict], list[dict]]:
    """
    Build a code-first inventory from deterministic AST hits.

    Returns
    -------
    (inventory_symbols, all_hits)
    """
    if framework not in {"cosmos_sdk", "substrate"}:
        raise ValueError(f"Code-first inventory currently supports known frameworks only, got '{framework}'")

    all_hits = _collect_all_hits(repo_dir=repo_dir, framework=framework, module2_dir=module2_dir)
    inventory = extract_code_first(
        all_hits=all_hits,
        matched_symbols=[],
        repo_dir=repo_dir,
        framework=framework,
    )
    inventory = _enrich_inventory(inventory, repo_dir=repo_dir, framework=framework)
    print(f"[code_inventory] Final code-first inventory: {len(inventory)} symbols")
    return inventory, all_hits


def save_code_inventory(path: Path, symbols: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for symbol in symbols:
            handle.write(json.dumps(symbol, ensure_ascii=False) + "\n")
