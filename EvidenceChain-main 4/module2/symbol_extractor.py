"""
DQ-59 — M2-OBJ3: Tree-sitter Symbol Extraction

Reads index.jsonl (produced by M2-OBJ1 github_extraction.py) and
pattern_registry.json (produced by M2-OBJ2), parses each indexed file
using Tree-sitter grammars for Go and Rust, applies pattern registry
queries, and writes symbols.jsonl.

symbols.jsonl schema
--------------------
{
  "symbol_id":   str,    SHA-256 of (file + name + line)
  "name":        str,    identifier name
  "file":        str,    repo-relative file path
  "line":        int,    1-based line number
  "raw_value":   str,    raw string value as it appears in source
  "lineage":     str,    hardcoded | genesis | governance | unknown
  "language":    str,    go | rust
  "chain":       str,    chain key from pattern registry
  "context":     str,    up to 3 surrounding source lines
}
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Optional

# DQ-81 — install and configure Tree-sitter Go and Rust grammars
try:
    from tree_sitter import Language, Parser
    import tree_sitter_go as tsg
    import tree_sitter_rust as tsr

    _GO_LANG = Language(tsg.language())
    _RUST_LANG = Language(tsr.language())
    _TREE_SITTER_AVAILABLE = True
except Exception as _ts_err:
    _TREE_SITTER_AVAILABLE = False
    _ts_err_msg = str(_ts_err)


def _get_parser(language: str) -> Optional["Parser"]:
    if not _TREE_SITTER_AVAILABLE:
        return None
    lang = {"go": _GO_LANG, "rust": _RUST_LANG}.get(language)
    if lang is None:
        return None
    return Parser(lang)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _symbol_id(file: str, name: str, line: int) -> str:
    key = f"{file}:{name}:{line}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _context_lines(source_lines: list[str], line_idx: int, radius: int = 1) -> str:
    start = max(0, line_idx - radius)
    end = min(len(source_lines), line_idx + radius + 1)
    return "\n".join(source_lines[start:end]).strip()


# ---------------------------------------------------------------------------
# DQ-82 — AST walker: Go
# ---------------------------------------------------------------------------

def _extract_go_symbols(
    source: str,
    file: str,
    chain: str,
    patterns: list[dict],
) -> list[dict]:
    """Walk a Go source file AST and extract matching symbols."""
    parser = _get_parser("go")
    if parser is None:
        return _extract_regex_fallback(source, file, chain, patterns, "go")

    tree = parser.parse(source.encode())
    source_lines = source.splitlines()
    results = []

    def _walk(node):
        for child in node.children:
            _walk(child)

        # const_declaration or var_declaration blocks
        if node.type in ("const_declaration", "var_declaration"):
            for pattern in patterns:
                if pattern["node_type"] not in (node.type, "*"):
                    continue
                name_re = re.compile(pattern["name_regex"])
                # Collect specs — may be direct children or inside a spec_list
                all_children = list(node.children)
                for child in list(node.children):
                    if child.type in ("const_spec_list", "var_spec_list"):
                        all_children.extend(child.children)
                for spec in all_children:
                    if spec.type not in ("const_spec", "var_spec"):
                        continue
                    # First named child is the identifier
                    ident = next(
                        (c for c in spec.children if c.type == "identifier"), None
                    )
                    if ident is None:
                        continue
                    name = source[ident.start_byte:ident.end_byte]
                    if not name_re.match(name):
                        continue
                    # Value is the last expression child
                    value_node = next(
                        (c for c in reversed(spec.children)
                         if c.type not in ("identifier", "=", ",", "type_identifier",
                                           "\n", "comment")),
                        None,
                    )
                    raw_value = (
                        source[value_node.start_byte:value_node.end_byte].strip()
                        if value_node else ""
                    )
                    line = ident.start_point[0]  # 0-based
                    results.append({
                        "symbol_id": _symbol_id(file, name, line + 1),
                        "name": name,
                        "file": file,
                        "line": line + 1,
                        "raw_value": raw_value,
                        "lineage": pattern["lineage"],
                        "language": "go",
                        "chain": chain,
                        "context": _context_lines(source_lines, line),
                    })

    _walk(tree.root_node)
    return results


# ---------------------------------------------------------------------------
# DQ-82 — AST walker: Rust
# ---------------------------------------------------------------------------

def _extract_rust_symbols(
    source: str,
    file: str,
    chain: str,
    patterns: list[dict],
) -> list[dict]:
    """Walk a Rust source file AST and extract matching symbols."""
    parser = _get_parser("rust")
    if parser is None:
        return _extract_regex_fallback(source, file, chain, patterns, "rust")

    tree = parser.parse(source.encode())
    source_lines = source.splitlines()
    results = []

    def _walk(node):
        for child in node.children:
            _walk(child)

        for pattern in patterns:
            # const_item — SCREAMING_SNAKE or type-annotated constant
            if pattern["node_type"] == "const_item" and node.type == "const_item":
                name_node = next(
                    (c for c in node.children if c.type == "identifier"), None
                )
                if name_node is None:
                    continue
                name = source[name_node.start_byte:name_node.end_byte]
                if not re.match(pattern["name_regex"], name):
                    continue
                # value is after '='
                value_node = next(
                    (c for c in reversed(node.children)
                     if c.type not in ("const", "identifier", ":", "=", ";",
                                       "type_identifier", "primitive_type",
                                       "scoped_type_identifier")),
                    None,
                )
                raw_value = (
                    source[value_node.start_byte:value_node.end_byte].strip()
                    if value_node else ""
                )
                line = name_node.start_point[0]
                results.append({
                    "symbol_id": _symbol_id(file, name, line + 1),
                    "name": name,
                    "file": file,
                    "line": line + 1,
                    "raw_value": raw_value,
                    "lineage": pattern["lineage"],
                    "language": "rust",
                    "chain": chain,
                    "context": _context_lines(source_lines, line),
                })

            # macro_invocation — parameter_types!
            elif (pattern["node_type"] == "macro_invocation"
                  and node.type == "macro_invocation"):
                macro_name_node = next(
                    (c for c in node.children if c.type == "identifier"), None
                )
                if macro_name_node is None:
                    continue
                macro_name = source[macro_name_node.start_byte:macro_name_node.end_byte]
                if not re.match(pattern["name_regex"], macro_name):
                    continue
                # Extract all const-like definitions inside the macro body
                body_node = next(
                    (c for c in node.children if c.type == "token_tree"), None
                )
                if body_node is None:
                    continue
                body_text = source[body_node.start_byte:body_node.end_byte]
                # Simple regex over the body text to find Name: Type = value;
                for m in re.finditer(
                    r'\b([A-Z][A-Za-z0-9_]*)\s*:\s*[A-Za-z][A-Za-z0-9:<>,\s_]*\s*=\s*([^;]+);',
                    body_text,
                ):
                    name = m.group(1)
                    raw_value = m.group(2).strip()
                    abs_offset = body_node.start_byte + m.start()
                    line = source[:abs_offset].count("\n")
                    results.append({
                        "symbol_id": _symbol_id(file, name, line + 1),
                        "name": name,
                        "file": file,
                        "line": line + 1,
                        "raw_value": raw_value,
                        "lineage": pattern["lineage"],
                        "language": "rust",
                        "chain": chain,
                        "context": _context_lines(source_lines, line),
                    })

    _walk(tree.root_node)
    return results


# ---------------------------------------------------------------------------
# Regex fallback (when tree-sitter is unavailable)
# ---------------------------------------------------------------------------

_GO_CONST_RE = re.compile(
    r'(?:const|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s+[A-Za-z0-9_.]*\s*=\s*([^\n]+)'
)
_RUST_CONST_RE = re.compile(
    r'const\s+([A-Z][A-Z0-9_]+)\s*:\s*[A-Za-z][A-Za-z0-9:<>,\s_]*\s*=\s*([^;]+);'
)


def _extract_regex_fallback(
    source: str, file: str, chain: str, patterns: list[dict], language: str
) -> list[dict]:
    results = []
    source_lines = source.splitlines()
    pattern_re = _GO_CONST_RE if language == "go" else _RUST_CONST_RE

    for pat in patterns:
        name_re = re.compile(pat["name_regex"])
        for lineno, line_text in enumerate(source_lines, start=1):
            for m in pattern_re.finditer(line_text):
                name = m.group(1)
                if not name_re.match(name):
                    continue
                raw_value = m.group(2).strip()
                results.append({
                    "symbol_id": _symbol_id(file, name, lineno),
                    "name": name,
                    "file": file,
                    "line": lineno,
                    "raw_value": raw_value,
                    "lineage": pat["lineage"],
                    "language": language,
                    "chain": chain,
                    "context": _context_lines(source_lines, lineno - 1),
                })
    return results


# ---------------------------------------------------------------------------
# DQ-83 — Main extraction entry point
# ---------------------------------------------------------------------------

def extract_file(
    source: str,
    file: str,
    language: str,
    chain: str,
    patterns: list[dict],
) -> list[dict]:
    """Extract symbols from a single source file."""
    if language == "go":
        return _extract_go_symbols(source, file, chain, patterns)
    elif language == "rust":
        return _extract_rust_symbols(source, file, chain, patterns)
    return []


def run(
    index_path: Path,
    registry_path: Path,
    repo_root: Path,
    output_path: Path,
    chain: str,
) -> dict:
    """
    Process all files in index.jsonl and write symbols.jsonl.

    Parameters
    ----------
    index_path   : Path to index.jsonl from M2-OBJ1
    registry_path: Path to pattern_registry.json from M2-OBJ2
    repo_root    : Root directory of the cloned repo
    output_path  : Output path for symbols.jsonl
    chain        : Chain key in pattern_registry (cosmos | polkadot | avalanche)

    Returns summary dict.
    """
    registry = json.loads(registry_path.read_text())
    chain_config = registry.get(chain)
    if chain_config is None:
        raise ValueError(f"Chain '{chain}' not found in pattern registry. "
                         f"Available: {list(registry.keys())}")

    language = chain_config["language"]
    patterns = chain_config["patterns"]

    counts = {"files_processed": 0, "symbols_found": 0, "errors": 0}
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with index_path.open(encoding="utf-8") as fin, \
         output_path.open("w", encoding="utf-8") as fout:

        for lineno, raw in enumerate(fin, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError as exc:
                print(f"[WARN] index line {lineno}: {exc}", file=sys.stderr)
                counts["errors"] += 1
                continue

            relpath = entry.get("relpath", "")
            ext = entry.get("ext", "")

            # Filter to relevant language extension
            if language == "go" and ext != ".go":
                continue
            if language == "rust" and ext != ".rs":
                continue

            file_path = repo_root / relpath
            try:
                source = file_path.read_text(encoding="utf-8", errors="ignore")
            except Exception as exc:
                print(f"[WARN] {relpath}: {exc}", file=sys.stderr)
                counts["errors"] += 1
                continue

            symbols = extract_file(source, relpath, language, chain, patterns)
            for sym in symbols:
                fout.write(json.dumps(sym, ensure_ascii=False) + "\n")

            counts["files_processed"] += 1
            counts["symbols_found"] += len(symbols)

    total = counts["symbols_found"]
    print(f"[OK] processed {counts['files_processed']} files → {total} symbols → {output_path}")
    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M2-OBJ3: Tree-sitter symbol extraction")
    parser.add_argument("--index",    default="workspace/indices/index.jsonl")
    parser.add_argument("--registry", default="module2/pattern_registry.json")
    parser.add_argument("--repo",     required=True, help="Path to cloned repo root")
    parser.add_argument("--output",   default="workspace/symbols.jsonl")
    parser.add_argument("--chain",    default="cosmos",
                        choices=["cosmos", "polkadot", "avalanche"])
    args = parser.parse_args()

    run(
        index_path=Path(args.index),
        registry_path=Path(args.registry),
        repo_root=Path(args.repo),
        output_path=Path(args.output),
        chain=args.chain,
    )
