"""
module3/const_chain_tracer.py — Trace fqname const dependency chains.

M3 decides which fqname to use; M4 only consumes the result.
Max depth: 4.  Cycle guard via visited set.
Does NOT resolve numeric values — that is M4's job.
"""

from __future__ import annotations

import re


_MAX_DEPTH = 4


def _resolve_fqname(symbol: str, current_file: str, const_index: dict) -> str | None:
    """
    Pick the canonical fqname for a symbol.
    Priority:
      1. current_file::symbol (same-file definition first)
      2. const_index.by_symbol[symbol][0] (highest-confidence candidate)
    """
    fqname_candidate = f"{current_file}::{symbol}"
    if fqname_candidate in const_index.get("by_fqname", {}):
        return fqname_candidate

    candidates = const_index.get("by_symbol", {}).get(symbol)
    if candidates:
        return candidates[0]["fqname"]
    return None


def _extract_symbol_refs(value_expr: str) -> list[str]:
    """
    Find identifiers referenced in a value expression that might be
    const dependencies (PascalCase, SCREAMING_SNAKE, or camelCase).
    Excludes pure numeric literals and type paths like Perbill::from_percent.
    """
    if not value_expr:
        return []
    # Skip plain numeric literals
    if re.fullmatch(r"[0-9][0-9_]*(?:\.[0-9]+)?", value_expr.strip()):
        return []
    # Extract potential symbol names (not keywords / numeric)
    refs = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", value_expr)
    # Filter out type/function names that are part of SDK constructors
    skip = frozenset([
        "Perbill", "Permill", "Percent", "ConstU8", "ConstU16", "ConstU32",
        "ConstU64", "ConstU128", "from_percent", "from_parts", "from_rational",
        "sdk", "math", "time", "true", "false", "None", "Some",
    ])
    return [r for r in refs if r not in skip and not r[0].islower()]


def _trace_single(
    symbol: str,
    current_file: str,
    const_index: dict,
    visited: frozenset,
    depth: int,
) -> list[dict]:
    """Recursively trace a symbol's const chain (fqname-based)."""
    if depth > _MAX_DEPTH:
        return []

    fqname = _resolve_fqname(symbol, current_file, const_index)
    if fqname is None:
        return []
    if fqname in visited:
        return []  # cycle guard

    by_fqname = const_index.get("by_fqname", {})
    entry = by_fqname.get(fqname, {})
    value_expr = entry.get("value_expr")
    node = {
        "symbol": symbol,
        "fqname": fqname,
        "value_expr": value_expr,
    }

    chain = [node]
    if value_expr:
        dep_symbols = _extract_symbol_refs(value_expr)
        dep_file = entry.get("file", current_file)
        new_visited = visited | {fqname}
        for dep in dep_symbols:
            sub = _trace_single(dep, dep_file, const_index, new_visited, depth + 1)
            chain.extend(sub)

    return chain


def trace_const_chains(groups: list[dict], const_index: dict) -> None:
    """
    Populate 'const_chain' on each group in-place.

    const_chain: {
      symbol_name: [
        {"symbol": str, "fqname": str, "value_expr": str | None},
        ...
      ]
    }
    """
    for group in groups:
        const_chain: dict[str, list[dict]] = {}
        for sym in group.get("symbols", []):
            sym_name = sym.get("symbol") or ""
            sym_file = sym.get("file") or ""
            if not sym_name or sym_name == "NOT_FOUND":
                continue
            chain = _trace_single(
                symbol=sym_name,
                current_file=sym_file,
                const_index=const_index,
                visited=frozenset(),
                depth=0,
            )
            if chain:
                const_chain[sym_name] = chain
        group["const_chain"] = const_chain
