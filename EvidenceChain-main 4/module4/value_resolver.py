"""
module4/value_resolver.py — Resolve Substrate/Cosmos SDK value expressions to floats.

Consumes fqname const chains built by M3 (const_chain_tracer.py).
Does NOT re-decide which fqname to use — M3 already decided that.
"""

from __future__ import annotations

import re


# ---------------------------------------------------------------------------
# Substrate resolver table (ordered — first match wins)
# ---------------------------------------------------------------------------

_SUBSTRATE_RESOLVERS: list[tuple[re.Pattern, object]] = [
    (re.compile(r"^(\d+(?:\.\d+)?)$"),
     lambda m: float(m.group(1))),

    (re.compile(r"Perbill::from_percent\((\d[\d_]*(?:\.\d+)?)\)"),
     lambda m: float(m.group(1).replace("_", "")) / 100.0),

    (re.compile(r"Perbill::from_parts\((\d[\d_]*)\)"),
     lambda m: float(m.group(1).replace("_", "")) / 1_000_000_000.0),

    (re.compile(r"Permill::from_parts\((\d[\d_]*)\)"),
     lambda m: float(m.group(1).replace("_", "")) / 1_000_000.0),

    (re.compile(r"Permill::from_perthousand\((\d[\d_]*)\)"),
     lambda m: float(m.group(1).replace("_", "")) / 1_000.0),

    (re.compile(r"Permill::from_percent\((\d[\d_]*(?:\.\d+)?)\)"),
     lambda m: float(m.group(1).replace("_", "")) / 100.0),

    (re.compile(r"Percent::from_percent\((\d[\d_]*(?:\.\d+)?)\)"),
     lambda m: float(m.group(1).replace("_", "")) / 100.0),

    # ConstU8/16/32/64/128<N> with optional braces and path prefix
    (re.compile(r"Const(?:U8|U16|U32|U64|U128)<\{?(\d[\d_]*)\}?>"),
     lambda m: float(m.group(1).replace("_", ""))),

    # prod_or_fast!(production_val, fast_val) → production value
    (re.compile(r"prod_or_fast!\s*\(\s*(\d[\d_]*)"),
     lambda m: float(m.group(1).replace("_", ""))),

    # Bare integer (possibly with underscores)
    (re.compile(r"^(\d[\d_]*)$"),
     lambda m: float(m.group(1).replace("_", ""))),

    # factor * DEP  — handled specially below
    (re.compile(r"^(\d+(?:\.\d+)?)\s*[*]\s*(.+)$"), None),
]


def resolve_to_float(
    expr: str,
    const_index: dict,
    visited: frozenset = frozenset(),
    depth: int = 0,
) -> tuple[float | None, int]:
    """
    Recursively resolve a value expression to a float.

    Returns (value, resolution_depth).
    value is None if the expression cannot be resolved.
    resolution_depth counts recursive steps (0 = direct literal).
    """
    if depth > 4:
        return None, depth
    if not expr:
        return None, depth

    expr = expr.strip()

    for pattern, handler in _SUBSTRATE_RESOLVERS:
        m = pattern.match(expr)
        if not m:
            continue

        if handler is not None:
            try:
                return handler(m), depth
            except (ValueError, ZeroDivisionError):
                return None, depth

        # factor * DEP recursive case
        try:
            factor = float(m.group(1))
        except ValueError:
            return None, depth
        dep_name = m.group(2).strip()

        if dep_name in visited:
            return None, depth  # cycle

        dep_entries = const_index.get("by_symbol", {}).get(dep_name, [])
        if not dep_entries:
            return None, depth

        dep_expr = const_index.get("by_fqname", {}).get(
            dep_entries[0]["fqname"], {}
        ).get("value_expr")
        if dep_expr is None:
            return None, depth

        dep_val, dep_depth = resolve_to_float(
            dep_expr, const_index, visited | {dep_name}, depth + 1
        )
        if dep_val is None:
            return None, dep_depth
        return factor * dep_val, dep_depth

    return None, depth


# ---------------------------------------------------------------------------
# Cosmos SDK (Go) resolver
# ---------------------------------------------------------------------------

_COSMOS_RESOLVERS: list[tuple[re.Pattern, object]] = [
    # sdk.NewDecWithPrec(5, 2)  → 5/100 = 0.05
    (re.compile(r"sdk\.NewDecWithPrec\((\d+),\s*(\d+)\)"),
     lambda m: float(m.group(1)) / (10 ** int(m.group(2)))),

    # sdk.NewInt(N)
    (re.compile(r"sdk\.NewInt\((\d[\d_]*)\)"),
     lambda m: float(m.group(1).replace("_", ""))),

    # math.LegacyNewDecWithPrec(N, D)
    (re.compile(r"math\.LegacyNewDecWithPrec\((\d+),\s*(\d+)\)"),
     lambda m: float(m.group(1)) / (10 ** int(m.group(2)))),

    # Plain number
    (re.compile(r"^(\d+(?:\.\d+)?)$"),
     lambda m: float(m.group(1))),

    # Bare integer with underscores
    (re.compile(r"^(\d[\d_]*)$"),
     lambda m: float(m.group(1).replace("_", ""))),
]


def resolve_cosmos_to_float(expr: str) -> float | None:
    if not expr:
        return None
    expr = expr.strip()
    for pattern, handler in _COSMOS_RESOLVERS:
        m = pattern.search(expr)
        if m:
            try:
                return handler(m)
            except (ValueError, ZeroDivisionError):
                return None
    return None


# ---------------------------------------------------------------------------
# Public: resolve a symbol record
# ---------------------------------------------------------------------------

def resolve_parameter_value(
    sym: dict,
    const_chain: list[dict],
    const_index: dict,
) -> dict:
    """
    Try to resolve a parameter symbol to a code_value float.

    Walks the const_chain (built by M3) first, then falls back to
    the symbol's own raw_value.

    Returns a dict with at least:
      {symbol, code_value, resolution_depth, raw_value_used}
    """
    framework = sym.get("framework", "unknown")
    sym_name = sym.get("symbol", "")

    # Walk const_chain (M3 decided the fqname order)
    for node in const_chain:
        expr = node.get("value_expr")
        if not expr:
            continue

        if framework == "cosmos_sdk":
            val = resolve_cosmos_to_float(expr)
            if val is not None:
                return {
                    "symbol": sym_name,
                    "code_value": val,
                    "resolution_depth": 0,
                    "raw_value_used": expr,
                }
        else:  # substrate
            val, depth = resolve_to_float(expr, const_index)
            if val is not None:
                return {
                    "symbol": sym_name,
                    "code_value": val,
                    "resolution_depth": depth,
                    "raw_value_used": expr,
                }

    # Fallback: symbol's own raw_value
    raw = sym.get("raw_value")
    if raw:
        if framework == "cosmos_sdk":
            val = resolve_cosmos_to_float(raw)
        else:
            val, depth = resolve_to_float(raw, const_index)
            if val is None:
                depth = 0
        if val is not None:
            return {
                "symbol": sym_name,
                "code_value": val,
                "resolution_depth": depth if framework != "cosmos_sdk" else 0,
                "raw_value_used": raw,
            }

    return {
        "symbol": sym_name,
        "code_value": None,
        "resolution_depth": 0,
        "raw_value_used": raw,
    }
