"""
Module 2 — ProofUnit Builder

Reads structural edges (produced by structural_cache.py) and packages them
as typed ProofUnit records. These serve as the code-first evidence layer
consumed by Module 3's relation builder.
"""

from __future__ import annotations

import json
from pathlib import Path


# ---------------------------------------------------------------------------
# Mapping tables
# ---------------------------------------------------------------------------

_EDGE_TYPE_TO_UNIT_TYPE: dict[str, str] = {
    "compared_with": "comparison",
    "assigned_to": "assignment",
    "state_write": "state_access",
    "state_read": "state_access",
    "passed_to": "call_return",
    "returned_from": "call_return",
}

# role_hint for source symbol, keyed by edge_type
_SRC_ROLE_HINT: dict[str, str] = {
    "compared_with": "threshold_or_bound",
    "assigned_to": "derived_value",
    "state_write": "config_parameter",
    "state_read": "config_parameter",
    "passed_to": "config_parameter",
    "returned_from": "config_parameter",
}

# role_hint for target symbol, keyed by edge_type
_DST_ROLE_HINT: dict[str, str] = {
    "compared_with": "guard_input",
    "assigned_to": "config_parameter",
    "state_write": "runtime_state",
    "state_read": "runtime_state",
    "passed_to": "config_parameter",
    "returned_from": "config_parameter",
}

_EVIDENCE_STRENGTH: dict[str, str] = {
    "compared_with": "explicit",
    "assigned_to": "explicit",
    "state_write": "explicit",
    "state_read": "explicit",
    "passed_to": "inferred",
    "returned_from": "inferred",
}


# ---------------------------------------------------------------------------
# Core builder
# ---------------------------------------------------------------------------

def _make_symbol_id(file: str, symbol_name: str) -> str:
    """Synthetic symbol ID when structural IDs are absent."""
    return f"{file}::{symbol_name}"


def _build_symbols(edge: dict) -> list[dict]:
    """Build the [source, target] symbol list for one edge."""
    file = str(edge.get("file") or "")
    edge_type = str(edge.get("edge_type") or "")
    source_symbol = str(edge.get("source_symbol") or "")
    target_symbol = str(edge.get("target_symbol") or "")

    src_id = str(edge.get("source_symbol_id") or "") or _make_symbol_id(file, source_symbol)
    dst_id = str(edge.get("target_symbol_id") or "") or _make_symbol_id(file, target_symbol)

    src_role = _SRC_ROLE_HINT.get(edge_type, "")
    dst_role = _DST_ROLE_HINT.get(edge_type, "")

    return [
        {"symbol_id": src_id, "role_hint": src_role},
        {"symbol_id": dst_id, "role_hint": dst_role},
    ]


def build_proof_units(structural_edges: list[dict]) -> list[dict]:
    """Build proof units from structural edges.

    Parameters
    ----------
    structural_edges:
        Records from structural_cache — each has fields:
        structural_edge_id, file, function, line, edge_type, operator,
        source_symbol, target_symbol, target_kind, snippet,
        source_symbol_id, target_symbol_id

    Returns
    -------
    list of proof unit dicts matching the ProofUnit schema.
    """
    seen: set[tuple[str, str, str, str, str, int]] = set()
    proof_units: list[dict] = []
    counter = 1

    for edge in structural_edges:
        edge_type = str(edge.get("edge_type") or "")
        unit_type = _EDGE_TYPE_TO_UNIT_TYPE.get(edge_type)
        if unit_type is None:
            # Unknown edge type — skip
            continue

        file = str(edge.get("file") or "")
        function = str(edge.get("function") or "")
        line = int(edge.get("line") or 0)
        source_symbol = str(edge.get("source_symbol") or "")
        target_symbol = str(edge.get("target_symbol") or "")

        # Skip self-referencing edges
        if source_symbol == target_symbol:
            continue

        # Deduplicate
        dedup_key = (file, function, edge_type, source_symbol, target_symbol, line)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        operator = edge.get("operator") or None

        # For comparisons with >= or >, swap source/target so the threshold/bound
        # is always the source (lhs <= rhs means rhs is the bound).
        # A >= B means A is the larger/state side, B is the lower bound → src=B (bound), dst=A
        if edge_type == "compared_with" and operator in {">=", ">", "<=", "<"}:
            edge = dict(edge)
            edge["source_symbol"] = target_symbol
            edge["target_symbol"] = source_symbol
            src_id_orig = edge.get("source_symbol_id")
            dst_id_orig = edge.get("target_symbol_id")
            edge["source_symbol_id"] = dst_id_orig
            edge["target_symbol_id"] = src_id_orig
            source_symbol, target_symbol = target_symbol, source_symbol

        snippet = str(edge.get("snippet") or "")
        evidence_strength = _EVIDENCE_STRENGTH.get(edge_type, "inferred")
        symbols = _build_symbols(edge)

        proof_unit: dict = {
            "proof_unit_id": f"pu_{counter:07d}",
            "unit_type": unit_type,
            "file": file,
            "function": function,
            "line_start": line,
            "line_end": line,
            "symbols": symbols,
            "operator": operator if unit_type == "comparison" else None,
            "snippet": snippet,
            "evidence_strength": evidence_strength,
        }
        proof_units.append(proof_unit)
        counter += 1

    return proof_units


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def save_proof_units(proof_units: list[dict], chain_dir: Path, chain: str) -> Path:
    """Save proof units to workspace/{chain}/docs/{chain}_proof_units.jsonl.

    Returns the path written.
    """
    out_path = chain_dir / "docs" / f"{chain}_proof_units.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for pu in proof_units:
            fh.write(json.dumps(pu, ensure_ascii=False) + "\n")
    return out_path


def load_proof_units(chain_dir: Path, chain: str) -> list[dict]:
    """Load proof units from workspace/{chain}/docs/{chain}_proof_units.jsonl.

    Returns an empty list if the file does not exist.
    """
    in_path = chain_dir / "docs" / f"{chain}_proof_units.jsonl"
    if not in_path.exists():
        return []
    records: list[dict] = []
    with in_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
