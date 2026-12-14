from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from schemas import CanonicalDecl, CanonicalSymbolRecord, EvidenceSpan, ReferenceSite


def _language_from_framework(framework: str | None, file_path: str | None) -> str:
    path = (file_path or "").replace("\\", "/").lower()
    if framework == "substrate" or path.endswith(".rs"):
        return "rust"
    if framework == "cosmos_sdk" or path.endswith(".go"):
        return "go"
    return "unknown"


def _module_path(file_path: str | None) -> list[str]:
    parts = Path((file_path or "").replace("\\", "/")).parts
    return [part for part in parts[:-1] if part and part != "."]


def _scope_path(symbol: dict[str, Any]) -> list[str]:
    explicit = symbol.get("scope_path")
    if isinstance(explicit, list) and explicit:
        return [str(item) for item in explicit]
    module_path = _module_path(symbol.get("file"))
    if module_path:
        return module_path[-3:]
    return ["global"]


def _symbol_kind(symbol: dict[str, Any]) -> str:
    raw = str(symbol.get("symbol_kind") or symbol.get("kind") or "").strip()
    if raw:
        return raw
    lineage = str(symbol.get("lineage") or "")
    if lineage == "GOVERNANCE_DYNAMIC":
        return "storage_or_config"
    if symbol.get("raw_value") is not None:
        return "constant_or_parameter"
    return "symbol"


def _node_type(symbol: dict[str, Any]) -> str:
    kind = _symbol_kind(symbol)
    if "function" in kind or kind == "fn":
        return "function_item"
    if "type" in kind:
        return "type_item"
    return kind


def _context_type(symbol: dict[str, Any]) -> str:
    if symbol.get("lineage") == "GOVERNANCE_DYNAMIC":
        return "governance_access"
    if symbol.get("raw_value") is not None:
        return "value_reference"
    return "symbol_reference"


def _group_key(symbol: dict[str, Any]) -> str:
    symbol_name = str(symbol.get("symbol") or symbol.get("rule_name") or "unknown")
    module_key = "/".join(_module_path(symbol.get("file"))[-3:])
    return f"{module_key}::{symbol_name.lower()}"


def _embedding_similarity(group: list[dict[str, Any]]) -> float:
    if len(group) <= 1:
        return 1.0
    names = {str(item.get("symbol") or "").lower() for item in group}
    return 0.96 if len(names) == 1 else 0.82


def build_canonical_symbol_records(symbols: list[dict[str, Any]]) -> tuple[list[CanonicalSymbolRecord], dict[str, str], dict[str, dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for symbol in symbols:
        grouped[_group_key(symbol)].append(symbol)

    records: list[CanonicalSymbolRecord] = []
    symbol_to_canonical: dict[str, str] = {}
    canonical_index: dict[str, dict[str, Any]] = {}

    for idx, group in enumerate(grouped.values(), start=1):
        ordered = sorted(
            group,
            key=lambda item: (
                str(item.get("file") or ""),
                int(item.get("line") or 0),
                str(item.get("symbol_id") or item.get("symbol") or ""),
            ),
        )
        anchor = ordered[0]
        canonical_id = f"sym_{idx:06d}"
        canonical_name = str(anchor.get("symbol") or anchor.get("rule_name") or f"symbol_{idx}")
        files_seen = {str(item.get("file") or "") for item in ordered}
        record = CanonicalSymbolRecord(
            symbol_id=canonical_id,
            canonical_name=canonical_name,
            symbol_kind=_symbol_kind(anchor),
            language=_language_from_framework(anchor.get("framework"), anchor.get("file")),
            module_path=_module_path(anchor.get("file")),
            raw_names=sorted({str(item.get("symbol") or canonical_name) for item in ordered}),
            decl=CanonicalDecl(
                file=str(anchor.get("file") or ""),
                start_line=int(anchor.get("line") or 0),
                end_line=int(anchor.get("line") or 0),
                node_type=_node_type(anchor),
                scope_path=_scope_path(anchor),
            ),
            references=[
                ReferenceSite(
                    file=str(item.get("file") or ""),
                    start_line=int(item.get("line") or 0),
                    end_line=int(item.get("line") or 0),
                    context_type=_context_type(item),
                )
                for item in ordered[:24]
            ],
            canonicalization_signals={
                "same_decl_anchor": len(group) == 1,
                "import_chain_match": len(files_seen) > 1,
                "qualified_name_match": True,
                "embedding_similarity": _embedding_similarity(ordered),
            },
            is_cross_file=len(files_seen) > 1,
            canonicalization_confidence=round(0.97 if len(group) == 1 else 0.88, 4),
        )
        records.append(record)
        canonical_index[canonical_id] = {
            "record": record,
            "members": ordered,
            "evidence": [
                EvidenceSpan(
                    file=str(item.get("file") or ""),
                    start_line=int(item.get("line") or 0),
                    end_line=int(item.get("line") or 0),
                    why="canonical member",
                )
                for item in ordered
            ],
        }
        for item in ordered:
            original_id = str(item.get("symbol_id") or item.get("symbol") or canonical_name)
            symbol_to_canonical[original_id] = canonical_id

    return records, symbol_to_canonical, canonical_index
