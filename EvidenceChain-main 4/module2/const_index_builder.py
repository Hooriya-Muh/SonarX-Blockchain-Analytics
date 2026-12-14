"""
module2/const_index_builder.py — Build fqname-primary const index from all AST hits.

Consumed by M3 const_chain_tracer for symbol resolution.
Stored at workspace/{chain}/cache/const_index.json.
"""

from __future__ import annotations

import json
from pathlib import Path


_RUNTIME_CONFIG_FRAGMENTS = frozenset([
    "runtime", "config", "parameters", "parameter_types",
])


def _is_runtime_config(file_path: str) -> bool:
    norm = file_path.replace("\\", "/").lower()
    return any(frag in norm for frag in _RUNTIME_CONFIG_FRAGMENTS)


def build_const_index(all_const_hits: list[dict]) -> dict:
    """
    Build a two-way index over all raw AST hits collected by path_a_extractor.

    Returns:
      {
        "by_fqname": {
          "frame/staking/src/lib.rs::SlashFractionDoubleSign": {
            "value_expr": "Perbill::from_percent(20)",
            "file": "frame/staking/src/lib.rs",
            "line": 234,
            "framework": "substrate"
          },
          ...
        },
        "by_symbol": {
          "SlashFractionDoubleSign": [
            {"fqname": "...", "file": "...", "line": ..., "confidence": 1.0},
            ...
          ]  # sorted: runtime_config paths first, then confidence desc, then lexicographic
        }
      }
    """
    by_fqname: dict[str, dict] = {}
    # symbol -> list of candidates (for dedup + sorting)
    by_symbol_raw: dict[str, list[dict]] = {}

    for hit in all_const_hits:
        symbol = hit.get("symbol") or ""
        file_path = hit.get("file") or ""
        if not symbol or not file_path:
            continue

        # Normalise file path separators
        file_norm = file_path.replace("\\", "/")
        fqname = f"{file_norm}::{symbol}"

        entry = {
            "value_expr": hit.get("raw_value"),
            "file": file_norm,
            "line": hit.get("line"),
            "framework": hit.get("framework", "unknown"),
        }
        by_fqname[fqname] = entry  # last write wins for duplicate fqnames

        candidate = {
            "fqname": fqname,
            "file": file_norm,
            "line": hit.get("line"),
            "confidence": 1.0 if _is_runtime_config(file_norm) else 0.7,
        }
        by_symbol_raw.setdefault(symbol, []).append(candidate)

    # Sort each symbol's candidates: runtime_config first, then confidence desc, then fqname asc
    by_symbol: dict[str, list[dict]] = {}
    for symbol, candidates in by_symbol_raw.items():
        seen_fqnames: set[str] = set()
        deduped: list[dict] = []
        for c in candidates:
            if c["fqname"] not in seen_fqnames:
                seen_fqnames.add(c["fqname"])
                deduped.append(c)
        deduped.sort(
            key=lambda c: (
                0 if _is_runtime_config(c["file"]) else 1,
                -c["confidence"],
                c["fqname"],
            )
        )
        by_symbol[symbol] = deduped

    return {"by_fqname": by_fqname, "by_symbol": by_symbol}


def save_const_index(index: dict, chain_dir: Path) -> Path:
    out_path = chain_dir / "cache" / "const_index.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=2)
    print(f"[const_index] Saved {len(index['by_fqname'])} fqname entries -> {out_path}")
    return out_path


def load_const_index(chain_dir: Path) -> dict:
    path = chain_dir / "cache" / "const_index.json"
    if not path.exists():
        return {"by_fqname": {}, "by_symbol": {}}
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)
