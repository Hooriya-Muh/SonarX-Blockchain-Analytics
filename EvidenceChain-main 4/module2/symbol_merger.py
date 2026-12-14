"""
symbol_merger.py — Path A + Path B Symbol Merger

Merges Path A (pattern_registry) and Path B (codebert) symbol lists,
removes duplicates (Path A wins on conflict), and writes the final
symbols.jsonl to workspace/{chain}/docs/{chain}_symbols.jsonl.
"""

import json
from pathlib import Path


def merge_symbols(
    symbols_a: list[dict],
    symbols_b: list[dict],
    output_path: Path,
) -> int:
    """
    Merge Path A and Path B results, write to output_path.

    Deduplication rule: if the same (rule_id, file, line) appears in both
    paths, the Path A entry wins (higher confidence, deterministic).

    Args:
        symbols_a:    Symbols from Path A (may be empty for unknown frameworks).
        symbols_b:    Symbols from Path B (may be empty for known frameworks).
        output_path:  Destination JSONL file.

    Returns:
        Total number of records written.
    """
    merged: dict[tuple, dict] = {}

    # Index Path A by (rule_id, param_name) — Path A entries are authoritative
    for sym in symbols_a:
        key = (sym["rule_id"], sym.get("param_name", ""))
        if key not in merged or sym["confidence"] > merged[key]["confidence"]:
            merged[key] = sym

    # Add Path B entries only for (rule_id, param_name) not already covered by Path A
    for sym in symbols_b:
        key = (sym["rule_id"], sym.get("param_name", ""))
        if key not in merged:
            merged[key] = sym
        elif merged[key]["symbol"] == "NOT_FOUND" and sym["symbol"] != "NOT_FOUND":
            # Path A found nothing — use Path B result
            merged[key] = sym

    records = list(merged.values())

    # Sort: matched entries first, then NOT_FOUND; secondary sort by rule_id + param_name
    records.sort(key=lambda s: (s["symbol"] == "NOT_FOUND", s["rule_id"], s.get("param_name", "")))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    found = sum(1 for r in records if r["symbol"] != "NOT_FOUND")
    not_found = len(records) - found
    print(f"[merger] {found} matched  |  {not_found} NOT_FOUND  |  total {len(records)}")
    return len(records)
