"""
Module 4 — RPC Querier

Enriches normalized records with on-chain values by querying the chain's
RPC endpoint for every record where onchain_query == True.

The adapter is created once (WebSocket connection) and reused across all
records in a single pipeline run.  The framework is inferred from the
records themselves so the caller does not need to pass it explicitly.

For records where onchain_query is not True:
  onchain_value  = None
  symbol_verified = None  (not applicable)

For records where onchain_query == True:
  - adapter.resolve(symbol) → (pallet, storage) or None
  - if resolved: adapter.query(pallet, storage) → onchain_value
    - success: symbol_verified = True
    - not found / error: symbol_verified = False
  - if not resolved: onchain_value = None, symbol_verified = False
"""

from adapters import adapter_factory
from adapters.base import BaseAdapter


def _to_float(value: str | None) -> float | None:
    """
    Try to parse an RPC-returned string as a float.
    Returns float on success, None for non-numeric values
    (lists, dicts, enum strings, etc.).
    """
    if value is None:
        return None
    s = str(value).strip().replace("_", "")
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def enrich_with_onchain(
    records: list[dict],
    rpc_url: str,
) -> list[dict]:
    """
    Add onchain_value and symbol_verified to every record.

    Args:
        records:  List of normalized extractions records (already have code_value).
        rpc_url:  WebSocket or HTTP endpoint for the chain RPC node.

    Returns:
        The same list with onchain_value and symbol_verified added in-place.
    """
    # Determine which records need RPC queries
    onchain_records = [r for r in records if r.get("onchain_query") is True]

    if not onchain_records:
        print("[rpc] No records with onchain_query=True — skipping RPC pass.")
        for rec in records:
            rec["onchain_value"] = None
            rec["symbol_verified"] = None
        return records

    # Infer framework from the first record that needs RPC
    framework: str = onchain_records[0].get("framework", "unknown")
    print(f"[rpc] Framework: {framework!r}  |  RPC records: {len(onchain_records)}")

    # Create adapter once — reuse WebSocket connection across all queries
    adapter: BaseAdapter | None = None
    if rpc_url:
        try:
            adapter = adapter_factory(framework, rpc_url)
        except Exception as exc:
            print(f"[rpc] Failed to create adapter for {framework!r}: {exc}")
            adapter = None

    if adapter is None:
        print(
            f"[rpc] No adapter available for framework={framework!r}. "
            "All onchain_value fields will be null."
        )

    # Process each record
    stats = {"queried": 0, "found": 0, "not_found": 0, "skipped": 0}

    for rec in records:
        if rec.get("onchain_query") is not True:
            rec["onchain_value"] = None
            rec["symbol_verified"] = None
            stats["skipped"] += 1
            continue

        symbol: str = rec.get("symbol") or ""
        raw_value, symbol_verified = _query_record(adapter, symbol, stats)
        # M5 schema requires onchain_value to be float|None.
        # Try numeric parse; store raw string in onchain_raw for non-numeric values
        # (e.g. validator lists, enum strings, structs).
        onchain_value = _to_float(raw_value)
        rec["onchain_value"] = onchain_value
        rec["symbol_verified"] = symbol_verified
        if raw_value is not None and onchain_value is None:
            # Non-numeric — keep as audit trail but don't use for comparison
            rec["onchain_raw"] = raw_value

    if adapter is not None:
        adapter.close()

    print(
        f"[rpc] Done — queried: {stats['queried']}, "
        f"found: {stats['found']}, "
        f"not found: {stats['not_found']}, "
        f"skipped (no onchain_query): {stats['skipped']}"
    )
    return records


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _query_record(
    adapter: BaseAdapter | None,
    symbol: str,
    stats: dict,
) -> tuple[str | None, bool | None]:
    """
    Attempt a single RPC query for the given symbol.

    Returns (onchain_value, symbol_verified).
    """
    if adapter is None:
        stats["not_found"] += 1
        return None, False

    if not symbol or symbol == "NOT_FOUND":
        stats["not_found"] += 1
        return None, False

    key = adapter.resolve(symbol)
    if key is None:
        print(f"[rpc] Cannot resolve symbol {symbol!r} — no mapping found")
        stats["not_found"] += 1
        return None, False

    pallet, storage = key
    stats["queried"] += 1
    value = adapter.query(pallet, storage)

    if value is not None:
        stats["found"] += 1
        return value, True
    else:
        stats["not_found"] += 1
        return None, False
