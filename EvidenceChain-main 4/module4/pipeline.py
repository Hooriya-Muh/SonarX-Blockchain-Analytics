"""
Module 4 — Resolution & On-Chain Verification Pipeline (code-first v3.1)

Input:  workspace/{chain}/docs/{chain}_mechanism_graphs.jsonl  (M3 output)
        workspace/{chain}/cache/const_index.json               (M2 output)
        workspace/{chain}/docs/{chain}_claims.jsonl            (M1 output)
Output: workspace/{chain}/docs/{chain}_normalized.jsonl

Passes:
  1. Resolve parameters → code_value (Substrate/Cosmos SDK value resolver)
  2. RPC Query for runtime_states (onchain_query == True)
  3. Verify claim matches per linked_claim_id
  4. Write normalized.jsonl

Usage:
    python module4/pipeline.py --blockchain-name polkadot [--rpc-url wss://...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULE4_DIR = ROOT / "module4"
WORKSPACE = ROOT / "workspace"

if str(MODULE4_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE4_DIR))

from value_resolver import resolve_parameter_value
from verifier import build_verification_summary

try:
    from rpc_querier import enrich_with_onchain
    _RPC_AVAILABLE = True
except Exception:
    _RPC_AVAILABLE = False


# ---------------------------------------------------------------------------
# Chain registry — loaded from chain_registry.json (single source of truth)
# ---------------------------------------------------------------------------

def _load_chain_registry() -> dict:
    registry_path = MODULE4_DIR / "chain_registry.json"
    try:
        return json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


_CHAIN_REGISTRY: dict = _load_chain_registry()


def _build_migration_zeroed_set(chain: str) -> frozenset[str]:
    """Return set of 'Pallet.Storage' strings known to be zeroed by a migration."""
    entry = _CHAIN_REGISTRY.get(chain.lower(), {})
    return frozenset(entry.get("migration_zeroed_storage", []))


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_mechanism_graphs(chain_dir: Path, chain: str) -> list[dict]:
    path = chain_dir / "docs" / f"{chain}_mechanism_graphs.jsonl"
    if not path.exists():
        print(f"[ERROR] mechanism_graphs.jsonl not found: {path}")
        print("        Run Module 3 first.")
        sys.exit(1)
    records = _read_jsonl(path)
    print(f"[pipeline] Loaded {len(records)} mechanism graphs from {path}")
    return records


def load_claims(chain_dir: Path, chain: str) -> list[dict]:
    path = chain_dir / "docs" / f"{chain}_claims.jsonl"
    records = _read_jsonl(path)
    print(f"[pipeline] Loaded {len(records)} claims from {path}")
    return records


def load_const_index(chain_dir: Path) -> dict:
    path = chain_dir / "cache" / "const_index.json"
    if not path.exists():
        print("[pipeline] WARNING: const_index.json not found")
        return {"by_fqname": {}, "by_symbol": {}}
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _resolve_rpc_url(chain: str, provided: str | None) -> str | None:
    if provided:
        return provided
    # Try config.json
    config_path = WORKSPACE / chain / "config.json"
    if config_path.exists():
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            url = cfg.get("rpc_url")
            if url:
                print(f"[pipeline] RPC URL from config.json: {url}")
                return url
        except Exception:
            pass
    # Chain registry (chain_registry.json)
    entry = _CHAIN_REGISTRY.get(chain.lower())
    if entry:
        url = entry.get("rpc_url")
        if url:
            print(f"[pipeline] Using chain_registry.json endpoint: {url}")
            return url
    return None


# ---------------------------------------------------------------------------
# Semantic notes helper
# ---------------------------------------------------------------------------

def _summarize_semantic_symbol(sym: dict) -> dict:
    usage = sym.get("usage_facts", [])
    if any(f.get("context") == "state_read" for f in usage):
        text = "Participates in runtime state-dependent mechanism logic."
    elif any(f.get("context") == "function_param" for f in usage):
        text = "Passed through mechanism functions as a behavioral input."
    else:
        text = "Represents behavioral or semantic mechanism evidence."
    return {"symbol": sym.get("symbol"), "note": text}


# ---------------------------------------------------------------------------
# Main pass
# ---------------------------------------------------------------------------

def process_mechanism(
    graph: dict,
    const_index: dict,
    claims_by_id: dict,
    rpc_results: dict,
    migration_zeroed: frozenset[str] = frozenset(),
) -> dict:
    """
    Resolve one mechanism graph record into a normalized record.
    """
    mech_id = graph["mechanism_id"]
    framework = graph.get("framework", "unknown")
    linked_cids = graph.get("linked_claim_ids", [])
    const_chain_map = graph.get("const_chain", {})

    # --- Pass 1: Resolve parameters ---
    parameter_values: list[dict] = []
    for param_sym in graph.get("parameters", []):
        sym_name = param_sym.get("symbol", "")
        chain_nodes = const_chain_map.get(sym_name, [])
        pv = resolve_parameter_value(param_sym, chain_nodes, const_index)
        pv["symbol_id"] = param_sym.get("symbol_id")
        pv["file"] = param_sym.get("file")
        pv["line"] = param_sym.get("line")
        pv["raw_value"] = param_sym.get("raw_value")
        parameter_values.append(pv)

    # --- Pass 2: RPC / runtime_state values ---
    runtime_state_values: list[dict] = []
    rpc_status = "skipped"
    for rs_sym in graph.get("runtime_states", []):
        sym_name = rs_sym.get("symbol", "")
        onchain_val = rpc_results.get(sym_name) if rpc_results else None
        # Annotate values zeroed by known chain migrations
        pallet_key = rs_sym.get("pallet_storage_key", "")
        value_note: str | None = None
        if onchain_val in (None, "0", "None", "") and pallet_key in migration_zeroed:
            value_note = "migration_zeroed"
        elif onchain_val in ("0", "None", "") and not pallet_key:
            # Attempt symbol-level match when pallet_storage_key absent
            for mz in migration_zeroed:
                if mz.split(".")[-1] == sym_name:
                    value_note = "migration_zeroed"
                    break
        runtime_state_values.append({
            "symbol":        sym_name,
            "symbol_id":     rs_sym.get("symbol_id"),
            "onchain_value": onchain_val,
            "value_note":    value_note,
            "file":          rs_sym.get("file"),
            "line":          rs_sym.get("line"),
        })
    if rpc_results is not None:
        rpc_status = "ok" if rpc_results else "unavailable"

    # --- Structural summaries ---
    structural_summaries: list[dict] = [
        {"symbol": s.get("symbol"), "symbol_id": s.get("symbol_id"),
         "file": s.get("file"), "line": s.get("line")}
        for s in graph.get("structural", [])
    ]

    # --- Semantic notes ---
    semantic_notes: list[dict] = [
        _summarize_semantic_symbol(s) for s in graph.get("semantic", [])
    ]

    # --- Pass 3: Verify per-claim ---
    verification_summary = build_verification_summary(
        linked_claim_ids=linked_cids,
        claims_by_id=claims_by_id,
        parameter_values=parameter_values,
    )

    # doc_claim snapshot (quick access)
    doc_claim = graph.get("doc_claim")

    return {
        "mechanism_id":     mech_id,
        "mechanism_name":   graph.get("mechanism_name"),
        "claim_origin":     graph.get("claim_origin", "code"),
        "linked_claim_ids": linked_cids,
        "doc_claim":        doc_claim,
        "parameter_values":      parameter_values,
        "runtime_state_values":  runtime_state_values,
        "structural_summaries":  structural_summaries,
        "semantic_notes":        semantic_notes,
        "verification_summary":  verification_summary,
        "rpc_status":       rpc_status,
        # Pass through graph fields needed by M5
        "graph_basis":      graph.get("graph_basis", {}),
        "call_graph":       graph.get("call_graph", []),
        "data_flow":        graph.get("data_flow", []),
        "const_chain":      graph.get("const_chain", {}),
        "framework":        graph.get("framework", "unknown"),
    }


def run_pipeline(chain: str, rpc_url: str | None) -> Path:
    chain_dir = WORKSPACE / chain
    print(f"\n{'='*60}")
    print(f"  Module 4 — Resolution & Verification  |  chain: {chain}")
    print(f"{'='*60}\n")

    graphs = load_mechanism_graphs(chain_dir, chain)
    claims = load_claims(chain_dir, chain)
    const_index = load_const_index(chain_dir)
    claims_by_id = {c["claim_id"]: c for c in claims if c.get("claim_id")}

    # Framework validation — warn early if any graph has an unrecognised framework
    _KNOWN_FRAMEWORKS = {"substrate", "cosmos_sdk"}
    frameworks_seen = {g.get("framework", "unknown") for g in graphs}
    unknown_fw = frameworks_seen - _KNOWN_FRAMEWORKS - {"unknown"}
    if unknown_fw:
        print(f"[pipeline] WARNING: unrecognised framework values in graphs: {unknown_fw}")
        print(f"           Known frameworks: {_KNOWN_FRAMEWORKS}")
        print(f"           Tip: check filter_config.json keys and adapter_factory() mappings")
    unknown_count = sum(1 for g in graphs if g.get("framework") in ("unknown", None))
    if unknown_count:
        print(f"[pipeline] WARNING: {unknown_count}/{len(graphs)} graphs have framework='unknown' — RPC adapter will be skipped for these")

    # RPC pass
    resolved_rpc_url = _resolve_rpc_url(chain, rpc_url)
    rpc_results: dict | None = None
    if resolved_rpc_url and _RPC_AVAILABLE:
        print(f"[pipeline] RPC pass -> {resolved_rpc_url}")
        try:
            # Collect all runtime_state symbols needing query
            # Inject framework from the mechanism graph so the RPC adapter is selected correctly
            rpc_candidates = []
            for g in graphs:
                graph_framework = g.get("framework", "unknown")
                for rs in g.get("runtime_states", []):
                    if rs.get("onchain_query", False):
                        candidate = dict(rs)
                        if not candidate.get("framework") or candidate["framework"] == "unknown":
                            candidate["framework"] = graph_framework
                        rpc_candidates.append(candidate)
            if rpc_candidates:
                enriched = enrich_with_onchain(rpc_candidates, resolved_rpc_url)
                rpc_results = {
                    r.get("symbol"): r.get("onchain_value")
                    for r in enriched
                    if r.get("symbol")
                }
                print(f"[pipeline] RPC: {len(rpc_results)} values retrieved")
        except Exception as exc:
            print(f"[pipeline] WARNING: RPC pass failed ({exc}) — rpc_status=unavailable")
            rpc_results = {}
    else:
        if not resolved_rpc_url:
            print("[pipeline] RPC pass skipped (no endpoint available)")
        rpc_results = None

    # Migration-zero annotation set for this chain
    migration_zeroed = _build_migration_zeroed_set(chain)
    if migration_zeroed:
        print(f"[pipeline] Migration-zeroed storage items tracked: {len(migration_zeroed)}")

    # Process all mechanisms
    normalized: list[dict] = [
        process_mechanism(g, const_index, claims_by_id, rpc_results, migration_zeroed)
        for g in graphs
    ]

    # Stats
    verified = sum(
        1 for r in normalized
        if r["verification_summary"]["status"] == "verified"
    )
    with_code_val = sum(
        1 for r in normalized
        if any(p.get("code_value") is not None for p in r["parameter_values"])
    )

    out_path = chain_dir / "docs" / f"{chain}_normalized.jsonl"
    _write_jsonl(out_path, normalized)

    print(f"\n[pipeline] Done: {len(normalized)} mechanisms")
    print(f"  verified:       {verified}")
    print(f"  with code_val:  {with_code_val}")
    print(f"  rpc_status:     {'ok' if rpc_results else 'skipped/unavailable'}")
    print(f"  -> {out_path}")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 4 — Resolution & Verification")
    parser.add_argument("--blockchain-name", required=True,
                        help="Chain name (e.g. polkadot)")
    parser.add_argument("--rpc-url", default=None,
                        help="WebSocket/HTTP RPC endpoint (optional)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(args.blockchain_name, args.rpc_url)


if __name__ == "__main__":
    main()
