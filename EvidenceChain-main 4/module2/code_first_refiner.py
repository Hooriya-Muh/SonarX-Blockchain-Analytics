"""
Module 2 — Code-First Refiner (Phase 2: Precision)

Augments CODE_ONLY candidates from Phase 1 (code_first_extractor.py) with
structural evidence from the reference graph BFS (reference_graph.py).

Core principle: BOOSTER, not GATEKEEPER.
  - graph traversal success  → confidence rises
  - graph traversal failure  → confidence drops slightly, candidate KEPT
  - never drops a Phase 1 candidate regardless of graph result

Called from path_a_extractor.py after extract_code_first().
"""

from __future__ import annotations

from pathlib import Path

from reference_graph import expand_from_seeds


# ---------------------------------------------------------------------------
# Confidence adjustment
# ---------------------------------------------------------------------------

def _confidence_delta(hop: int | None, graph_failed: bool) -> float:
    """
    Asymmetric, non-linear confidence adjustment.

    Build failure (-0.10) is penalised LESS than "path not found" (-0.15)
    because a parse failure reflects the tool's limitation, not evidence
    that the symbol is unrelated to PoS.

    hop=1 gets the biggest boost: direct call from a known seed is strong
    structural evidence. hop=2 is good; hop=3 is marginal.
    """
    if graph_failed:
        return -0.10
    if hop is None:
        return -0.15      # BFS ran but found no path to this candidate
    return {1: +0.20, 2: +0.15, 3: +0.05}.get(hop, +0.05)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def refine_code_only_symbols(
    code_only_candidates: list[dict],
    matched_symbols: list[dict],
    repo_dir: Path,
    framework: str,
    max_hops: int = 2,
) -> list[dict]:
    """
    Run reference graph BFS from known PoS seeds and use reachability to
    adjust the confidence of CODE_ONLY candidates.

    Parameters
    ----------
    code_only_candidates : Phase 1 output from extract_code_first()
    matched_symbols      : Doc-driven symbols (used to build BFS seed set)
    repo_dir             : Absolute repository root path
    framework            : "substrate" or "cosmos_sdk"
    max_hops             : BFS depth limit (default 2, hard-capped at 3)

    Returns
    -------
    Same list with confidence adjusted and these fields added per record:
      discovery_source    : "code_first_refined"
      structural_relevance: True if BFS found a path, False otherwise
      graph_hops          : int hop count, or None if no path / graph failed
      seed_symbol         : str name of the seed node that leads to this symbol
      traversal_path      : list of [file, symbol] pairs from seed to target
    """
    # Build seed_nodes ONLY from doc-driven matched symbols.
    # Including code_only_candidates in seed_nodes would make every candidate
    # trivially "reachable" from itself at hop=0, defeating the structural check.
    # Correct semantics: start BFS from known-good PoS symbols, test if candidates
    # are reachable FROM those seeds via call/reference chains.
    seed_nodes: set[tuple[str, str]] = {
        (s["file"], s["symbol"])
        for s in matched_symbols
        if s.get("file") and s.get("symbol") and s.get("symbol") != "NOT_FOUND"
    }

    graph_failed = False
    try:
        reachable = expand_from_seeds(seed_nodes, repo_dir, framework, max_hops)
    except Exception as exc:
        print(f"[code_first_refiner] WARNING: BFS failed ({exc}) — keeping all candidates with reduced confidence")
        graph_failed = True
        reachable = {}

    # reachable keys use ABSOLUTE paths (resolved inside expand_from_seeds).
    # Build a fast lookup: abs_path -> {symbol -> info}
    reachable_by_sym: dict[tuple[str, str], dict] = {}
    for (abs_file, sym_name), info in reachable.items():
        # Normalise to allow path-separator-agnostic lookup
        norm_abs = abs_file.replace("\\", "/").lower()
        reachable_by_sym[(norm_abs, sym_name)] = info

    def _lookup(rel_file: str, symbol: str) -> dict | None:
        """Check if (rel_file, symbol) is reachable; resolves rel→abs."""
        abs_file = str((repo_dir / rel_file).resolve()).replace("\\", "/").lower()
        return reachable_by_sym.get((abs_file, symbol))

    refined: list[dict] = []
    for sym in code_only_candidates:
        sym = dict(sym)  # do not mutate the original
        info = _lookup(sym.get("file", ""), sym.get("symbol", ""))

        if info is not None:
            hop = info["hop"]
            path = info["path"]   # [(file, symbol), ...]

            # Seed node is path[0]; extract symbol name for the audit field
            seed_node = path[0] if path else None
            seed_symbol = seed_node[1] if seed_node else None

            sym["discovery_source"]     = "code_first_refined"
            sym["candidate_source"]     = "graph_expand"
            sym["structural_relevance"] = True
            sym["graph_hops"]           = hop
            sym["seed_symbol"]          = seed_symbol
            # Store as list-of-lists so it serialises cleanly to JSON
            sym["traversal_path"]       = [list(node) for node in path]

            delta = _confidence_delta(hop, False)
        else:
            sym["candidate_source"]     = sym.get("candidate_source", "code_first")
            sym["structural_relevance"] = False
            sym["graph_hops"]           = None
            sym["seed_symbol"]          = None
            sym["traversal_path"]       = []

            delta = _confidence_delta(None, graph_failed)

        # Apply delta with floor 0.5
        sym["confidence"] = max(0.5, round(sym["confidence"] + delta, 4))
        refined.append(sym)

    graph_confirmed = sum(1 for s in refined if s.get("structural_relevance"))
    print(
        f"[code_first_refiner] {len(refined)} candidates: "
        f"{graph_confirmed} graph-confirmed, "
        f"{len(refined) - graph_confirmed} unconfirmed (kept)"
    )
    return refined
