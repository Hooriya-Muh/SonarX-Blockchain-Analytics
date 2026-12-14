"""
module3/call_graph_builder.py — Build per-mechanism call graph from M2 call_edges.

Merges call_edges from all symbols in a group into a unified call graph.
Empty call_edges → call_graph: [] (normal, not an error).
"""

from __future__ import annotations


def build_call_graphs(groups: list[dict]) -> None:
    """
    Populate 'call_graph' on each group in-place.

    call_graph: [
      {
        "function": str,
        "file": str,
        "uses": [symbol_names referenced by this function],
        "calls": [callee function names]
      },
      ...
    ]
    """
    for group in groups:
        syms = group.get("symbols", [])

        # Map: function_name → {"file": ..., "uses": set, "calls": set}
        fn_map: dict[str, dict] = {}

        for sym in syms:
            sym_name = sym.get("symbol") or ""
            if not sym_name or sym_name == "NOT_FOUND":
                continue

            for edge in sym.get("call_edges", []):
                caller = edge.get("caller")
                callee = edge.get("callee")
                file_ = edge.get("file", sym.get("file", ""))
                if not caller:
                    continue

                if caller not in fn_map:
                    fn_map[caller] = {"file": file_, "uses": set(), "calls": set()}

                fn_map[caller]["uses"].add(sym_name)
                if callee:
                    fn_map[caller]["calls"].add(callee)

        # Convert to list
        call_graph = [
            {
                "function": fn_name,
                "file": info["file"],
                "uses": sorted(info["uses"]),
                "calls": sorted(info["calls"]),
            }
            for fn_name, info in sorted(fn_map.items())
        ]
        group["call_graph"] = call_graph
