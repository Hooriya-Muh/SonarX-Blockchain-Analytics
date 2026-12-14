from __future__ import annotations

from collections import defaultdict
from typing import Any


def _normalize_process_role(function_role: str) -> str:
    if function_role.startswith("function."):
        return function_role.split(".", 1)[1]
    return "other"


def build_processes(groups: list[dict[str, Any]]) -> None:
    for group in groups:
        function_index = group.get("function_index", {})
        process_map: dict[str, dict[str, Any]] = {}
        relation_groups: dict[str, set[str]] = defaultdict(set)
        role_by_symbol = {
            str(sym.get("symbol") or ""): str(sym.get("semantic_role") or "")
            for sym in group.get("symbols", [])
            if sym.get("symbol")
        }

        for edge in group.get("process_edges", []):
            fn_name = edge.get("via_function") or edge.get("to")
            if not fn_name or fn_name not in function_index:
                continue
            fn_entity = function_index[fn_name]
            process_id = f"{_normalize_process_role(fn_entity.get('role', 'function.other'))}:{fn_name}"
            process = process_map.setdefault(process_id, {
                "process_id": process_id,
                "role": fn_entity.get("role"),
                "functions": [fn_name],
                "inputs": set(),
                "outputs": set(),
                "state_entities": set(),
                "parameter_entities": set(),
                "operations": set(fn_entity.get("observed_operations", [])),
                "called_helpers": set(fn_entity.get("called_helpers", [])),
                "snippet": fn_entity.get("snippet"),
            })
            relation_groups[process_id].add(edge.get("relation"))
            if edge.get("from_entity_type") == "state":
                process["state_entities"].add(edge.get("from"))
                process["inputs"].add(edge.get("from"))
                if edge.get("relation") in {"updated_in", "initialized_in", "pruned_by", "removed_by"}:
                    process["outputs"].add(edge.get("from"))
            elif edge.get("from_entity_type") == "parameter":
                process["parameter_entities"].add(edge.get("from"))
                process["inputs"].add(edge.get("from"))
            if edge.get("to_entity_type") == "state":
                process["state_entities"].add(edge.get("to"))
                process["outputs"].add(edge.get("to"))

        for edge in group.get("structural_edges", []):
            fn_name = edge.get("function") or edge.get("via_function")
            if not fn_name or fn_name not in function_index:
                continue
            fn_entity = function_index[fn_name]
            process_id = f"{_normalize_process_role(fn_entity.get('role', 'function.other'))}:{fn_name}"
            process = process_map.setdefault(process_id, {
                "process_id": process_id,
                "role": fn_entity.get("role"),
                "functions": [fn_name],
                "inputs": set(),
                "outputs": set(),
                "state_entities": set(),
                "parameter_entities": set(),
                "operations": set(fn_entity.get("observed_operations", [])),
                "called_helpers": set(fn_entity.get("called_helpers", [])),
                "snippet": fn_entity.get("snippet"),
            })
            edge_type = str(edge.get("edge_type") or "")
            relation_groups[process_id].add(edge_type)
            if edge_type:
                process["operations"].add(edge_type)
            if edge.get("operator"):
                process["operations"].add(str(edge.get("operator")))

            src_name = str(edge.get("source_symbol") or edge.get("from") or "")
            dst_name = str(edge.get("target_symbol") or edge.get("to") or "")
            src_role = role_by_symbol.get(src_name, "")
            dst_role = role_by_symbol.get(dst_name, "")

            if src_name:
                process["inputs"].add(src_name)
                if src_role.startswith("state."):
                    process["state_entities"].add(src_name)
                elif src_role.startswith("parameter."):
                    process["parameter_entities"].add(src_name)

            if dst_name and dst_role:
                if edge_type in {"assigned_to", "state_write"}:
                    process["outputs"].add(dst_name)
                elif edge_type == "compared_with":
                    process["inputs"].add(dst_name)

                if dst_role.startswith("state."):
                    process["state_entities"].add(dst_name)
                elif dst_role.startswith("parameter."):
                    process["parameter_entities"].add(dst_name)

        processes: list[dict[str, Any]] = []
        for process_id, process in sorted(process_map.items()):
            processes.append({
                "process_id": process_id,
                "role": process["role"],
                "functions": process["functions"],
                "inputs": sorted(x for x in process["inputs"] if x),
                "outputs": sorted(x for x in process["outputs"] if x),
                "state_entities": sorted(x for x in process["state_entities"] if x),
                "parameter_entities": sorted(x for x in process["parameter_entities"] if x),
                "operations": sorted(process["operations"]),
                "relations": sorted(relation_groups.get(process_id, set())),
                "called_helpers": sorted(process["called_helpers"])[:15],
                "snippet": process["snippet"],
            })

        group["processes"] = processes
