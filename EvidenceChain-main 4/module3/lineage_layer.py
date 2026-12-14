from __future__ import annotations

import itertools
from collections import defaultdict

from schemas import LineageNode, LineagePathRecord, RelationEdgeRecord, RoleLabelRecord


def _origin_type(src_role: str, relation: str, dst_role: str) -> str:
    if src_role == "config_parameter" and relation in {"bounded_by", "compared_with"}:
        return "config_to_guard"
    if src_role == "config_parameter" and relation == "derived_from":
        return "config_to_derivation"
    if src_role == "runtime_state" and relation == "writes_to":
        return "state_transition"
    if dst_role == "runtime_state" and relation == "configured_by":
        return "config_to_runtime_effect"
    return "generic_path"


def _is_fallback(edge: RelationEdgeRecord) -> bool:
    if edge.operation.expression_kind == "group_fallback":
        return True
    return any("group-level fallback relation" in str(span.why or "") for span in edge.evidence)


def _summary(src_name: str, src_role: str, relation: str, dst_name: str, fallback: bool) -> str:
    if fallback:
        return f"hypothesized link: {src_name} may affect {dst_name} via {relation}"
    if src_role == "config_parameter" and relation == "bounded_by":
        return f"configured parameter {src_name} constrains {dst_name} during guard evaluation"
    if src_role == "config_parameter" and relation == "configured_by":
        return f"runtime behavior or state {dst_name} is driven by configuration {src_name}"
    if relation == "derived_from":
        return f"{dst_name} is derived from {src_name}"
    if relation == "writes_to":
        return f"{src_name} contributes to state update of {dst_name}"
    return f"{src_name} links to {dst_name} via {relation}"


def build_lineage_records(relation_records: list[RelationEdgeRecord], role_records: list[RoleLabelRecord]) -> list[LineagePathRecord]:
    role_map = {record.symbol_id: record.role for record in role_records}
    name_map = {record.symbol_id: record.canonical_name for record in role_records}
    records: list[LineagePathRecord] = []
    counter = itertools.count(1)
    for edge in relation_records:
        src_role = role_map.get(edge.src_symbol, "unknown")
        dst_role = role_map.get(edge.dst_symbol, "unknown")
        fallback = _is_fallback(edge)
        records.append(
            LineagePathRecord(
                lineage_id=f"lin_{next(counter):06d}",
                target_symbol=edge.dst_symbol,
                target_name=name_map.get(edge.dst_symbol, edge.dst_symbol),
                origin_chain=[
                    LineageNode(node_type="symbol", symbol_id=edge.src_symbol, name=name_map.get(edge.src_symbol, edge.src_symbol), role=src_role),
                    LineageNode(node_type="relation", edge_id=edge.edge_id, relation=edge.relation, operation=edge.operation.type),
                    LineageNode(node_type="symbol", symbol_id=edge.dst_symbol, name=name_map.get(edge.dst_symbol, edge.dst_symbol), role=dst_role),
                ],
                path_summary=_summary(name_map.get(edge.src_symbol, edge.src_symbol), src_role, edge.relation, name_map.get(edge.dst_symbol, edge.dst_symbol), fallback),
                origin_type="fallback_hypothesis" if fallback else _origin_type(src_role, edge.relation, dst_role),
                path_files=sorted({span.file for span in edge.evidence if span.file}),
                path_hops=2,
                evidence=edge.evidence,
                final_confidence=edge.final_confidence,
                needs_review=edge.needs_review or fallback,
            )
        )
    # Second pass: chain adjacent single-hop records into 2-hop (3-node) lineage paths
    # A→B and B→C become A→B→C when both have confidence ≥ 0.70
    by_src_symbol: dict[str, list[LineagePathRecord]] = defaultdict(list)
    for rec in records:
        src_sym = rec.origin_chain[0].symbol_id
        by_src_symbol[src_sym].append(rec)

    seen_chained: set[tuple[str, str, str]] = set()
    chained: list[LineagePathRecord] = []
    for rec_a in records:
        if rec_a.final_confidence < 0.70:
            continue
        # target of rec_a is src of rec_b
        for rec_b in by_src_symbol.get(rec_a.target_symbol, []):
            if rec_b.final_confidence < 0.70:
                continue
            chain_key = (rec_a.origin_chain[0].symbol_id, rec_a.target_symbol, rec_b.target_symbol)
            if chain_key in seen_chained:
                continue
            seen_chained.add(chain_key)
            chained_confidence = round((rec_a.final_confidence + rec_b.final_confidence) / 2, 4)
            # Correct chain: [sym_a, rel_a, sym_b] + [rel_b, sym_c] (skip duplicate sym_b)
            chained.append(
                LineagePathRecord(
                    lineage_id=f"lin_{next(counter):06d}",
                    target_symbol=rec_b.target_symbol,
                    target_name=rec_b.target_name,
                    origin_chain=rec_a.origin_chain + rec_b.origin_chain[1:],
                    path_summary=f"{rec_a.path_summary} then {rec_b.path_summary}",
                    origin_type="chained_flow",
                    path_files=sorted(set(rec_a.path_files + rec_b.path_files)),
                    path_hops=3,
                    evidence=rec_a.evidence + rec_b.evidence,
                    final_confidence=chained_confidence,
                    needs_review=False,
                )
            )
    records.extend(chained)
    return records
