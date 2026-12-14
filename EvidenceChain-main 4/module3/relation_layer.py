from __future__ import annotations

import itertools
from typing import Any

try:
    from schemas import EvidenceSpan, RelationCandidate, RelationEdgeRecord, RelationOperation
    from semantic_classifiers import PairSemanticClassifier
    from semantic_taxonomy import control_context_from_edge, default_relation_candidates, normalize_relation_edge
    from teacher.graphcodebert_encoder import GraphCodeBERTEncoder
except ModuleNotFoundError:
    from module3.schemas import EvidenceSpan, RelationCandidate, RelationEdgeRecord, RelationOperation
    from module3.semantic_classifiers import PairSemanticClassifier
    from module3.semantic_taxonomy import control_context_from_edge, default_relation_candidates, normalize_relation_edge
    from module3.teacher.graphcodebert_encoder import GraphCodeBERTEncoder


def _snippet(file_path: str, line_no: int, file_content_cache: dict[str, list[str]]) -> str:
    if not file_path or file_path not in file_content_cache:
        return ""
    lines = file_content_cache[file_path]
    idx = max(0, line_no - 1)
    start = max(0, idx - 2)
    end = min(len(lines), idx + 3)
    return "\n".join(lines[start:end]).strip()


def _symbol_context_text(member: dict[str, Any], role: str, file_content_cache: dict[str, list[str]]) -> str:
    snippet = _snippet(str(member.get("file") or ""), int(member.get("line") or 0), file_content_cache)
    usage = member.get("usage_facts") or []
    return "\n".join(
        [
            f"symbol={member.get('symbol') or ''}",
            f"file={member.get('file') or ''}",
            f"line={member.get('line') or ''}",
            f"lineage={member.get('lineage') or ''}",
            f"role={role}",
            "usage=" + ",".join(str(item.get("context") or "") for item in usage[:6]),
            "snippet=" + snippet.replace("\r", " ").replace("\n", " "),
        ]
    )


def _pair_similarity(
    teacher: GraphCodeBERTEncoder | None,
    src_member: dict[str, Any],
    dst_member: dict[str, Any] | None,
    src_role: str,
    dst_role: str,
    file_content_cache: dict[str, list[str]],
) -> dict[str, Any]:
    if teacher is None or not teacher.status().available:
        return {
            "graphcodebert_pair_used": False,
            "embedding_pair_ref": None,
            "pair_similarity": None,
            "teacher_confidence": None,
        }
    src_text = _symbol_context_text(src_member, src_role, file_content_cache)
    dst_text = _symbol_context_text(dst_member or src_member, dst_role, file_content_cache)
    similarity = teacher.cosine_similarity(src_text, dst_text)
    return {
        "graphcodebert_pair_used": bool(similarity.get("available")),
        "embedding_pair_ref": f"{similarity.get('left_embedding_ref')}::{similarity.get('right_embedding_ref')}",
        "pair_similarity": similarity.get("score"),
        "teacher_confidence": None,
    }

def _relation_candidates(relation: str) -> list[RelationCandidate]:
    rows = default_relation_candidates(relation)
    return [RelationCandidate(label, score) for label, score in rows]


def _role_rank(role: str) -> int:
    ranking = {
        "threshold_or_bound": 5,
        "config_parameter": 4,
        "runtime_state": 3,
        "guard_input": 3,
        "identifier_or_key": 2,
        "derived_value": 1,
        "function_output": 1,
        "helper_symbol": 0,
        "unknown": 0,
    }
    return ranking.get(role, 0)


def _fallback_relation_from_roles(
    src_role: str,
    dst_role: str,
) -> tuple[str, str, str, str | None]:
    if src_role == "threshold_or_bound" and dst_role in {"runtime_state", "guard_input", "config_parameter"}:
        return "compared_with", "compared_ge", "guard_check", ">="
    if src_role == "config_parameter" and dst_role in {"runtime_state", "guard_input"}:
        return "configured_by", "assigned_copy", "config_lineage", None
    if src_role in {"config_parameter", "runtime_state", "guard_input"} and dst_role in {"derived_value", "function_output"}:
        return "derived_from", "assigned_copy", "assignment_chain", None
    if src_role == "threshold_or_bound" and dst_role in {"derived_value", "function_output"}:
        return "derived_from", "assigned_copy", "assignment_chain", None
    if src_role == "identifier_or_key" and dst_role == "runtime_state":
        return "field_of", "state_read", "field_access_chain", None
    return "derived_from", "assigned_copy", "assignment_chain", None


def _is_fallback_record(operation_kind: str, evidence: list[EvidenceSpan]) -> bool:
    if operation_kind == "group_fallback":
        return True
    return any("group-level fallback relation" in str(span.why or "") for span in evidence)


def _evidence_kind_for_record(record: RelationEdgeRecord) -> str:
    if _is_fallback_record(record.operation.expression_kind, record.evidence):
        return "group_fallback"
    source = str(record.structural_features.get("evidence_source") or "")
    if source in {"structural_graph", "structural_projection", "proof_unit"}:
        return "explicit"
    return "function_cooccurrence" if source else "implicit"


def _proof_unit_to_raw_edges(
    pu: dict,
    group: dict,
    symbol_to_canonical: dict[str, str],
) -> list[dict]:
    results = []
    syms = pu.get("symbols", [])
    if len(syms) < 2:
        return results
    unit_type = str(pu.get("unit_type") or "")
    type_to_relation = {
        "comparison": "compared_with",
        "assignment": "assigned_to",
        "state_access": "state_write" if any(s.get("role_hint") == "runtime_state" for s in syms) else "state_read",
        "call_return": "passed_to",
        "field_member": "field_of",
    }
    relation = type_to_relation.get(unit_type, "derived_from")
    src_sym = syms[0]
    dst_sym = syms[1]
    src_id = str(src_sym.get("symbol_id") or "")
    dst_id = str(dst_sym.get("symbol_id") or "")
    group_names = {str(s.get("symbol") or ""): s for s in group.get("symbols", [])}
    src_name = src_id.split("::")[-1] if "::" in src_id else src_id
    dst_name = dst_id.split("::")[-1] if "::" in dst_id else dst_id
    # Skip self-referencing edges
    if src_name == dst_name or src_id == dst_id:
        return results
    if src_name not in group_names and dst_name not in group_names:
        return results
    # Orient so the in-group symbol is always 'from' (src_member must be found)
    if src_name not in group_names and dst_name in group_names:
        src_sym, dst_sym = dst_sym, src_sym
        src_name, dst_name = dst_name, src_name
    # When dst is outside the group, mark as "state" so the main loop allows
    # an external target (proof-unit evidence is still valid for the src symbol)
    dst_in_group = dst_name in group_names
    results.append({
        "from": src_name,
        "from_entity_type": "symbol",
        "source_role": src_sym.get("role_hint", ""),
        "to": dst_name,
        "to_entity_type": "symbol" if dst_in_group else "state",
        "target_role": dst_sym.get("role_hint", ""),
        "relation": relation,
        "via_function": pu.get("function", ""),
        "file": pu.get("file", ""),
        "line": pu.get("line_start", 0),
        "snippet": pu.get("snippet", ""),
        "operator": pu.get("operator"),
        "evidence": {
            "operations": [pu.get("operator")] if pu.get("operator") else [],
            "function_role": "",
            "source": "proof_unit",
        },
        "_proof_unit_id": pu.get("proof_unit_id"),
        "_evidence_strength": pu.get("evidence_strength"),
    })
    return results


def build_relation_records(
    groups: list[dict[str, Any]],
    symbol_to_canonical: dict[str, str],
    canonical_index: dict[str, dict[str, Any]],
    role_by_symbol: dict[str, str],
    teacher_backend: str,
    teacher: GraphCodeBERTEncoder | None = None,
    file_content_cache: dict[str, list[str]] | None = None,
    classifier: PairSemanticClassifier | None = None,
    proof_unit_index: dict[str, list[dict]] | None = None,
) -> list[RelationEdgeRecord]:
    records: list[RelationEdgeRecord] = []
    counter = itertools.count(1)
    seen: set[tuple[str, str, str, str]] = set()
    file_content_cache = file_content_cache or {}

    for group in groups:
        function_index = group.get("function_index", {})
        group_edges_before = len(records)
        raw_edges: list[dict[str, Any]] = []
        group_symbol_names = {str(sym.get("symbol") or "") for sym in group.get("symbols", []) if sym.get("symbol")}
        for edge in group.get("structural_edges", []):
            target_symbol = str(edge.get("target_symbol") or "")
            raw_edges.append({
                "from": edge.get("source_symbol"),
                "from_entity_type": "symbol",
                "source_role": "",
                "to": target_symbol,
                "to_entity_type": "state" if target_symbol in group_symbol_names else str(edge.get("target_kind") or "symbol"),
                "target_role": "",
                "relation": edge.get("edge_type"),
                "via_function": edge.get("function"),
                "file": edge.get("file"),
                "line": edge.get("line"),
                "snippet": edge.get("snippet"),
                "evidence": {
                    "operations": [str(edge.get("operator"))] if edge.get("operator") else [],
                    "function_role": "",
                    "source": "structural_graph",
                },
            })
        raw_edges.extend(group.get("process_edges", []))

        # Inject proof-unit-backed edges before processing
        if proof_unit_index:
            group_symbol_ids = set()
            for sym in group.get("symbols", []):
                sid = str(sym.get("symbol_id") or "")
                can_id = symbol_to_canonical.get(sid)
                if can_id:
                    group_symbol_ids.add(can_id)
            for can_id in group_symbol_ids:
                for pu in (proof_unit_index.get(can_id) or []):
                    pu_edges = _proof_unit_to_raw_edges(pu, group, symbol_to_canonical)
                    raw_edges.extend(pu_edges)

        for raw_edge in raw_edges:
            src_name = str(raw_edge.get("from") or "")
            dst_name = str(raw_edge.get("to") or "")
            src_member = next((sym for sym in group.get("symbols", []) if str(sym.get("symbol")) == src_name), None)
            dst_member = next((sym for sym in group.get("symbols", []) if str(sym.get("symbol")) == dst_name), None)
            if src_member is None:
                continue
            if dst_member is None and str(raw_edge.get("to_entity_type") or "") != "state":
                continue
            src_key = str(src_member.get("symbol_id") or src_name)
            dst_key = str(dst_member.get("symbol_id") or dst_name) if dst_member is not None else dst_name
            src_symbol = symbol_to_canonical.get(src_key)
            dst_symbol = symbol_to_canonical.get(dst_key)
            if not src_symbol:
                continue
            if not dst_symbol:
                dst_symbol = next(
                    (cid for cid, payload in canonical_index.items() if payload["record"].canonical_name == dst_name),
                    None,
                )
            if not dst_symbol or src_symbol == dst_symbol:
                continue
            src_role = role_by_symbol.get(src_symbol, "unknown")
            dst_role = role_by_symbol.get(dst_symbol, "unknown")
            relation, operation_type, path_type, operator = normalize_relation_edge(raw_edge, src_role, dst_role)
            edge_key = (src_symbol, dst_symbol, relation, str(raw_edge.get("via_function") or ""))
            if edge_key in seen:
                continue
            seen.add(edge_key)
            edge_id = f"edge_{next(counter):06d}"
            fn_name = str(raw_edge.get("via_function") or "")
            fn_entity = function_index.get(fn_name, {})
            candidates = _relation_candidates(relation)
            confidence = round(max(candidate.score for candidate in candidates), 4)
            teacher_signals = _pair_similarity(teacher, src_member, dst_member, src_role, dst_role, file_content_cache)
            prediction = classifier.predict(src_member, dst_member, src_role, dst_role, raw_edge) if classifier is not None else None
            if prediction is not None:
                rel_pred = prediction.get("relation")
                op_pred = prediction.get("operation")
                ctrl_pred = prediction.get("control")
                if rel_pred is not None:
                    fused: dict[str, float] = {candidate.label: candidate.score * 0.4 for candidate in candidates}
                    for label, score in rel_pred.candidates:
                        fused[label] = fused.get(label, 0.0) + (score * 0.6)
                    ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:3]
                    relation = ordered[0][0]
                    confidence = max(confidence, round(ordered[0][1], 4))
                    candidates = [RelationCandidate(label, round(score, 6)) for label, score in ordered]
                if op_pred is not None:
                    operation_type = op_pred.label
            if teacher_signals.get("pair_similarity") is not None:
                similarity = float(teacher_signals["pair_similarity"])
                if similarity >= 0.88:
                    confidence = min(0.98, round(confidence + 0.08, 4))
                elif similarity <= 0.35:
                    confidence = max(0.4, round(confidence - 0.08, 4))
            src_line = int(raw_edge.get("line") or src_member.get("line") or 0)
            evidence = [
                EvidenceSpan(
                    file=str(raw_edge.get("file") or src_member.get("file") or ""),
                    start_line=src_line,
                    end_line=src_line,
                    snippet_id=f"snip_{next(counter):06d}",
                    why=f"{src_name} -> {relation} -> {dst_name or fn_name}",
                )
            ]
            if raw_edge.get("snippet"):
                evidence.append(
                    EvidenceSpan(
                        file=str(raw_edge.get("file") or src_member.get("file") or ""),
                        start_line=src_line,
                        end_line=src_line,
                        why=f"structural context: {raw_edge.get('via_function') or ''}",
                        snippet_id=None,
                    )
                )
            elif fn_entity.get("snippet"):
                evidence.append(
                    EvidenceSpan(
                        file=str(raw_edge.get("file") or src_member.get("file") or ""),
                        start_line=src_line,
                        end_line=src_line,
                        why=f"function context: {fn_name}",
                        snippet_id=None,
                    )
                )
            records.append(
                RelationEdgeRecord(
                    edge_id=edge_id,
                    src_symbol=src_symbol,
                    dst_symbol=dst_symbol,
                    relation=relation,
                    relation_candidates=candidates,
                    direction="src_to_dst",
                    operation=RelationOperation(
                        type=operation_type,
                        expression_kind="binary_comparison" if operation_type.startswith("compared_") else "operation",
                        operator=operator,
                    ),
                    path_type=path_type,
                    control_context={
                        **control_context_from_edge(raw_edge, relation),
                        **(
                            {"branch_role": prediction["control"].label}
                            if prediction is not None and prediction.get("control") is not None
                            else {}
                        ),
                    },
                    scope_context={
                        "file": str(raw_edge.get("file") or src_member.get("file") or ""),
                        "function": fn_name,
                        "scope_path": [fn_name] if fn_name else canonical_index[src_symbol]["record"].decl.scope_path,
                    },
                    structural_features={
                        "same_file": src_member.get("file") == (dst_member or {}).get("file"),
                        "same_function": bool(fn_name),
                        "same_assignment_chain": path_type == "assignment_chain",
                        "same_call_chain": path_type == "call_chain",
                        "graph_hops": 1 if src_symbol == dst_symbol else 2,
                        "graphcodebert_pair_similarity": teacher_signals.get("pair_similarity"),
                        "evidence_source": raw_edge.get("evidence", {}).get("source"),
                    },
                    evidence=evidence,
                    teacher_signals={**teacher_signals, "teacher_confidence": confidence},
                    final_confidence=confidence,
                    needs_review=confidence < 0.6 or relation == "unknown",
                )
            )
        group_has_proof_units = bool(proof_unit_index) and any(
            proof_unit_index.get(symbol_to_canonical.get(str(sym.get("symbol_id") or ""), ""), [])
            for sym in group.get("symbols", [])
        )
        if len(records) == group_edges_before and not group_has_proof_units:
            symbols = group.get("symbols", [])
            for idx, src_member in enumerate(symbols):
                for dst_member in symbols[idx + 1 :]:
                    src_symbol = symbol_to_canonical.get(str(src_member.get("symbol_id") or src_member.get("symbol") or ""))
                    dst_symbol = symbol_to_canonical.get(str(dst_member.get("symbol_id") or dst_member.get("symbol") or ""))
                    if not src_symbol or not dst_symbol or src_symbol == dst_symbol:
                        continue
                    src_role = role_by_symbol.get(src_symbol, "unknown")
                    dst_role = role_by_symbol.get(dst_symbol, "unknown")
                    if _role_rank(dst_role) > _role_rank(src_role):
                        src_member, dst_member = dst_member, src_member
                        src_symbol, dst_symbol = dst_symbol, src_symbol
                        src_role, dst_role = dst_role, src_role
                    relation, operation_type, path_type, operator = _fallback_relation_from_roles(src_role, dst_role)
                    edge_key = (src_symbol, dst_symbol, relation, "group_fallback")
                    if edge_key in seen:
                        continue
                    seen.add(edge_key)
                    edge_id = f"edge_{next(counter):06d}"
                    candidates = _relation_candidates(relation)
                    confidence = round(min(0.56, max(candidate.score for candidate in candidates) - 0.24), 4)
                    teacher_signals = _pair_similarity(teacher, src_member, dst_member, src_role, dst_role, file_content_cache)
                    if teacher_signals.get("pair_similarity") is not None:
                        similarity = float(teacher_signals["pair_similarity"])
                        if similarity >= 0.92 and relation != "unknown":
                            confidence = min(0.59, round(confidence + 0.03, 4))
                        elif similarity <= 0.25:
                            confidence = max(0.3, round(confidence - 0.07, 4))
                    fallback_evidence = [
                        EvidenceSpan(
                            file=str(src_member.get("file") or ""),
                            start_line=int(src_member.get("line") or 0),
                            end_line=int(src_member.get("line") or 0),
                            snippet_id=f"snip_{next(counter):06d}",
                            why="group-level fallback relation",
                        ),
                        EvidenceSpan(
                            file=str(dst_member.get("file") or ""),
                            start_line=int(dst_member.get("line") or 0),
                            end_line=int(dst_member.get("line") or 0),
                            why="group-level fallback relation",
                        ),
                    ]
                    records.append(
                        RelationEdgeRecord(
                            edge_id=edge_id,
                            src_symbol=src_symbol,
                            dst_symbol=dst_symbol,
                            relation=relation,
                            relation_candidates=candidates,
                            direction="src_to_dst",
                            operation=RelationOperation(
                                type=operation_type,
                                expression_kind="group_fallback",
                                operator=operator,
                            ),
                            path_type=path_type,
                            control_context={
                                "inside_if": relation in {"compared_with", "bounded_by"},
                                "inside_loop": False,
                                "inside_match": False,
                                "branch_role": "precondition" if relation in {"compared_with", "bounded_by"} else "success_branch",
                            },
                            scope_context={
                                "file": str(src_member.get("file") or dst_member.get("file") or ""),
                                "function": "",
                                "scope_path": canonical_index[src_symbol]["record"].decl.scope_path,
                            },
                            structural_features={
                                "same_file": src_member.get("file") == dst_member.get("file"),
                                "same_function": False,
                                "same_assignment_chain": relation == "derived_from",
                                "same_call_chain": False,
                                "graph_hops": 1,
                                "graphcodebert_pair_similarity": teacher_signals.get("pair_similarity"),
                                "evidence_kind": "group_fallback",
                                "has_explicit_evidence": False,
                                "evidence_source": "group_fallback",
                            },
                            evidence=fallback_evidence,
                            teacher_signals={**teacher_signals, "teacher_confidence": confidence},
                            final_confidence=confidence,
                            needs_review=True,
                        )
                    )
        for record in records[group_edges_before:]:
            evidence_kind = _evidence_kind_for_record(record)
            if evidence_kind == "group_fallback":
                record.final_confidence = min(record.final_confidence, 0.59)
                record.needs_review = True
                record.structural_features["evidence_kind"] = "group_fallback"
                record.structural_features["has_explicit_evidence"] = False
            else:
                if evidence_kind != "explicit":
                    record.final_confidence = min(record.final_confidence, 0.68)
                    record.needs_review = True
                record.structural_features["evidence_kind"] = evidence_kind
                record.structural_features["has_explicit_evidence"] = evidence_kind == "explicit"
    return records
