from __future__ import annotations

from typing import Any


def normalize_relation_edge(edge: dict[str, Any], src_role: str, dst_role: str) -> tuple[str, str, str, str | None]:
    relation = str(edge.get("relation") or edge.get("type") or edge.get("edge_type") or "")
    evidence_ops = set(edge.get("evidence", {}).get("operations", []) or [])
    if relation in {"used_as_limit_for", "limits", "guards"}:
        return "bounded_by", "compared_ge", "guard_check", ">="
    if relation in {"used_as_threshold_for"}:
        return "bounded_by", "compared_ge", "guard_check", edge.get("operator") or ">="
    if relation in {"used_as_delay_for"}:
        return "configured_by", "assigned_copy", "config_lineage", None
    if relation in {"used_as_scale_for", "scales", "converts", "derived_from_const"}:
        return "derived_from", "assigned_mul", "assignment_chain", "*"
    if relation == "assigned_to":
        return "derived_from", "assigned_copy", "assignment_chain", edge.get("operator")
    if relation == "passed_to":
        return "passed_to", "function_call", "call_chain", None
    if relation == "returned_from":
        return "returned_from", "return_value", "call_chain", None
    if relation == "field_of":
        return "field_of", "state_read", "field_access_chain", None
    if relation == "state_read":
        return "reads_from", "state_read", "state_transition", None
    if relation == "state_write":
        return "writes_to", "state_write", "state_transition", None
    if relation == "compared_with":
        return ("bounded_by" if src_role in {"config_parameter", "threshold_or_bound"} else "compared_with"), "compared_ge", "guard_check", edge.get("operator") or ">="
    if relation in {"consulted_in", "queried_by", "reads"}:
        return "reads_from", "state_read", "call_chain", None
    if relation in {"updated_in", "writes", "initialized_in", "pruned_by"}:
        op = "state_write" if relation != "initialized_in" else "assigned_copy"
        return "writes_to", op, "state_transition", None
    if relation in {"emits", "event_emit", "emit_event"}:
        return "trigger_flow", "emit_event", "state_transition", None
    if "check" in evidence_ops or src_role == "threshold_or_bound":
        return "compared_with", "compared_ge", "guard_check", ">="
    if dst_role == "runtime_state":
        return "configured_by", "assigned_copy", "config_lineage", None
    return "unknown", "function_call", "call_chain", None


def control_context_from_edge(edge: dict[str, Any], relation: str) -> dict[str, Any]:
    fn_role = str(edge.get("evidence", {}).get("function_role") or "")
    via_function = str(edge.get("via_function") or "").lower()
    is_guard = (
        relation in {"bounded_by", "compared_with"}
        or "check" in via_function
        or any(token in via_function for token in ("validate", "ensure", "verify", "should"))
        or "guard" in fn_role
    )
    return {
        "inside_if": is_guard,
        "inside_loop": False,
        "inside_match": False,
        "branch_role": "precondition" if is_guard else ("update_phase" if "update" in fn_role else "success_branch"),
    }


def default_relation_candidates(relation: str) -> list[tuple[str, float]]:
    presets = {
        "bounded_by": [("bounded_by", 0.88), ("compared_with", 0.79), ("derived_from", 0.11)],
        "derived_from": [("derived_from", 0.83), ("configured_by", 0.35), ("passed_to", 0.22)],
        "writes_to": [("writes_to", 0.84), ("reads_from", 0.27), ("configured_by", 0.19)],
        "reads_from": [("reads_from", 0.8), ("passed_to", 0.29), ("unknown", 0.14)],
        "configured_by": [("configured_by", 0.78), ("derived_from", 0.42), ("passed_to", 0.17)],
        "compared_with": [("compared_with", 0.82), ("bounded_by", 0.71), ("unknown", 0.16)],
        "passed_to": [("passed_to", 0.78), ("reads_from", 0.24), ("unknown", 0.12)],
        "returned_from": [("returned_from", 0.78), ("derived_from", 0.31), ("unknown", 0.11)],
        "field_of": [("field_of", 0.76), ("reads_from", 0.22), ("unknown", 0.12)],
        "unknown": [("unknown", 0.45), ("derived_from", 0.21), ("configured_by", 0.18)],
    }
    return presets.get(relation, [(relation, 0.58), ("unknown", 0.39), ("compared_with", 0.16)])
