"""
module5/mechanism_analysis.py — Mechanism-level synthesis.

One record per mechanism (docs-linked AND code-only).
Generates working_principle via deterministic templates (LLaMA not required).
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Summary string builders
# ---------------------------------------------------------------------------

def build_doc_claim_summary(doc_claim: dict | None) -> str | None:
    if not doc_claim:
        return None
    text = doc_claim.get("evidence_text") or doc_claim.get("claim_text") or "Documented claim"
    val = doc_claim.get("doc_value")
    return f"{text} (doc_value: {val})" if val is not None else text


def build_parameter_summary(parameter_values: list[dict]) -> str | None:
    parts = [
        f"{p['symbol']}={p['code_value']}"
        for p in parameter_values
        if p.get("code_value") is not None and p.get("symbol")
    ]
    if not parts:
        return None
    n = len(parts)
    label = "scalar parameter" if n == 1 else "scalar parameters"
    return f"{n} {label}: " + ", ".join(parts[:3])


def build_runtime_state_summary(runtime_state_values: list[dict]) -> str | None:
    names = [r["symbol"] for r in runtime_state_values if r.get("symbol")]
    if not names:
        return None
    n = len(names)
    label = "runtime state" if n == 1 else "runtime states"
    return f"{n} {label}: " + ", ".join(names[:3])


def build_structural_summary(structural_summaries: list[dict]) -> str | None:
    names = [s["symbol"] for s in structural_summaries if s.get("symbol")]
    if not names:
        return None
    n = len(names)
    label = "structural element" if n == 1 else "structural elements"
    return f"{n} {label}: " + ", ".join(names[:3])


def build_semantic_summary(semantic_notes: list[dict]) -> str | None:
    names = [s["symbol"] for s in semantic_notes if s.get("symbol")]
    if not names:
        return None
    n = len(names)
    label = "semantic element" if n == 1 else "semantic elements"
    return f"{n} {label}: " + ", ".join(names[:3])


# ---------------------------------------------------------------------------
# working_principle — deterministic template (3-tier fallback)
# ---------------------------------------------------------------------------

_OPERATION_PHRASE: dict[str, str] = {
    "multiply": "multiplied into",
    "gate":     "used as a threshold for",
    "read":     "read into",
    "write":    "written into",
    "pass":     "passed into",
}


def build_working_principle(mechanism: dict) -> str:
    """
    Generate a working_principle string without LLaMA.

    Tier 1: data_flow edges (up to 3)
    Tier 2: call_graph top function
    Tier 3: bucket count fallback
    """
    edges = (mechanism.get("data_flow") or [])[:3]
    if edges:
        parts = []
        for e in edges:
            phrase = _OPERATION_PHRASE.get(e.get("operation", ""), e.get("operation", "uses"))
            parts.append(
                f"{e.get('from', '?')} is {phrase} "
                f"{e.get('to', '?')} in {e.get('in_function', '?')}"
            )
        return ". ".join(parts) + "."

    cg = mechanism.get("call_graph") or []
    if cg:
        fn = cg[0]
        uses = ", ".join(fn.get("uses", []))
        calls = ", ".join(fn.get("calls", []))
        return (
            f"{fn.get('function', '?')} uses {uses or '(unknown)'} "
            f"and calls {calls or '(none)'} as part of the mechanism flow."
        )

    n_p = len(mechanism.get("parameter_values", []))
    n_s = len(mechanism.get("runtime_state_values", []))
    n_st = len(mechanism.get("structural_summaries", []))
    return (
        f"This mechanism combines {n_p} parameter{'s' if n_p != 1 else ''}, "
        f"{n_s} runtime state{'s' if n_s != 1 else ''}, "
        f"and {n_st} structural element{'s' if n_st != 1 else ''}."
    )


# ---------------------------------------------------------------------------
# audit_flags
# ---------------------------------------------------------------------------

_AUDIT_FLAG_ENUM = frozenset({
    "undocumented_parameter", "runtime_state_only", "structural_only",
    "doc_code_mismatch", "rpc_unavailable", "code_only_mechanism",
    "semantic_only_mechanism",
})


def compute_audit_flags(mechanism: dict) -> list[str]:
    flags: list[str] = []

    if mechanism.get("claim_origin") == "code":
        flags.append("code_only_mechanism")

    param_vals = mechanism.get("parameter_values", [])
    linked_cids = mechanism.get("linked_claim_ids", [])

    if param_vals and not linked_cids:
        flags.append("undocumented_parameter")

    rs_vals = mechanism.get("runtime_state_values", [])
    struct_sums = mechanism.get("structural_summaries", [])
    sem_notes = mechanism.get("semantic_notes", [])

    if rs_vals and not param_vals and not struct_sums:
        flags.append("runtime_state_only")

    if struct_sums and not param_vals and not rs_vals:
        flags.append("structural_only")

    if sem_notes and not param_vals and not rs_vals:
        flags.append("semantic_only_mechanism")

    vs = mechanism.get("verification_summary", {})
    if vs.get("mismatched_claim_count", 0) > 0:
        flags.append("doc_code_mismatch")

    if mechanism.get("rpc_status") == "unavailable":
        flags.append("rpc_unavailable")

    return flags


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------

def build_mechanism_analysis(
    graph: dict,
    normalized: dict,
    claims_by_id: dict,
) -> dict:
    """
    Merge mechanism_graphs.jsonl + normalized.jsonl into one analysis record.
    """
    mech_id = graph["mechanism_id"]

    # Merge relevant fields
    merged = {
        **normalized,
        "mechanism_id":   mech_id,
        "mechanism_name": graph.get("mechanism_name"),
        "claim_origin":   graph.get("claim_origin", "code"),
        "linked_claim_ids": graph.get("linked_claim_ids", []),
        "doc_claim":      graph.get("doc_claim"),
        "data_flow":      graph.get("data_flow", []),
        "call_graph":     graph.get("call_graph", []),
        "graph_basis":    graph.get("graph_basis", {}),
    }

    audit_flags = compute_audit_flags(merged)
    working_principle = build_working_principle(merged)

    return {
        "mechanism_id":   mech_id,
        "mechanism_name": graph.get("mechanism_name"),
        "claim_origin":   graph.get("claim_origin", "code"),
        "linked_claim_ids": graph.get("linked_claim_ids", []),
        "doc_claim_summary":      build_doc_claim_summary(graph.get("doc_claim")),
        "parameter_summary":      build_parameter_summary(normalized.get("parameter_values", [])),
        "runtime_state_summary":  build_runtime_state_summary(normalized.get("runtime_state_values", [])),
        "structural_summary":     build_structural_summary(normalized.get("structural_summaries", [])),
        "semantic_summary":       build_semantic_summary(normalized.get("semantic_notes", [])),
        "working_principle":      working_principle,
        "verification_summary":   normalized.get("verification_summary", {}),
        "graph_basis":            graph.get("graph_basis", {}),
        "audit_flags":            audit_flags,
    }
