"""
module5/audit_report.py — User-facing audit summary.

One record per mechanism (docs-linked AND code-only).
"""

from __future__ import annotations

try:
    from .mechanism_analysis import compute_audit_flags
except ImportError:
    from mechanism_analysis import compute_audit_flags


def build_audit_record(
    graph: dict,
    normalized: dict,
    mechanism_analysis: dict,
    chain: str,
) -> dict:
    """Build one audit_report.jsonl record."""
    mech_id = graph["mechanism_id"]
    linked_cids = graph.get("linked_claim_ids", [])
    claim_origin = graph.get("claim_origin", "code")

    param_vals = normalized.get("parameter_values", [])
    rs_vals = normalized.get("runtime_state_values", [])
    struct_sums = normalized.get("structural_summaries", [])
    sem_notes = normalized.get("semantic_notes", [])
    vs = normalized.get("verification_summary", {})
    audit_flags = mechanism_analysis.get("audit_flags", [])

    # Top-level consistency: worst-case across all claims
    claim_matches = vs.get("claim_matches", {})
    if any(v == "mismatch" for v in claim_matches.values()):
        consistency = "mismatch"
    elif any(v == "match" for v in claim_matches.values()):
        consistency = "match"
    else:
        consistency = "not_comparable"

    # verdict: for code-only mechanisms use "code-only"
    if claim_origin == "code":
        verdict = "code-only"
    else:
        has_code = any(p.get("code_value") is not None for p in param_vals)
        has_onchain = (
            normalized.get("rpc_status") == "ok"
            and any(r.get("onchain_value") is not None for r in rs_vals)
        )
        if has_code and has_onchain:
            verdict = "docs-code-onchain"
        elif has_code:
            verdict = "docs-code"
        elif has_onchain:
            verdict = "docs-onchain"
        else:
            verdict = "docs-only"

    review_required = bool(audit_flags) or consistency == "mismatch"

    return {
        "chain":          chain,
        "mechanism_id":   mech_id,
        "mechanism_name": graph.get("mechanism_name"),
        "claim_origin":   claim_origin,
        "verdict":        verdict,
        "consistency":    consistency,
        "working_principle": mechanism_analysis.get("working_principle"),
        "parameter_count":    len(param_vals),
        "runtime_state_count": len(rs_vals),
        "structural_count":   len(struct_sums),
        "semantic_count":     len(sem_notes),
        "doc_claims_count":   len(linked_cids),
        "rpc_status":     normalized.get("rpc_status", "skipped"),
        "audit_flags":    audit_flags,
        "review_required": review_required,
    }


def build_audit_report(
    graphs: list[dict],
    normalized_map: dict[str, dict],
    mechanism_analysis_map: dict[str, dict],
    chain: str,
) -> list[dict]:
    records: list[dict] = []
    for graph in graphs:
        mech_id = graph["mechanism_id"]
        norm = normalized_map.get(mech_id, {})
        ma = mechanism_analysis_map.get(mech_id, {})
        records.append(build_audit_record(graph, norm, ma, chain))
    return records
