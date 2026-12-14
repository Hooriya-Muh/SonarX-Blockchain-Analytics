"""
module5/evidence_chain.py — Claim-level projection.

One record per claim in linked_claim_ids.
Code-only mechanisms (no linked_claim_ids) are excluded here;
they appear only in audit_report.jsonl.
"""

from __future__ import annotations


def _compute_verdict(claim_id: str, normalized: dict) -> str:
    has_code = any(
        p.get("code_value") is not None
        for p in normalized.get("parameter_values", [])
    )
    has_onchain = (
        normalized.get("rpc_status") == "ok"
        and bool(normalized.get("runtime_state_values"))
        and any(
            r.get("onchain_value") is not None
            for r in normalized.get("runtime_state_values", [])
        )
    )
    if has_code and has_onchain:
        return "docs-code-onchain"
    if has_code:
        return "docs-code"
    if has_onchain:
        return "docs-onchain"
    return "docs-only"


def _best_code_evidence(normalized: dict) -> dict | None:
    """Pick the parameter with the highest resolution confidence."""
    params = [
        p for p in normalized.get("parameter_values", [])
        if p.get("code_value") is not None
    ]
    if not params:
        return None
    # Prefer lower resolution_depth (direct resolve > recursive)
    params.sort(key=lambda p: p.get("resolution_depth", 99))
    p = params[0]
    return {
        "symbol":    p.get("symbol"),
        "symbol_id": p.get("symbol_id"),
        "code_value": p.get("code_value"),
        "file":      p.get("file"),
        "line":      p.get("line"),
    }


def _best_onchain_evidence(normalized: dict) -> dict | None:
    states = [
        r for r in normalized.get("runtime_state_values", [])
        if r.get("onchain_value") is not None
    ]
    if not states:
        return None
    return {
        "symbol":       states[0].get("symbol"),
        "onchain_value": states[0].get("onchain_value"),
    }


def build_evidence_chain(
    graphs: list[dict],
    normalized_map: dict[str, dict],
    claims_by_id: dict,
) -> list[dict]:
    """
    Build evidence_chain.jsonl records.

    One record per docs-linked claim across all mechanisms.
    """
    records: list[dict] = []

    for graph in graphs:
        mech_id = graph["mechanism_id"]
        norm = normalized_map.get(mech_id, {})
        claim_matches = norm.get("verification_summary", {}).get("claim_matches", {})

        for cid in graph.get("linked_claim_ids", []):
            claim = claims_by_id.get(cid)
            if not claim:
                continue

            verdict = _compute_verdict(cid, norm)
            consistency = claim_matches.get(cid, "not_comparable")

            records.append({
                "claim_id":     cid,
                "mechanism_id": mech_id,
                "mechanism_name": graph.get("mechanism_name"),
                "rule_id":      claim.get("rule_id") or claim.get("mechanism_id"),
                "claim_text":   claim.get("claim_text") or claim.get("evidence_text", ""),
                "doc_value":    claim.get("doc_value"),
                "doc_unit":     claim.get("doc_unit"),
                "verdict":      verdict,
                "consistency":  consistency,
                "code_evidence":   _best_code_evidence(norm),
                "onchain_evidence": _best_onchain_evidence(norm),
                "audit_flags":  [],  # populated by audit_report.py
            })

    return records
