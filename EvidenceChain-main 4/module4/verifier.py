"""
module4/verifier.py — Multi-parameter claim verification.

ANY parameter_value within 1% of doc_value → "match".
All mismatched → "mismatch".
No comparable values → "not_comparable".
"""

from __future__ import annotations

_TOLERANCE = 0.01  # 1% relative error


def verify_claim_match(claim: dict, parameter_values: list[dict]) -> str:
    """
    Compare doc_value to all resolved parameter code_values.

    Returns "match" | "mismatch" | "not_comparable".
    """
    doc_str = claim.get("doc_value")
    if doc_str is None:
        return "not_comparable"
    try:
        doc_val = float(doc_str)
    except (ValueError, TypeError):
        return "not_comparable"

    code_vals = [
        p["code_value"] for p in parameter_values if p.get("code_value") is not None
    ]
    if not code_vals:
        return "not_comparable"

    for cv in code_vals:
        if abs(cv - doc_val) / (abs(doc_val) + 1e-10) <= _TOLERANCE:
            return "match"
    return "mismatch"


def build_verification_summary(
    linked_claim_ids: list[str],
    claims_by_id: dict,
    parameter_values: list[dict],
) -> dict:
    """
    Compute per-claim match results and overall verification status.

    Returns:
    {
      "status": "verified" | "partially_verified" | "not_comparable" | "unverified",
      "claim_matches": {claim_id: "match" | "mismatch" | "not_comparable"},
      "matched_claim_count": int,
      "mismatched_claim_count": int,
    }
    """
    claim_matches: dict[str, str] = {}
    for cid in linked_claim_ids:
        claim = claims_by_id.get(cid)
        if not claim:
            continue
        claim_matches[cid] = verify_claim_match(claim, parameter_values)

    matched = sum(1 for v in claim_matches.values() if v == "match")
    mismatched = sum(1 for v in claim_matches.values() if v == "mismatch")
    not_comparable = sum(1 for v in claim_matches.values() if v == "not_comparable")
    total = len(claim_matches)

    if total == 0:
        status = "not_comparable"
    elif matched == total:
        status = "verified"
    elif matched > 0:
        status = "partially_verified"
    elif mismatched > 0:
        status = "unverified"
    else:
        status = "not_comparable"

    return {
        "status": status,
        "claim_matches": claim_matches,
        "matched_claim_count": matched,
        "mismatched_claim_count": mismatched,
    }
