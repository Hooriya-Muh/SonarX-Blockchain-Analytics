from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT / "workspace"


def _read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _summary_claim_ids(summary: dict) -> set[str]:
    return {
        str(claim_id)
        for claim_id in (summary.get("rule_alignment") or {}).get("linked_claim_ids", []) or []
        if claim_id
    }


def _summary_symbols(summary: dict) -> set[str]:
    return {
        str(symbol.get("name"))
        for symbol in summary.get("symbols", []) or []
        if symbol.get("name")
    }


def _normalized_claim_ids(normalized: dict) -> set[str]:
    return {
        str(claim_id)
        for claim_id in normalized.get("linked_claim_ids", []) or []
        if claim_id
    }


def _normalized_symbols(normalized: dict) -> set[str]:
    out: set[str] = set()
    for bucket in ("parameter_values", "runtime_state_values", "structural_summaries"):
        for item in normalized.get(bucket, []) or []:
            symbol = item.get("symbol")
            if symbol:
                out.add(str(symbol))
    return out


def score_summary_to_normalized(summary: dict, normalized: dict) -> tuple[int, int, int, int, int, int] | None:
    summary_claims = _summary_claim_ids(summary)
    normalized_claims = _normalized_claim_ids(normalized)
    claim_overlap = len(summary_claims & normalized_claims)
    if claim_overlap == 0:
        return None

    summary_symbols = _summary_symbols(summary)
    normalized_symbols = _normalized_symbols(normalized)
    symbol_overlap = len(summary_symbols & normalized_symbols)
    exact_symbol_match = 1 if summary_symbols and summary_symbols == normalized_symbols else 0
    resolved_parameter_count = sum(
        1
        for item in normalized.get("parameter_values", []) or []
        if item.get("code_value") is not None
    )
    onchain_count = sum(
        1
        for item in normalized.get("runtime_state_values", []) or []
        if item.get("onchain_value") is not None
    )
    claim_delta = abs(len(summary_claims) - len(normalized_claims))
    return (
        symbol_overlap,
        claim_overlap,
        exact_symbol_match,
        resolved_parameter_count,
        onchain_count,
        -claim_delta,
    )


def match_summary_to_normalized(summary: dict, normalized_records: list[dict]) -> tuple[dict | None, tuple[int, int, int, int, int, int] | None]:
    best_record: dict | None = None
    best_score: tuple[int, int, int, int, int, int] | None = None
    for normalized in normalized_records:
        score = score_summary_to_normalized(summary, normalized)
        if score is None:
            continue
        if best_score is None or score > best_score:
            best_record = normalized
            best_score = score
    return best_record, best_score


def build_preview_record(summary: dict, claims_by_id: dict[str, dict], normalized_records: list[dict]) -> dict:
    normalized, score = match_summary_to_normalized(summary, normalized_records)
    normalized = normalized or {}
    verification = normalized.get("verification_summary", {}) or {}

    claim_ids = list((summary.get("rule_alignment") or {}).get("linked_claim_ids", []) or [])
    doc_claims: list[dict] = []
    for claim_id in claim_ids:
        claim = claims_by_id.get(str(claim_id))
        if not claim:
            continue
        doc_claims.append({
            "claim_id": claim_id,
            "rule_id": claim.get("rule_id"),
            "claim_text": claim.get("claim_text") or claim.get("evidence_text"),
            "doc_value": claim.get("doc_value"),
            "doc_unit": claim.get("doc_unit"),
        })

    resolved_parameters = [
        {
            "symbol": item.get("symbol"),
            "code_value": item.get("code_value"),
            "file": item.get("file"),
            "line": item.get("line"),
            "resolution_depth": item.get("resolution_depth"),
        }
        for item in normalized.get("parameter_values", []) or []
        if item.get("code_value") is not None
    ]

    onchain_evidence = [
        {
            "symbol": item.get("symbol"),
            "onchain_value": item.get("onchain_value"),
            "file": item.get("file"),
            "line": item.get("line"),
        }
        for item in normalized.get("runtime_state_values", []) or []
        if item.get("onchain_value") is not None
    ]

    has_doc = bool(doc_claims)
    has_code = bool(summary.get("evidence") or resolved_parameters)
    has_onchain = bool(onchain_evidence)
    if has_doc and has_code and has_onchain:
        coverage = "docs-code-onchain"
    elif has_doc and has_code:
        coverage = "docs-code"
    elif has_doc and has_onchain:
        coverage = "docs-onchain"
    elif has_code:
        coverage = "code-only"
    else:
        coverage = "unknown"

    return {
        "mechanism_id": summary.get("mechanism_id"),
        "title": summary.get("title"),
        "mechanism_type": summary.get("mechanism_type"),
        "mechanism_pattern": summary.get("mechanism_pattern"),
        "summary": summary.get("summary"),
        "symbols": summary.get("symbols", []),
        "relations": summary.get("relations", []),
        "doc_claims": doc_claims,
        "doc_claim_count": len(doc_claims),
        "code_evidence": [
            {
                "file": item.get("file"),
                "start_line": item.get("start_line"),
                "end_line": item.get("end_line"),
                "why": item.get("why"),
            }
            for item in summary.get("evidence", []) or []
        ],
        "code_evidence_count": len(summary.get("evidence", []) or []),
        "resolved_parameters": resolved_parameters,
        "resolved_parameter_count": len(resolved_parameters),
        "onchain_evidence": onchain_evidence,
        "onchain_evidence_count": len(onchain_evidence),
        "normalized_mechanism_id": normalized.get("mechanism_id"),
        "normalized_match_score": list(score) if score else None,
        "verification_status": verification.get("status", "not_available"),
        "matched_claim_count": verification.get("matched_claim_count", 0),
        "mismatched_claim_count": verification.get("mismatched_claim_count", 0),
        "rpc_status": normalized.get("rpc_status", "unmatched"),
        "coverage": coverage,
        "final_confidence": summary.get("final_confidence"),
        "needs_review": summary.get("needs_review", False),
    }


def render_markdown(record: dict) -> str:
    lines = [
        f"# {record.get('title', 'Mechanism Preview')}",
        "",
        f"- mechanism_id: `{record.get('mechanism_id')}`",
        f"- mechanism_type: `{record.get('mechanism_type')}`",
        f"- mechanism_pattern: `{record.get('mechanism_pattern')}`",
        f"- coverage: `{record.get('coverage')}`",
        f"- normalized_match: `{record.get('normalized_mechanism_id')}`",
        f"- verification_status: `{record.get('verification_status')}`",
        "",
        "## Summary",
        "",
        record.get("summary") or "_No summary_",
        "",
        "## Documentation Claims",
        "",
    ]
    if record.get("doc_claims"):
        for claim in record["doc_claims"][:5]:
            lines.append(f"- `{claim.get('rule_id')}`: {claim.get('claim_text')}")
    else:
        lines.append("- _None_")

    lines.extend(["", "## Code Evidence", ""])
    if record.get("code_evidence"):
        for evidence in record["code_evidence"][:5]:
            lines.append(
                f"- `{str(evidence.get('file', '?')).replace(chr(92), '/')}:L{evidence.get('start_line')}`: {evidence.get('why')}"
            )
    else:
        lines.append("- _None_")

    lines.extend(["", "## Resolved Parameters", ""])
    if record.get("resolved_parameters"):
        for item in record["resolved_parameters"][:5]:
            lines.append(f"- `{item.get('symbol')}` = `{item.get('code_value')}`")
    else:
        lines.append("- _None_")

    lines.extend(["", "## On-Chain Evidence", ""])
    if record.get("onchain_evidence"):
        for item in record["onchain_evidence"][:5]:
            lines.append(f"- `{item.get('symbol')}` = `{item.get('onchain_value')}`")
    else:
        lines.append("- _None_")

    return "\n".join(lines)


def load_inputs(chain: str) -> tuple[list[dict], dict[str, dict], list[dict]]:
    docs_dir = WORKSPACE / chain / "docs"
    summaries = _read_jsonl(docs_dir / f"{chain}_mechanism_summary.jsonl")
    claims = _read_jsonl(docs_dir / f"{chain}_all_claims.jsonl")
    normalized = _read_jsonl(docs_dir / f"{chain}_normalized.jsonl")
    claims_by_id = {
        str(record["claim_id"]): record
        for record in claims
        if record.get("claim_id")
    }
    return summaries, claims_by_id, normalized


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    parser = argparse.ArgumentParser(description="Preview one summary mechanism as a proposed Module 5 evidence-chain record.")
    parser.add_argument("--chain", default="polkadot", help="Chain name under workspace/")
    parser.add_argument("--mechanism-id", required=True, help="Summary mechanism_id, e.g. mech_000001")
    parser.add_argument("--format", choices=("json", "markdown", "both"), default="both")
    args = parser.parse_args()

    summaries, claims_by_id, normalized = load_inputs(args.chain)
    summary = next((item for item in summaries if item.get("mechanism_id") == args.mechanism_id), None)
    if summary is None:
        raise SystemExit(f"mechanism_id not found in {args.chain}_mechanism_summary.jsonl: {args.mechanism_id}")

    record = build_preview_record(summary, claims_by_id, normalized)

    if args.format in {"json", "both"}:
        print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.format in {"markdown", "both"}:
        if args.format == "both":
            print("\n" + "=" * 72 + "\n")
        print(render_markdown(record))


if __name__ == "__main__":
    main()
