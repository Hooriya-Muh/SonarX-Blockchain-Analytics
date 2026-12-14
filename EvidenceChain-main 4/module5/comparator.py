"""
Module 5 - Evidence-chain comparator

Produces source-combination verdicts instead of only numeric comparison labels.
The comparator answers two questions for each record:
  1. Which evidence sources are present? -> verdict
  2. Are the comparable values consistent? -> consistency / verified
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional


DOCS_ONLY = "docs-only"
CODE_ONLY = "code-only"
ONCHAIN_ONLY = "onchain-only"
DOCS_CODE = "docs-code"
DOCS_ONCHAIN = "docs-onchain"
CODE_ONCHAIN = "code-onchain"
DOCS_CODE_ONCHAIN = "docs-code-onchain"

CONSISTENCY_MATCH = "match"
CONSISTENCY_MISMATCH = "mismatch"
CONSISTENCY_NOT_COMPARABLE = "not_comparable"

REL_TOL = 1e-6
ABS_TOL = 1e-9


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def _docs_present(record: dict) -> bool:
    if "docs_present" in record:
        return bool(record["docs_present"])
    return not str(record.get("rule_id", "")).startswith("CODE_ONLY::")


def _code_present(record: dict) -> bool:
    if "code_present" in record:
        return bool(record["code_present"])
    return record.get("symbol") not in (None, "", "NOT_FOUND")


def _onchain_present(record: dict) -> bool:
    if "onchain_present" in record:
        return bool(record["onchain_present"])
    return record.get("onchain_value") is not None or record.get("onchain_raw") is not None


def _present_sources(record: dict) -> list[str]:
    sources: list[str] = []
    if _docs_present(record):
        sources.append("docs")
    if _code_present(record):
        sources.append("code")
    if _onchain_present(record):
        sources.append("onchain")
    return sources


def _verdict_from_sources(sources: list[str]) -> str:
    key = tuple(sources)
    mapping = {
        ("docs",): DOCS_ONLY,
        ("code",): CODE_ONLY,
        ("onchain",): ONCHAIN_ONLY,
        ("docs", "code"): DOCS_CODE,
        ("docs", "onchain"): DOCS_ONCHAIN,
        ("code", "onchain"): CODE_ONCHAIN,
        ("docs", "code", "onchain"): DOCS_CODE_ONCHAIN,
    }
    return mapping.get(key, DOCS_ONLY)


def _comparison_mode(record: dict) -> str:
    if record.get("claim_shape") == "runtime_state":
        return "not_comparable"
    mode = str(record.get("comparison_mode") or "").strip()
    if mode:
        return mode
    if any(record.get(field) is not None for field in ("doc_value", "code_value", "onchain_value")):
        return "scalar"
    return "semantic_only"


def _numeric_sources(record: dict, sources: list[str]) -> list[tuple[str, float]]:
    values = {
        "docs": record.get("doc_value"),
        "code": record.get("code_value"),
        "onchain": record.get("onchain_value"),
    }
    return [
        (source, float(values[source]))
        for source in sources
        if values[source] is not None
    ]


def classify(record: dict) -> tuple[str, str, list[str], bool, str]:
    sources = _present_sources(record)
    verdict = _verdict_from_sources(sources)
    comparison_mode = _comparison_mode(record)
    numeric_values = _numeric_sources(record, sources)

    if comparison_mode not in {"scalar", "boolean"} or len(numeric_values) < 2:
        consistency = CONSISTENCY_NOT_COMPARABLE
    else:
        anchor = numeric_values[0][1]
        consistency = (
            CONSISTENCY_MATCH
            if all(_close(anchor, value) for _, value in numeric_values[1:])
            else CONSISTENCY_MISMATCH
        )

    verified = (
        verdict == DOCS_CODE_ONCHAIN
        and consistency == CONSISTENCY_MATCH
        and len(numeric_values) == 3
    )
    reason = _build_reason(record, verdict, consistency, sources, numeric_values)
    return verdict, reason, sources, verified, consistency


def _build_reason(
    record: dict,
    verdict: str,
    consistency: str,
    sources: list[str],
    numeric_values: list[tuple[str, float]],
) -> str:
    source_text = ", ".join(sources) if sources else "none"
    claim_shape = record.get("claim_shape") or "unspecified claim"

    if verdict == DOCS_ONLY:
        return "Documentation claim exists, but no grounded code or on-chain evidence was found."
    if verdict == CODE_ONLY:
        return "Code evidence exists without documentation support or on-chain confirmation."
    if verdict == ONCHAIN_ONLY:
        return "On-chain evidence exists without supporting documentation or code grounding."

    base = f"Evidence sources present: {source_text}."

    if consistency == CONSISTENCY_NOT_COMPARABLE:
        if claim_shape == "runtime_state":
            return f"{base} This record represents runtime state, so direct value comparison is not appropriate."
        if len(numeric_values) < 2:
            return f"{base} The available evidence is structural or non-scalar, so direct comparison is not available."
        return f"{base} The claim uses comparison mode '{_comparison_mode(record)}', so direct scalar comparison is not applied."

    if consistency == CONSISTENCY_MATCH:
        values = ", ".join(f"{source}={value}" for source, value in numeric_values)
        return f"{base} Available comparable values agree ({values})."

    values = ", ".join(f"{source}={value}" for source, value in numeric_values)
    return f"{base} Comparable values diverge ({values}); review the grounding and live state."


def compare_record(record: dict) -> dict:
    verdict, reason, sources, verified, consistency = classify(record)
    return {
        **record,
        "verdict": verdict,
        "verdict_reason": reason,
        "sources_used": sources,
        "evidence_sources": sources,
        "verified": verified,
        "consistency": consistency,
    }


def run(input_path: Path, output_path: Path) -> dict:
    counts: dict[str, int] = {
        DOCS_ONLY: 0,
        CODE_ONLY: 0,
        ONCHAIN_ONLY: 0,
        DOCS_CODE: 0,
        DOCS_ONCHAIN: 0,
        CODE_ONCHAIN: 0,
        DOCS_CODE_ONCHAIN: 0,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open(encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for raw in fin:
            raw = raw.strip()
            if not raw:
                continue
            record = json.loads(raw)
            result = compare_record(record)
            counts[result["verdict"]] = counts.get(result["verdict"], 0) + 1
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")

    return counts
