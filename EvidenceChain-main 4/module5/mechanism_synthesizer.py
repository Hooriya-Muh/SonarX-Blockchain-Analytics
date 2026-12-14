from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _cluster_claims(claims: list[dict]) -> dict[str, dict]:
    clusters: dict[str, dict] = {}
    for claim in claims:
        mechanism_id = claim.get("mechanism_id") or claim.get("claim_id") or claim.get("rule_id")
        if mechanism_id not in clusters:
            clusters[mechanism_id] = {
                "mechanism_id": mechanism_id,
                "mechanism_name": claim.get("mechanism_name") or claim.get("rule_name") or mechanism_id,
                "mechanism_origin": claim.get("mechanism_origin") or claim.get("claim_origin", "docs"),
                "claims": [],
                "claim_ids": set(),
            }
        clusters[mechanism_id]["claims"].append(claim)
        clusters[mechanism_id]["claim_ids"].add(claim.get("claim_id"))
    return clusters


def synthesize_mechanisms(evidence_records: list[dict], claims: list[dict]) -> list[dict]:
    clusters = _cluster_claims(claims)
    by_claim_id: dict[str, list[dict]] = defaultdict(list)
    by_rule_id: dict[str, list[dict]] = defaultdict(list)
    for record in evidence_records:
        if record.get("claim_id"):
            by_claim_id[record["claim_id"]].append(record)
        by_rule_id[str(record.get("rule_id", ""))].append(record)

    results: list[dict] = []
    for cluster in clusters.values():
        evidence: list[dict] = []
        for claim in cluster["claims"]:
            claim_id = claim.get("claim_id")
            if claim_id:
                evidence.extend(by_claim_id.get(claim_id, []))
            evidence.extend(by_rule_id.get(str(claim.get("rule_id", "")), []))

        unique_symbols = sorted({
            rec.get("symbol")
            for rec in evidence
            if rec.get("symbol") not in (None, "", "NOT_FOUND")
        })
        parameter_evidence = sorted({
            rec.get("symbol")
            for rec in evidence
            if rec.get("claim_shape") in {"scalar_parameter", "scalar_value"}
        })
        state_evidence = sorted({
            rec.get("symbol")
            for rec in evidence
            if rec.get("claim_shape") == "runtime_state"
        })
        structural_evidence = sorted({
            rec.get("symbol")
            for rec in evidence
            if rec.get("claim_shape") in {"structural_presence", "structural_rule"}
        })
        semantic_evidence = sorted({
            rec.get("symbol")
            for rec in evidence
            if rec.get("claim_shape") in {"semantic_rule", "behavior_rule", "distribution_rule"}
        })
        graph_extended = sorted({
            rec.get("symbol")
            for rec in evidence
            if rec.get("claim_origin") == "code" and rec.get("structural_relevance") and rec.get("graph_hops") is not None
        })
        mechanism_scope = "extended" if graph_extended and cluster["mechanism_origin"] == "docs" else "grounded"
        onchain_verified = any(rec.get("onchain_present") for rec in evidence)
        summary = (
            f"{cluster['mechanism_name']} is a {cluster['mechanism_origin']}-origin mechanism with "
            f"{len(unique_symbols)} evidence symbols. "
            f"Parameters={len(parameter_evidence)}, state={len(state_evidence)}, "
            f"structural={len(structural_evidence)}, semantic={len(semantic_evidence)}."
        )
        if graph_extended:
            summary += f" Graph-confirmed extension evidence: {', '.join(graph_extended[:5])}."

        results.append({
            "mechanism_id": cluster["mechanism_id"],
            "mechanism_name": cluster["mechanism_name"],
            "mechanism_origin": cluster["mechanism_origin"],
            "mechanism_scope": mechanism_scope,
            "claims": sorted({
                claim.get("claim_text") or claim.get("rule_id")
                for claim in cluster["claims"]
            }),
            "evidence_symbols": unique_symbols,
            "parameter_evidence": parameter_evidence,
            "state_evidence": state_evidence,
            "structural_evidence": structural_evidence,
            "semantic_evidence": semantic_evidence,
            "graph_extended_evidence": graph_extended,
            "onchain_verified": onchain_verified,
            "analysis_summary": summary,
        })
    return sorted(results, key=lambda rec: (rec["mechanism_origin"], rec["mechanism_name"]))


def run(evidence_chain_path: Path, claims_path: Path, output_path: Path) -> int:
    evidence_records = _load_jsonl(evidence_chain_path)
    claims = _load_jsonl(claims_path)
    mechanisms = synthesize_mechanisms(evidence_records, claims)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for mechanism in mechanisms:
            handle.write(json.dumps(mechanism, ensure_ascii=False) + "\n")
    return len(mechanisms)
