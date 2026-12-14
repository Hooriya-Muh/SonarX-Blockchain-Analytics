"""
Module 5 — Evidence Chain Assembly and Mechanism Report Generator (v4.0)

Inputs:
  workspace/{chain}/docs/{chain}_mechanism_summary.jsonl  (M3 — required)
  workspace/{chain}/docs/{chain}_mechanism_graphs.jsonl   (M3 — required)
  workspace/{chain}/docs/{chain}_all_claims.jsonl         (M1 — optional)
  workspace/{chain}/docs/{chain}_normalized.jsonl         (M4 — optional)

Outputs:
  workspace/{chain}/docs/{chain}_evidence_chain.jsonl
  workspace/{chain}/docs/{chain}_mechanism_analysis.jsonl
  workspace/{chain}/docs/{chain}_audit_report.jsonl
  workspace/{chain}/reports/{chain}_mechanisms.md

LLaMA is NOT required — all output is deterministic template-based.

Usage:
    python module5/pipeline.py --blockchain-name polkadot_quick
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULE5_DIR = ROOT / "module5"
WORKSPACE = ROOT / "workspace"

if str(MODULE5_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE5_DIR))

try:
    from .evidence_chain import build_evidence_chain
    from .mechanism_analysis import build_mechanism_analysis
    from .audit_report import build_audit_report
except ImportError:
    from evidence_chain import build_evidence_chain
    from mechanism_analysis import build_mechanism_analysis
    from audit_report import build_audit_report


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[pipeline] Written {len(records)} records -> {path}")


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    print(f"[pipeline] Written report -> {path}")


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load(chain_dir: Path, chain: str, suffix: str, required: bool = False) -> list[dict]:
    path = chain_dir / "docs" / f"{chain}_{suffix}.jsonl"
    if not path.exists():
        if required:
            print(f"[ERROR] Required file not found: {path}")
            sys.exit(1)
        return []
    records = _read_jsonl(path)
    print(f"[pipeline] Loaded {len(records)} records from {path.name}")
    return records


# ---------------------------------------------------------------------------
# Evidence chain enrichment from M3 mechanism_summary
# ---------------------------------------------------------------------------

def _build_enriched_evidence_chain(
    summaries: list[dict],
    graphs_by_id: dict[str, dict],
    claims_by_id: dict[str, dict],
    normalized_map: dict[str, dict],
) -> list[dict]:
    """
    Build an enriched evidence_chain.jsonl that combines:
      - M3 mechanism summaries (structural/semantic evidence)
      - M1 doc claims (text + doc values)
      - M4 on-chain evidence (if available)
    """
    records: list[dict] = []

    for summary in summaries:
        mech_id = summary.get("mechanism_id", "")
        title = summary.get("title", "")
        mech_type = summary.get("mechanism_type", "unknown")
        mech_pattern = summary.get("mechanism_pattern", "")
        symbols = summary.get("symbols", [])
        relations = summary.get("relations", [])
        evidence = summary.get("evidence", [])
        confidence = summary.get("final_confidence", 0.0)
        needs_review = summary.get("needs_review", False)
        rule_alignment = summary.get("rule_alignment", {})

        # Attach M1 doc claims
        linked_claim_ids = rule_alignment.get("linked_claim_ids", [])
        doc_claims = []
        for cid in linked_claim_ids:
            claim = claims_by_id.get(cid)
            if claim:
                doc_claims.append({
                    "claim_id": cid,
                    "rule_id": claim.get("rule_id"),
                    "claim_text": claim.get("claim_text") or claim.get("evidence_text", ""),
                    "doc_value": claim.get("doc_value"),
                    "doc_unit": claim.get("doc_unit"),
                })

        # Attach M4 on-chain evidence
        norm = normalized_map.get(mech_id, {})
        onchain_evidence: list[dict] = []
        rpc_status = norm.get("rpc_status", "skipped")
        for rs in norm.get("runtime_state_values", []):
            if rs.get("onchain_value") is not None:
                onchain_evidence.append({
                    "symbol": rs.get("symbol"),
                    "onchain_value": rs.get("onchain_value"),
                    "query_type": rs.get("query_type"),
                })

        # Compute coverage verdict
        has_doc = bool(doc_claims)
        has_code = bool(evidence)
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

        records.append({
            "mechanism_id": mech_id,
            "title": title,
            "mechanism_type": mech_type,
            "mechanism_pattern": mech_pattern,
            "summary": summary.get("summary", "") if isinstance(summary, dict) else "",
            "symbols": symbols,
            "relations": relations,
            "final_confidence": confidence,
            "needs_review": needs_review,
            # M1 evidence
            "doc_claims": doc_claims,
            "doc_claim_count": len(doc_claims),
            # M3 structural evidence
            "code_evidence": [
                {
                    "file": e.get("file", ""),
                    "start_line": e.get("start_line"),
                    "end_line": e.get("end_line"),
                    "why": e.get("why", ""),
                }
                for e in evidence
            ],
            "code_evidence_count": len(evidence),
            # M4 on-chain evidence
            "onchain_evidence": onchain_evidence,
            "onchain_evidence_count": len(onchain_evidence),
            "rpc_status": rpc_status,
            # Coverage
            "coverage": coverage,
        })

    return records


# ---------------------------------------------------------------------------
# Mechanism report — Markdown
# ---------------------------------------------------------------------------

_VERDICT_ICON = {
    "docs-code-onchain": "FULL",
    "docs-code":         "DOCS+CODE",
    "docs-onchain":      "DOCS+CHAIN",
    "code-only":         "CODE ONLY",
    "unknown":           "INCOMPLETE",
}

_MECH_TYPE_DESC = {
    "eligibility_guard":       "an eligibility guard that gates access or membership",
    "safety_invariant":        "a safety invariant enforced at genesis or during parameter updates",
    "config_to_runtime_effect": "a configuration value that governs runtime state",
    "era_data_lifecycle":      "a state-machine pruner that manages era data retention",
    "nomination_exposure_guard": "a threshold that limits nominator exposure accumulation",
    "trigger_flow":            "a trigger that causes downstream state changes or event emission",
    "state_update_after_guard": "a state update that follows successful guard evaluation",
    "derived_penalty_calculation": "a derived penalty computed from source values",
}


def _render_mechanism_md(ec_record: dict, index: int) -> str:
    mech_id = ec_record.get("mechanism_id", f"mech_{index:06d}")
    title = ec_record.get("title", "Unnamed Mechanism")
    mech_type = ec_record.get("mechanism_type", "unknown")
    mech_pattern = ec_record.get("mechanism_pattern", "")
    symbols = ec_record.get("symbols", [])
    relations = ec_record.get("relations", [])
    confidence = ec_record.get("final_confidence", 0.0)
    needs_review = ec_record.get("needs_review", False)
    doc_claims = ec_record.get("doc_claims", [])
    code_evidence = ec_record.get("code_evidence", [])
    onchain_evidence = ec_record.get("onchain_evidence", [])
    coverage = ec_record.get("coverage", "unknown")

    summary_text = ec_record.get("summary", "")
    type_desc = _MECH_TYPE_DESC.get(mech_type, mech_type)
    rel_str = " | ".join(r.get("relation", "?") for r in relations)
    sym_str = " → ".join(f"`{s.get('name','?')}` ({s.get('role','?')})" for s in symbols)
    verdict_icon = _VERDICT_ICON.get(coverage, coverage.upper())
    review_flag = " ⚠️" if needs_review else ""

    description = summary_text if summary_text else f"This mechanism represents {type_desc}."

    lines = [
        f"## {index}. {title}{review_flag}",
        "",
        f"**ID:** `{mech_id}` | **Type:** {mech_type} | **Pattern:** {mech_pattern}",
        f"**Coverage:** `{verdict_icon}` | **Confidence:** {confidence:.2f}",
        "",
        description,
        "",
    ]

    # Symbols
    lines += [
        "### Symbols",
        "",
        sym_str,
        "",
        f"**Relation:** {rel_str}",
        "",
    ]

    # M1 doc claims
    if doc_claims:
        lines += ["### Documentation Evidence (Module 1)", ""]
        for dc in doc_claims:
            claim_text = dc.get("claim_text", "")
            doc_value = dc.get("doc_value")
            rule_id = dc.get("rule_id", dc.get("claim_id", ""))
            val_str = f" *(doc value: {doc_value})*" if doc_value is not None else ""
            lines += [f"- **{rule_id}**: {claim_text}{val_str}", ""]
    else:
        lines += ["### Documentation Evidence (Module 1)", "", "_No linked documentation claims._", ""]

    # M3 code evidence — filter out low-quality truncated why strings
    good_evidence = [
        ev for ev in code_evidence
        if ev.get("why") and len(ev.get("why", "")) > 10
        and not ev.get("why", "").startswith("structural context: ")
    ]
    if good_evidence:
        lines += ["### Code Evidence (Module 3)", ""]
        for ev in good_evidence[:5]:
            file_str = ev.get("file", "?").replace("\\", "/")
            start = ev.get("start_line")
            end = ev.get("end_line")
            why = ev.get("why", "")
            loc = f"L{start}" if start else ""
            if end and end != start:
                loc = f"L{start}–{end}"
            lines += [f"- `{file_str}:{loc}` — {why}", ""]
        if len(code_evidence) > 5:
            lines += [f"- _(+{len(code_evidence)-5} total evidence spans)_", ""]
    elif code_evidence:
        # At least show file/line even if why is unhelpful
        ev = code_evidence[0]
        file_str = ev.get("file", "?").replace("\\", "/")
        start = ev.get("start_line")
        loc = f"L{start}" if start else ""
        lines += ["### Code Evidence (Module 3)", "", f"- `{file_str}:{loc}` _(+{len(code_evidence)-1} more)_", ""]
    else:
        lines += ["### Code Evidence (Module 3)", "", "_No structural code evidence._", ""]

    # M4 on-chain evidence
    if onchain_evidence:
        lines += ["### On-Chain Evidence (Module 4)", ""]
        for oe in onchain_evidence:
            lines += [f"- **{oe.get('symbol','?')}** = `{oe.get('onchain_value')}`", ""]
    else:
        rpc_status = ec_record.get("rpc_status", "skipped")
        lines += ["### On-Chain Evidence (Module 4)", "", f"_Not available (rpc_status: {rpc_status})_", ""]

    lines += ["---", ""]
    return "\n".join(lines)


def render_mechanisms_md(ec_records: list[dict], chain: str) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    total = len(ec_records)
    coverage_counts: dict[str, int] = {}
    for r in ec_records:
        c = r.get("coverage", "unknown")
        coverage_counts[c] = coverage_counts.get(c, 0) + 1

    type_counts: dict[str, int] = {}
    for r in ec_records:
        t = r.get("mechanism_type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1

    lines = [
        f"# {chain.replace('_',' ').title()} — Mechanism Report",
        "",
        f"_Generated: {now}_",
        "",
        f"**Total mechanisms:** {total}",
        "",
        "## Coverage Summary",
        "",
        "| Coverage | Count |",
        "|----------|-------|",
    ]
    for cov, cnt in sorted(coverage_counts.items()):
        icon = _VERDICT_ICON.get(cov, cov.upper())
        lines.append(f"| {icon} | {cnt} |")

    lines += [
        "",
        "## Mechanism Types",
        "",
        "| Type | Count |",
        "|------|-------|",
    ]
    for t, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
        lines.append(f"| {t} | {cnt} |")

    lines += ["", "---", "", "## Mechanisms", ""]

    for i, rec in enumerate(ec_records, 1):
        lines.append(_render_mechanism_md(rec, i))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(chain: str) -> None:
    chain_dir = WORKSPACE / chain
    print(f"\n{'='*60}")
    print(f"  Module 5 — Evidence Chain  |  chain: {chain}")
    print(f"{'='*60}\n")

    # Load M3 outputs
    summaries = _load(chain_dir, chain, "mechanism_summary", required=True)
    graphs = _load(chain_dir, chain, "mechanism_graphs", required=True)

    # Load M1 claims (optional)
    all_claims = _load(chain_dir, chain, "all_claims", required=False)
    if not all_claims:
        all_claims = _load(chain_dir, chain, "claims", required=False)

    # Load M4 normalized output (optional)
    normalized_list = _load(chain_dir, chain, "normalized", required=False)

    claims_by_id: dict[str, dict] = {
        c["claim_id"]: c for c in all_claims if c.get("claim_id")
    }
    normalized_map: dict[str, dict] = {
        r["mechanism_id"]: r for r in normalized_list if r.get("mechanism_id")
    }
    graphs_by_id: dict[str, dict] = {
        g["mechanism_id"]: g for g in graphs if g.get("mechanism_id")
    }

    print(f"[pipeline] claims: {len(claims_by_id)} | normalized: {len(normalized_map)} | graphs: {len(graphs_by_id)}")

    # Build enriched evidence chain from summaries
    print("[pipeline] Building evidence_chain.jsonl from mechanism_summary ...")
    ec_records = _build_enriched_evidence_chain(summaries, graphs_by_id, claims_by_id, normalized_map)

    # Build mechanism_analysis from mechanism_graphs (legacy compat)
    print("[pipeline] Building mechanism_analysis.jsonl ...")
    ma_records: list[dict] = []
    ma_map: dict[str, dict] = {}
    for graph in graphs:
        mech_id = graph["mechanism_id"]
        norm = normalized_map.get(mech_id, {})
        ma = build_mechanism_analysis(graph, norm, claims_by_id)
        ma_records.append(ma)
        ma_map[mech_id] = ma

    # Build audit report
    print("[pipeline] Building audit_report.jsonl ...")
    ar_records = build_audit_report(graphs, normalized_map, ma_map, chain)

    # Write JSONL outputs
    out_dir = chain_dir / "docs"
    _write_jsonl(out_dir / f"{chain}_evidence_chain.jsonl", ec_records)
    _write_jsonl(out_dir / f"{chain}_mechanism_analysis.jsonl", ma_records)
    _write_jsonl(out_dir / f"{chain}_audit_report.jsonl", ar_records)

    # Write human-readable Markdown report
    print("[pipeline] Generating Markdown mechanism report ...")
    md_content = render_mechanisms_md(ec_records, chain)
    reports_dir = chain_dir / "reports"
    _write_text(reports_dir / f"{chain}_mechanisms.md", md_content)

    # Summary
    review_count = sum(1 for r in ec_records if r.get("needs_review"))
    code_only = sum(1 for r in ec_records if r.get("coverage") == "code-only")
    docs_code = sum(1 for r in ec_records if "docs" in r.get("coverage", ""))
    print(f"\n[pipeline] Summary:")
    print(f"  mechanisms:    {len(summaries)}")
    print(f"  docs+code:     {docs_code}")
    print(f"  code-only:     {code_only}")
    print(f"  needs_review:  {review_count}")
    print(f"  m4_onchain:    {len(normalized_map)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 5 — Evidence Chain Assembly")
    parser.add_argument("--blockchain-name", required=True,
                        help="Chain name (e.g. polkadot_quick)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(args.blockchain_name)


if __name__ == "__main__":
    main()
