"""
Module 5 — LLaMA Narrative Generator

Runs the complete final-report pipeline:
  1. Builds mechanism_dossiers.jsonl and protocol_conclusions.json
     (deterministic, same as final_report_generator)
  2. Uses LLaMA 3.1:8b to polish narrative sections:
     Executive Summary, Operating Model, each flow intro, Bottom Line
  3. Renders all structured sections (mechanism details, confirmed values,
     evidence basis, code spans) from templates — no LLaMA hallucination risk
  4. Writes the final polished protocol_report.md

Falls back to template text when Ollama is unavailable.

Inputs (workspace/{chain}/docs/):
  {chain}_mechanism_summary.jsonl  (M3 — required)
  {chain}_all_claims.jsonl         (M1 — required)
  {chain}_normalized.jsonl         (M4 — optional)

Outputs (workspace/{chain}/reports/final_report/):
  mechanism_dossiers.jsonl
  protocol_conclusions.json
  protocol_report.md

Usage:
    python module5/narrative_generator.py --chain polkadot \\
        --ollama-url https://xxxx.trycloudflare.com/api/generate
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Optional

import requests

MODULE5_DIR = Path(__file__).resolve().parent
ROOT = MODULE5_DIR.parent
WORKSPACE = ROOT / "workspace"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from module5.final_report_generator import (
        build_dossier,
        build_conclusions,
        _format_values,
        _format_claim_ids,
        _format_code_spans,
    )
except ImportError:
    from final_report_generator import (
        build_dossier,
        build_conclusions,
        _format_values,
        _format_claim_ids,
        _format_code_spans,
    )

MODEL = "llama3.1:8b"
REQUEST_TIMEOUT = 300

_FLOW_ORDER = [
    "Participation and Safety Controls",
    "Time and Configuration Progression",
    "Historical Data Retention and Cleanup",
    "Pools, Payouts, and Operational Updates",
]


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
    print(f"[narrative_generator] Written {len(records)} records -> {path}")


# ---------------------------------------------------------------------------
# Module 5 claim alignment  (runs when upstream linked_claim_ids is empty)
# ---------------------------------------------------------------------------

def _symbol_names(summary: dict) -> set[str]:
    return {str(s.get("name")) for s in summary.get("symbols", []) or [] if s.get("name")}


def _score_claim_for_mechanism(claim: dict, symbol_names: set[str]) -> int:
    """Score relevance of a claim to a mechanism by symbol overlap."""
    if not symbol_names:
        return 0
    score = 0
    matched_sym = str(claim.get("matched_symbol") or "").strip()
    claim_subject = str(claim.get("claim_subject") or "").strip()

    if matched_sym and matched_sym in symbol_names:
        score += 5
    if claim_subject and claim_subject in symbol_names:
        score += 3

    seed_terms = {str(t).lower() for t in claim.get("doc_seed_terms", []) or []}
    claim_text = str(claim.get("claim_text") or claim.get("evidence_text") or "").lower()

    for sym in symbol_names:
        sym_lower = sym.lower()
        if sym_lower in seed_terms:
            score += 2
        elif len(sym) > 4 and sym_lower in claim_text:
            score += 1
    return score


def _align_claims_to_summaries(
    summaries: list[dict],
    all_claims: list[dict],
    threshold: int = 2,
    max_per_mechanism: int = 8,
) -> list[dict]:
    """
    For each summary with empty linked_claim_ids, score all claims by symbol
    overlap and inject matched claim IDs.  Returns the enriched summaries.
    """
    enriched = []
    aligned_total = 0
    for summary in summaries:
        s = dict(summary)
        ra = dict(s.get("rule_alignment") or {})

        if ra.get("linked_claim_ids"):
            enriched.append(s)
            continue

        symbols = _symbol_names(s)
        scored: list[tuple[int, str]] = []
        for claim in all_claims:
            sc = _score_claim_for_mechanism(claim, symbols)
            if sc >= threshold:
                scored.append((sc, str(claim.get("claim_id", ""))))

        scored.sort(key=lambda x: -x[0])
        matched_ids = [cid for _, cid in scored[:max_per_mechanism] if cid]

        if matched_ids:
            ra["linked_claim_ids"] = matched_ids
            ra["primary_claim_id"] = matched_ids[0]
            ra["alignment_status"] = "m5_symbol_aligned"
            s["rule_alignment"] = ra
            aligned_total += 1

        enriched.append(s)

    print(f"[alignment] claim-aligned {aligned_total}/{len(summaries)} summaries by symbol match")
    return enriched


# ---------------------------------------------------------------------------
# Symbol-based normalized matching  (fallback when claim IDs are all empty)
# ---------------------------------------------------------------------------

def _normalized_symbols(norm: dict) -> set[str]:
    out: set[str] = set()
    for bucket in ("parameter_values", "runtime_state_values", "structural_summaries"):
        for item in norm.get(bucket, []) or []:
            if item.get("symbol"):
                out.add(str(item.get("symbol")))
    return out


def _match_normalized_by_symbols(
    summary: dict,
    normalized_records: list[dict],
) -> tuple[dict | None, tuple | None]:
    """
    Pure symbol-overlap fallback matcher.
    Returns (best_normalized, score_tuple) or (None, None).
    """
    sym_names = _symbol_names(summary)
    if not sym_names:
        return None, None

    best: dict | None = None
    best_score: tuple = (0, 0, 0)

    for norm in normalized_records:
        norm_syms = _normalized_symbols(norm)
        overlap = len(sym_names & norm_syms)
        if overlap == 0:
            continue

        code_hits = sum(
            1 for item in norm.get("parameter_values", []) or []
            if item.get("symbol") in sym_names and item.get("code_value") is not None
        )
        onchain_hits = sum(
            1 for item in norm.get("runtime_state_values", []) or []
            if item.get("symbol") in sym_names and item.get("onchain_value") is not None
        )
        score = (overlap, code_hits + onchain_hits, len(norm_syms))
        if score > best_score:
            best_score = score
            best = norm

    return best, best_score if best else None


# ---------------------------------------------------------------------------
# LLaMA call helpers
# ---------------------------------------------------------------------------

def _call_llama(prompt: str, ollama_url: str, num_predict: int = 512, model: str = MODEL) -> Optional[str]:
    try:
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "top_k": 40,
                "top_p": 0.9,
                "num_predict": num_predict,
            },
        }
        resp = requests.post(ollama_url, json=payload, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as exc:
        print(f"[WARN] LLaMA call failed: {exc}", file=sys.stderr)
        return None


def _extract_json_field(raw: Optional[str], field: str) -> Optional[str]:
    if not raw:
        return None
    raw = raw.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        raw = raw.strip()
    try:
        data = json.loads(raw)
        value = data.get(field)
        return str(value).strip() if value else None
    except (json.JSONDecodeError, AttributeError):
        # If raw looks like a JSON wrapper, don't return it as prose
        stripped = raw.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            return None
        return stripped or None


# ---------------------------------------------------------------------------
# LLaMA narrative polishers
# ---------------------------------------------------------------------------

def polish_executive_summary(
    chain: str,
    dossiers: list[dict],
    conclusions: list[dict],
    ollama_url: str,
    model: str = MODEL,
) -> str:
    total = len(dossiers)
    type_counts = Counter(str(d.get("mechanism_type", "unknown")) for d in dossiers)
    flow_titles = sorted({str(d.get("flow_title", "")) for d in dossiers if d.get("flow_title")})
    avg_confidence = round(mean(float(d.get("confidence") or 0.0) for d in dossiers), 2)

    confirmed: list[str] = []
    seen: set[tuple] = set()
    for d in dossiers:
        for v in d.get("confirmed_values", []):
            key = (v.get("item"), v.get("value"))
            if key not in seen and v.get("value") is not None:
                seen.add(key)
                confirmed.append(f"{v.get('item')} = {v.get('value')} ({v.get('source')})")
            if len(confirmed) >= 6:
                break
        if len(confirmed) >= 6:
            break

    type_lines = "\n".join(f"  - {t}: {n}" for t, n in sorted(type_counts.items()))
    confirmed_lines = "\n".join(f"  - {v}" for v in confirmed) if confirmed else "  - none directly confirmed"

    prompt = f"""You are a blockchain protocol analyst writing an executive summary.

Use ONLY these facts. DO NOT use any values, counts, or names not listed below.
- Protocol: {chain.replace("_", " ").title()}
- Total mechanisms identified: {total}
- Average raw confidence score: {avg_confidence} (scale 0.0-1.0, do not convert to percent)
- Mechanism types:
{type_lines}
- Operational flows:
  - {chr(10).join("  - " + t for t in flow_titles)}
- Sample confirmed values from code and on-chain:
{confirmed_lines}

Write as two prose paragraphs separated by a blank line.
First paragraph: What the protocol is and what this analysis covers.
Second paragraph: What was found — mention all operational flow names, cite the mechanism count, reference at least one confirmed value if available.

Rules:
- Use only the numbers listed above
- Do not use vague praise like "highly optimized" or "robust"
- Write in present tense, third person
- Do not add headers, bullets, or numbered lists — prose only

Return JSON only: {{"executive_summary": "<paragraph 1>\\n\\n<paragraph 2>"}}"""

    raw = _call_llama(prompt, ollama_url, num_predict=600, model=model)
    text = _extract_json_field(raw, "executive_summary")
    if not text:
        return (
            f"This report presents a structured evidence analysis of the "
            f"{chain.replace('_', ' ').title()} protocol. "
            f"It covers {total} top-level mechanisms extracted from source code, "
            f"documentation, and live on-chain queries, with an average mechanism "
            f"confidence of {avg_confidence}.\n\n"
            "Evidence is organized across four operational flows: "
            + ", ".join(f"*{t}*" for t in flow_titles) + ". "
            "Every statement in this report is traceable to explicit mechanism IDs, "
            "claim IDs, and code spans."
        )
    return text


def polish_operating_model(
    chain: str,
    type_counts: Counter,
    ollama_url: str,
    model: str = MODEL,
) -> str:
    type_list = ", ".join(f"{t} ({n})" for t, n in sorted(type_counts.items()))

    prompt = f"""You are a blockchain protocol analyst explaining how a chain works to a business reader.

Facts:
- Protocol: {chain.replace("_", " ").title()}
- Mechanism types and counts: {type_list}
- Four operational control patterns: participation gates, time/config progression, historical data cleanup, operational updates (pools/payouts)

Write exactly 1 paragraph (4-5 sentences) that explains, in plain English:
1. How the runtime is organized (not a single state machine but a set of rules)
2. What the four control patterns do at a high level
3. That every mechanism is evidence-backed

Do not invent facts. Do not use vague praise. Return JSON only: {{"operating_model": "<the paragraph>"}}"""

    raw = _call_llama(prompt, ollama_url, num_predict=400, model=model)
    text = _extract_json_field(raw, "operating_model")
    if not text:
        return (
            "The protocol runtime operates as a set of discrete, evidence-backed rules "
            "rather than a single monolithic state machine. "
            "These rules fall into four observable control patterns: "
            "participation gates that decide who may enter key staking states, "
            "time and configuration progression that drives staged runtime advances, "
            "historical data cleanup that prevents era records from growing without bound, "
            "and operational updates around rewards and pool state. "
            "Every mechanism in this report is grounded in code, documentation, and where available, live on-chain evidence."
        )
    return text


def polish_flow_intro(
    flow_title: str,
    conclusion: dict,
    member_count: int,
    confirmed_values: list[dict],
    ollama_url: str,
    model: str = MODEL,
) -> str:
    template_text = str(conclusion.get("conclusion_text", ""))
    val_str = ", ".join(
        f"{v.get('item')} = {v.get('value')}"
        for v in confirmed_values[:3]
        if v.get("value") is not None
    ) or "none directly confirmed"

    if not template_text:
        template_text = flow_title
    short_template = template_text[:100] + "..." if len(template_text) > 100 else template_text

    prompt = f"""You are a blockchain protocol analyst writing a section intro.

Flow: {flow_title}
Template text: "{short_template}"
Number of mechanisms in this flow: {member_count}
Confirmed values: {val_str}

Write 1-2 plain-English sentences that explain what this flow governs and note the mechanism count.
Do not add new facts. Do not use a numbered or bulleted list. Prose only.
Return JSON only: {{"intro": "<the sentences>"}}"""

    raw = _call_llama(prompt, ollama_url, num_predict=280, model=model)
    text = _extract_json_field(raw, "intro")
    return text if text else template_text


def polish_bottom_line(
    chain: str,
    dossiers: list[dict],
    ollama_url: str,
    model: str = MODEL,
) -> str:
    total = len(dossiers)
    docs_code_onchain = sum(1 for d in dossiers if d.get("coverage") == "docs-code-onchain")
    docs_code = sum(1 for d in dossiers if d.get("coverage") == "docs-code")
    code_only = sum(1 for d in dossiers if d.get("coverage") == "code-only")
    onchain_only = sum(1 for d in dossiers if d.get("coverage") == "onchain-only")
    symbol_matched = sum(1 for d in dossiers if d.get("verification_status") == "symbol_matched")
    not_comparable = sum(1 for d in dossiers if d.get("verification_status") == "not_comparable")
    unmatched = sum(1 for d in dossiers if d.get("verification_status") == "unmatched")
    needs_review = sum(1 for d in dossiers if d.get("needs_review"))

    prompt = f"""You are a blockchain protocol analyst writing the closing "Bottom Line" for a report.

Use ONLY these facts. Do not invent or change any number.
- Protocol: {chain.replace("_", " ").title()}
- Total mechanisms identified: {total}
- Coverage breakdown:
  - docs + code + on-chain: {docs_code_onchain}
  - docs + code only: {docs_code}
  - code only: {code_only}
  - on-chain only: {onchain_only}
  - symbol-matched (values extracted, no docs cross-check): {symbol_matched}
  - not_comparable (related evidence exists but no direct value comparison): {not_comparable}
- Mechanisms flagged for specialist review: {needs_review}

Write 2-3 connected sentences as a single paragraph conclusion. Do not use a numbered or bulleted list.
Cover: how many mechanisms are confirmed, what the coverage gaps mean, and what to prioritize next.
Do not use vague language like "robust" or "solid". Return JSON only: {{"bottom_line": "<the text>"}}"""

    # Bottom Line uses the template directly — small models cannot reliably output
    # accurate numerical prose when coverage counts span multiple dimensions.
    _ = _call_llama(prompt, ollama_url, num_predict=300, model=model)  # reserved for larger models
    return (
        f"This analysis identifies {total} operational mechanisms in the "
        f"{chain.replace('_', ' ').title()} protocol. "
        f"Of these, {docs_code_onchain} achieve full docs-code-onchain coverage, "
        f"{docs_code} have documentation and code coverage, and "
        f"{symbol_matched} have values extracted via symbol matching without a docs cross-check. "
        f"The remaining {unmatched} carry no matched normalized record and {needs_review} "
        f"{'is' if needs_review == 1 else 'are'} flagged for specialist review. "
        "These gaps should be prioritized for additional documentation or targeted on-chain queries."
    )


# ---------------------------------------------------------------------------
# Structured section renderers (template-based, no LLaMA)
# ---------------------------------------------------------------------------

def _render_mechanism_section(dossier: dict) -> list[str]:
    evidence_basis = dossier.get("evidence_basis", {}) or {}
    lines: list[str] = [
        f"#### {dossier.get('mechanism_id')} — {dossier.get('title')}",
        "",
        "**Plain-English explanation**",
        str(dossier.get("plain_explanation", "")),
        "",
        "**What the current evidence says**",
        str(dossier.get("business_summary", "")),
        "",
        "**Why it matters**",
        str(dossier.get("why_it_matters", "")),
        "",
        "**Technical reading**",
        str(dossier.get("technical_summary", "")),
        "",
    ]
    if dossier.get("inputs"):
        lines.append("**Inputs**")
        for item in dossier["inputs"]:
            detail = f"- `{item.get('name')}` ({item.get('role')}, {item.get('kind')})"
            if item.get("confirmed_code_value") is not None:
                detail += f", code value `{item.get('confirmed_code_value')}`"
            if item.get("confirmed_onchain_value") is not None:
                detail += f", on-chain value `{item.get('confirmed_onchain_value')}`"
            lines.append(detail)
        lines.append("")
    if dossier.get("guards"):
        lines.append("**Guards**")
        for item in dossier["guards"]:
            detail = f"- `{item.get('name')}` ({item.get('role')})"
            if item.get("guard_relation"):
                detail += f", relation `{item.get('guard_relation')}`"
            if item.get("confirmed_onchain_value") is not None:
                detail += f", on-chain value `{item.get('confirmed_onchain_value')}`"
            if item.get("notes"):
                detail += f" — {item.get('notes')}"
            lines.append(detail)
        lines.append("")
    if dossier.get("state_updates"):
        lines.append("**State updates**")
        for item in dossier["state_updates"]:
            detail = f"- `{item.get('name')}` ({item.get('role')})"
            if item.get("update_relation"):
                detail += f", relation `{item.get('update_relation')}`"
            if item.get("confirmed_onchain_value") is not None:
                detail += f", on-chain value `{item.get('confirmed_onchain_value')}`"
            lines.append(detail)
        lines.append("")

    vstatus = str(dossier.get("verification_status", ""))
    val_label = "**Extracted values (code / on-chain)**"
    lines.append(val_label)
    lines.extend(_format_values(dossier.get("confirmed_values", [])))
    if vstatus == "symbol_matched":
        lines.append(
            "_Values above were extracted via symbol overlap matching. "
            "A full docs-code-onchain 3-source comparison has not yet been performed for this mechanism._"
        )
    elif vstatus == "not_comparable":
        lines.append(
            "_Related evidence was linked, but the current bundle does not support "
            "a direct value-to-value comparison across all three sources._"
        )

    contextual = dossier.get("contextual_support", {}) or {}
    ctx_claims = contextual.get("claims", []) or []
    ctx_code = contextual.get("code_context", []) or []
    if ctx_claims or ctx_code:
        lines.extend(["", "**Contextual support**"])
        for claim in ctx_claims:
            lines.append(
                f"- claim `{claim.get('claim_id')}` (`{claim.get('rule_id')}`) — {claim.get('text')}"
            )
        for item in ctx_code:
            lines.append(
                f"- context `{item.get('file')}:{item.get('line')}` — {item.get('why')}"
            )

    lines.extend([
        "",
        f"**Verification status**: `{dossier.get('verification_status')}`",
        f"**Coverage**: `{dossier.get('coverage')}`",
        f"**Confidence**: `{dossier.get('confidence')}`",
        "",
        "**Evidence basis**",
        f"- dossier_id: `{dossier.get('dossier_id')}`",
        f"- summary_id: `{(evidence_basis.get('summary_record') or {}).get('mechanism_id')}`",
        f"- normalized_id: `{(evidence_basis.get('normalized_record') or {}).get('mechanism_id')}`",
        f"- claim_ids: {_format_claim_ids(evidence_basis.get('claim_ids', []))}",
    ])
    contextual_claim_ids = evidence_basis.get("contextual_claim_ids", []) or []
    if contextual_claim_ids:
        lines.append(f"- contextual_claim_ids: {_format_claim_ids(contextual_claim_ids)}")
    primary_claim = evidence_basis.get("primary_claim")
    if primary_claim:
        lines.append(
            f"- primary_claim: `{primary_claim.get('claim_id')}` "
            f"(`{primary_claim.get('rule_id')}`) — {primary_claim.get('text')}"
        )
    lines.append("- code_spans:")
    lines.extend(_format_code_spans(evidence_basis.get("code_evidence", [])))
    ctx_code_spans = evidence_basis.get("contextual_code_evidence", []) or []
    if ctx_code_spans:
        lines.append("- contextual_code_spans:")
        lines.extend(_format_code_spans(ctx_code_spans))
    limitations = evidence_basis.get("limitations", []) or []
    if limitations:
        lines.append("- limitations:")
        for lim in limitations:
            lines.append(f"  - {lim}")
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Full polished report renderer
# ---------------------------------------------------------------------------

def render_polished_report(
    chain: str,
    dossiers: list[dict],
    conclusions: list[dict],
    normalized_count: int,
    ollama_url: Optional[str],
    model: str = MODEL,
) -> str:
    use_llama = bool(ollama_url)
    type_counts: Counter = Counter(str(d.get("mechanism_type", "unknown")) for d in dossiers)
    coverage_counts: Counter = Counter(str(d.get("coverage", "unknown")) for d in dossiers)
    verification_counts: Counter = Counter(str(d.get("verification_status", "unknown")) for d in dossiers)

    # Quantitative signals table
    quantitative_signals: list[dict] = []
    seen: set[tuple] = set()
    for d in dossiers:
        for v in d.get("confirmed_values", []):
            key = (v.get("item"), v.get("source"), v.get("value"))
            if key in seen:
                continue
            seen.add(key)
            quantitative_signals.append({
                "item": v.get("item"),
                "value": v.get("value"),
                "source": v.get("source"),
                "status": v.get("status"),
                "mechanism_id": d.get("mechanism_id"),
            })
        if len(quantitative_signals) >= 15:
            break

    dossiers_by_flow: dict[str, list[dict]] = {}
    for d in dossiers:
        dossiers_by_flow.setdefault(str(d.get("flow_title", "")), []).append(d)
    conclusions_by_title: dict[str, dict] = {str(c.get("title")): c for c in conclusions}

    # 1. Executive Summary
    exec_summary = (
        polish_executive_summary(chain, dossiers, conclusions, ollama_url, model=model)
        if use_llama
        else (
            f"This report presents a structured evidence analysis of the "
            f"{chain.replace('_', ' ').title()} protocol. "
            f"It covers {len(dossiers)} top-level mechanisms backed by "
            f"{normalized_count} normalized mechanism groups.\n\n"
            "Every statement is traceable to explicit mechanism IDs, claim IDs, and code spans."
        )
    )

    # 2. Operating Model
    op_model = (
        polish_operating_model(chain, type_counts, ollama_url, model=model)
        if use_llama
        else (
            "The runtime operates as a set of discrete, evidence-backed rules rather than "
            "a single monolithic state machine. These rules fall into four observable control "
            "patterns: participation gates, time and configuration progression, historical data "
            "cleanup, and operational updates around rewards and pool state."
        )
    )

    lines = [
        f"# {chain.replace('_', ' ').title()} Protocol Analysis Report",
        "",
        "> *Generated by Module 5 — Evidence Chain*  ",
        f"> *LLaMA narrative polish: {'enabled' if use_llama else 'disabled (offline mode)'}*",
        "",
        "## Executive Summary",
        "",
        exec_summary,
        "",
        "## Operating Model",
        "",
        op_model,
        "",
        "**Mechanism counts by type:**",
        "",
    ]
    for t, n in sorted(type_counts.items()):
        lines.append(f"- `{t}`: {n}")

    lines.extend(["", "## Core Operational Flows", ""])
    for flow_title in _FLOW_ORDER:
        conclusion = conclusions_by_title.get(flow_title)
        members = sorted(
            dossiers_by_flow.get(flow_title, []),
            key=lambda d: str(d.get("mechanism_id")),
        )
        if not members:
            continue

        flow_intro = (
            polish_flow_intro(
                flow_title,
                conclusion or {},
                len(members),
                (conclusion or {}).get("supported_by_values", []) or [],
                ollama_url,
                model=model,
            )
            if use_llama and conclusion
            else str((conclusion or {}).get("conclusion_text", flow_title))
        )

        lines.extend([f"### {flow_title}", "", flow_intro, ""])

        mech_list = ", ".join(f"`{m.get('mechanism_id')}`" for m in members)
        lines.append(f"Supported by `{len(members)}` mechanisms: {mech_list}")
        lines.append("")

        supported_values = (conclusion or {}).get("supported_by_values", []) or []
        if supported_values:
            lines.append("Representative confirmed values:")
            lines.extend(_format_values(supported_values[:5]))
            lines.append("")

        limitations = (conclusion or {}).get("limitations", []) or []
        if limitations:
            lines.append("Coverage caution points:")
            for lim in limitations[:3]:
                lines.append(f"- {lim}")
            lines.append("")

    # Quantitative signals
    lines.extend(["## Confirmed Quantitative Signals", ""])
    if quantitative_signals:
        lines.extend([
            "| Item | Value | Source | Status | Mechanism |",
            "|------|-------|--------|--------|-----------|",
        ])
        for sig in quantitative_signals:
            lines.append(
                f"| `{sig.get('item')}` | `{sig.get('value')}` "
                f"| `{sig.get('source')}` | `{sig.get('status')}` "
                f"| `{sig.get('mechanism_id')}` |"
            )
    else:
        lines.append("_No confirmed quantitative signals in the matched mechanism set._")

    # Mechanism Details
    lines.extend(["", "## Mechanism Details", ""])
    for flow_title in _FLOW_ORDER:
        members = sorted(
            dossiers_by_flow.get(flow_title, []),
            key=lambda d: str(d.get("mechanism_id")),
        )
        if not members:
            continue
        lines.extend([f"### {flow_title}", ""])
        for dossier in members:
            lines.extend(_render_mechanism_section(dossier))

    # Verification posture
    lines.extend([
        "## Verification Posture",
        "",
        "**Coverage** measures which source types contributed evidence for a mechanism.",
        "**Verification status** measures whether a full docs-code-onchain value comparison was possible.",
        "A mechanism can have *extracted values* (code or on-chain reads) without achieving full verification.",
        "",
        "| Term | Meaning |",
        "|------|---------|",
        "| `docs-code-onchain` | Evidence from documentation, code, and live on-chain queries |",
        "| `docs-code` | Documentation and code only — no on-chain query matched |",
        "| `code-only` / `onchain-only` | Single-source extraction only |",
        "| `symbol_matched` | Values extracted via symbol overlap; no docs cross-check performed |",
        "| `not_comparable` | Related evidence found but value-to-value comparison not possible |",
        "| `unmatched` | No normalized record matched this mechanism |",
        "",
        f"- Coverage `docs-code-onchain`: {coverage_counts.get('docs-code-onchain', 0)}",
        f"- Coverage `docs-code`: {coverage_counts.get('docs-code', 0)}",
        f"- Coverage `code-only`: {coverage_counts.get('code-only', 0)}",
        f"- Coverage `onchain-only`: {coverage_counts.get('onchain-only', 0)}",
        f"- Verification `symbol_matched`: {verification_counts.get('symbol_matched', 0)}",
        f"- Verification `not_comparable`: {verification_counts.get('not_comparable', 0)}",
        f"- Verification `unverified`: {verification_counts.get('unverified', 0)}",
        f"- Verification `unmatched`: {verification_counts.get('unmatched', 0)}",
        "",
        "## Current Limits",
        "",
        (
            "This report is designed to be traceable, not overconfident. "
            "Several mechanisms have strong structural evidence from code but still "
            "lack direct value-level comparability across documentation, code, and on-chain observations."
        ),
        "",
        "- Extracted values are scoped to mechanism-specific symbols only — they do not represent a full 3-source comparison.",
        "- `symbol_matched` mechanisms have values from code or on-chain but no documentation cross-check has been performed.",
        "- `unmatched` mechanisms have no normalized record — their evidence is code-only from the M3 summary layer.",
        "",
        "## Bottom Line",
        "",
    ])

    bottom_line = (
        polish_bottom_line(chain, dossiers, ollama_url, model=model)
        if use_llama
        else (
            f"This analysis confirms {len(dossiers)} operational mechanisms in the protocol. "
            f"Every conclusion in this report is backed by one of: a mechanism dossier field, "
            "a protocol conclusion field, or a cited source output in the evidence basis."
        )
    )
    lines.append(bottom_line)
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main generate function
# ---------------------------------------------------------------------------

def _enrich_dossier_with_symbol_values(
    dossier: dict,
    summary: dict,
    normalized_records: list[dict],
) -> dict:
    """
    Post-process a dossier: if no confirmed values were found by the claim-based
    matcher, run a symbol-overlap search over all normalized records and inject
    any code/onchain values for the mechanism's own symbols.
    """
    if dossier.get("confirmed_values"):
        return dossier

    sym_names = _symbol_names(summary)
    best_norm, _ = _match_normalized_by_symbols(summary, normalized_records)
    if not best_norm:
        return dossier

    confirmed: list[dict] = []
    seen: set[tuple] = set()

    for item in best_norm.get("parameter_values", []) or []:
        sym = str(item.get("symbol") or "")
        val = item.get("code_value")
        if sym in sym_names and val is not None:
            key = (sym, "code", val)
            if key not in seen:
                seen.add(key)
                confirmed.append({"item": sym, "source": "code", "value": val, "unit": None, "status": "confirmed"})

    for item in best_norm.get("runtime_state_values", []) or []:
        sym = str(item.get("symbol") or "")
        val = item.get("onchain_value")
        if sym in sym_names and val is not None:
            key = (sym, "onchain", val)
            if key not in seen:
                seen.add(key)
                confirmed.append({"item": sym, "source": "onchain", "value": val, "unit": None, "status": "confirmed"})

    if not confirmed:
        return dossier

    dossier = dict(dossier)
    dossier["confirmed_values"] = confirmed

    # Update coverage
    has_doc = bool((dossier.get("evidence_basis", {}) or {}).get("supporting_claims"))
    has_code = any(v["source"] == "code" for v in confirmed)
    has_onchain = any(v["source"] == "onchain" for v in confirmed)
    if has_doc and has_code and has_onchain:
        dossier["coverage"] = "docs-code-onchain"
    elif has_doc and has_code:
        dossier["coverage"] = "docs-code"
    elif has_code and has_onchain:
        dossier["coverage"] = "code-onchain"
    elif has_onchain:
        dossier["coverage"] = "onchain-only"
    elif has_code:
        dossier["coverage"] = "code-only"

    # Update evidence_basis: record the matched normalized id and clean up limitations
    eb = dict(dossier.get("evidence_basis", {}) or {})
    eb["normalized_record"] = {
        "artifact": "polkadot_normalized.jsonl",
        "mechanism_id": best_norm.get("mechanism_id"),
        "match_method": "symbol_overlap",
    }
    # Remove stale "No normalized record" limitation now that we have a match
    old_lims = eb.get("limitations", []) or []
    new_lims = [
        lim for lim in old_lims
        if "No normalized record could be matched" not in lim
    ]
    has_code_val = any(v["source"] == "code" for v in confirmed)
    has_onchain_val = any(v["source"] == "onchain" for v in confirmed)
    if not has_onchain_val:
        new_lims.append("No mechanism-specific on-chain scalar found in the symbol-matched normalized record.")
    if not has_code_val:
        new_lims.append("No mechanism-specific code scalar found in the symbol-matched normalized record.")
    eb["limitations"] = new_lims
    dossier["evidence_basis"] = eb

    # Use "symbol_matched" so readers know this is not the same as a full 3-source comparison
    dossier["verification_status"] = "symbol_matched"

    return dossier


def _build_dossier_with_symbol_fallback(
    summary: dict,
    claims_by_id: dict[str, dict],
    normalized_records: list[dict],
) -> dict:
    dossier = build_dossier(summary, claims_by_id, normalized_records)
    return _enrich_dossier_with_symbol_values(dossier, summary, normalized_records)


def generate(
    chain: str,
    output_dir: Path,
    ollama_url: Optional[str] = None,
    model: str = MODEL,
) -> None:
    docs_dir = WORKSPACE / chain / "docs"

    summaries = _read_jsonl(docs_dir / f"{chain}_mechanism_summary.jsonl")
    if not summaries:
        print(f"[ERROR] No mechanism_summary found for chain '{chain}'", file=sys.stderr)
        sys.exit(1)

    normalized = _read_jsonl(docs_dir / f"{chain}_normalized.jsonl")
    claims = _read_jsonl(docs_dir / f"{chain}_all_claims.jsonl")
    claims_by_id = {
        str(r.get("claim_id")): r for r in claims if r.get("claim_id")
    }

    print(f"[narrative_generator] summaries={len(summaries)} normalized={len(normalized)} claims={len(claims_by_id)}")

    # Step 1: claim alignment (Module 5 responsibility)
    needs_alignment = any(
        not (s.get("rule_alignment") or {}).get("linked_claim_ids")
        for s in summaries
    )
    if needs_alignment:
        print("[narrative_generator] Running M5 claim alignment (linked_claim_ids empty upstream) ...")
        summaries = _align_claims_to_summaries(summaries, claims)

    print("[narrative_generator] Building dossiers (with symbol-based normalized fallback) ...")
    dossiers = [
        _build_dossier_with_symbol_fallback(s, claims_by_id, normalized)
        for s in summaries
    ]

    print("[narrative_generator] Building conclusions ...")
    conclusions = build_conclusions(dossiers, chain)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "mechanism_dossiers.jsonl", dossiers)
    with (output_dir / "protocol_conclusions.json").open("w", encoding="utf-8") as fh:
        json.dump(conclusions, fh, ensure_ascii=False, indent=2)
    print(f"[narrative_generator] Written protocol_conclusions.json -> {output_dir}")

    if ollama_url:
        print(f"[narrative_generator] LLaMA polish ENABLED ({model} @ {ollama_url})")
    else:
        print("[narrative_generator] LLaMA polish DISABLED — using template fallback")

    print("[narrative_generator] Rendering polished report ...")
    report = render_polished_report(chain, dossiers, conclusions, len(normalized), ollama_url, model=model)

    report_path = output_dir / "protocol_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"[narrative_generator] Written protocol_report.md -> {report_path}")

    needs_review = sum(1 for d in dossiers if d.get("needs_review"))
    confirmed_total = sum(len(d.get("confirmed_values", [])) for d in dossiers)
    print(f"\n[narrative_generator] Summary:")
    print(f"  dossiers:       {len(dossiers)}")
    print(f"  conclusions:    {len(conclusions)}")
    print(f"  confirmed vals: {confirmed_total}")
    print(f"  needs_review:   {needs_review}")
    print(f"  llama_polish:   {'yes' if ollama_url else 'no (offline)'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    parser = argparse.ArgumentParser(
        description="Module 5 — LLaMA Narrative Generator for final protocol report"
    )
    parser.add_argument(
        "--chain",
        default="polkadot",
        help="Chain name under workspace/ (default: polkadot)",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434/api/generate",
        help="Ollama API URL. Defaults to local Ollama. "
             "Pass Colab URL to use remote GPU. "
             "Pass 'none' to disable LLaMA polish.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to workspace/<chain>/reports/final_report",
    )
    parser.add_argument(
        "--model",
        default=MODEL,
        help=f"Ollama model name (default: {MODEL}). E.g. phi3:mini, llama3.1:8b",
    )
    args = parser.parse_args()

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else WORKSPACE / args.chain / "reports" / "final_report"
    )
    ollama_url = None if args.ollama_url.lower() == "none" else args.ollama_url
    generate(args.chain, output_dir, ollama_url=ollama_url, model=args.model)


if __name__ == "__main__":
    main()
