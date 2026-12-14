"""
DQ-73 — M5-OBJ2: LLaMA Audit Narrative Generation

Reads evidence_chain.jsonl (produced by M5-OBJ1 comparator) and submits a
structured evidence bundle to LLaMA 3.1:8b via Ollama to generate a
plain-English audit finding per rule.

LLaMA is used ONLY for natural language generation — numeric reasoning and
verdict classification are handled deterministically by the comparator.

Expected input record schema (evidence_chain.jsonl)
----------------------------------------------------
{
  "rule_id":        str,
  "rule_name":      str,
  "rule_type":      str,
  "unit":           str,
  "doc_value":      float | null,
  "code_value":     float | null,
  "onchain_value":  float | null,
  "verdict":        str,           # from comparator
  "verdict_reason": str,           # from comparator
  -- optional, filled by later modules --
  "matched_symbol": str | null,    # code symbol matched (M3)
  "scale_log":      str | null,    # normalization trace (M4)
  "evidence_text":  str | null,    # doc quote (M1)
  "doc_ref":        object | null, # source citation (M1)
}

Output adds:
  "audit_narrative": str   — plain-English audit finding from LLaMA
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import requests

# ---------------------------------------------------------------------------
# Ollama configuration
# ---------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.1:8b"
REQUEST_TIMEOUT = 120  # seconds


# ---------------------------------------------------------------------------
# DQ-122 — Prompt template
# ---------------------------------------------------------------------------

def build_prompt(record: dict) -> str:
    """
    Build the evidence bundle prompt submitted to LLaMA.

    The prompt gives LLaMA all available evidence and asks it to write a
    concise, plain-English audit finding. It explicitly tells LLaMA NOT to
    re-derive the verdict — only to narrate it.
    """
    rule_id       = record.get("rule_id", "unknown")
    rule_name     = record.get("rule_name", "unknown")
    rule_type     = record.get("rule_type", "unknown")
    unit          = record.get("unit", "unknown")
    doc_value     = record.get("doc_value")
    code_value    = record.get("code_value")
    onchain_value = record.get("onchain_value")
    verdict       = record.get("verdict", "unknown")
    verdict_reason = record.get("verdict_reason", "")
    consistency   = record.get("consistency", "unknown")
    verified      = record.get("verified", False)
    matched_symbol = record.get("matched_symbol") or "N/A"
    scale_log      = record.get("scale_log") or "N/A"
    evidence_text  = record.get("evidence_text") or "N/A"

    def fmt(v) -> str:
        return str(v) if v is not None else "not found"

    return f"""You are a blockchain protocol auditor writing a technical audit report.

Below is a verified evidence bundle for one protocol rule. The verdict has already
been determined by a deterministic comparator — do NOT second-guess or re-derive it.
Your job is to write a concise plain-English audit finding (3–5 sentences) that:
  1. States what the rule governs and its expected value per the documentation.
  2. Describes what was found in the source code and on-chain.
  3. Explains what the verdict means for protocol compliance.
  4. Recommends a concrete remediation action if the verdict is not MATCH.

--- EVIDENCE BUNDLE ---
Rule ID:          {rule_id}
Rule Name:        {rule_name}
Rule Type:        {rule_type}
Unit:             {unit}
Doc Value:        {fmt(doc_value)} {unit}
Code Value:       {fmt(code_value)} {unit}
On-Chain Value:   {fmt(onchain_value)} {unit}
Matched Symbol:   {matched_symbol}
Normalization Log:{scale_log}
Doc Evidence:     {evidence_text}
Verdict:          {verdict}
Consistency:      {consistency}
Verified:         {verified}
Verdict Reason:   {verdict_reason}
--- END BUNDLE ---

Write only the audit finding paragraph. Do not include headings, bullet points,
or any text outside the paragraph itself.

Audit Finding:""".strip()


# ---------------------------------------------------------------------------
# DQ-123 — Ollama API call and response parsing
# ---------------------------------------------------------------------------

def call_ollama(prompt: str, model: str = MODEL, url: str = OLLAMA_URL) -> str:
    """
    Submit *prompt* to Ollama and return the plain-text response.

    Raises
    ------
    requests.exceptions.ConnectionError
        If Ollama is not running locally.
    requests.exceptions.HTTPError
        If Ollama returns a non-200 status.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,   # slight creativity, still mostly deterministic
            "top_k": 40,
            "top_p": 0.9,
            "num_predict": 256,   # ~3–5 sentences
        },
    }

    response = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json().get("response", "").strip()


def generate_narrative(record: dict, model: str = MODEL, url: str = OLLAMA_URL) -> str:
    """
    Build the prompt for *record*, call Ollama, and return the narrative text.
    """
    prompt = build_prompt(record)
    return call_ollama(prompt, model=model, url=url)


# ---------------------------------------------------------------------------
# Record-level entry point
# ---------------------------------------------------------------------------

def annotate_record(
    record: dict,
    model: str = MODEL,
    url: str = OLLAMA_URL,
) -> dict:
    """
    Accept a single evidence_chain.jsonl record, generate a narrative, and
    return the record augmented with 'audit_narrative'.
    On Ollama errors the field is set to null and a warning is printed.
    When url is None, skip Ollama entirely and return audit_narrative=null.
    """
    if not url:
        return {**record, "audit_narrative": None}

    try:
        narrative = generate_narrative(record, model=model, url=url)
    except Exception as exc:
        print(
            f"[WARN] rule {record.get('rule_id', '?')}: narrative generation failed — {exc}",
            file=sys.stderr,
        )
        narrative = None

    return {**record, "audit_narrative": narrative}


# ---------------------------------------------------------------------------
# File-level entry point
# ---------------------------------------------------------------------------

def run(
    input_path: Path,
    output_path: Path,
    model: str = MODEL,
    url: str = OLLAMA_URL,
) -> dict:
    """
    Process every record in *input_path* (evidence_chain.jsonl) and write
    annotated records to *output_path*.

    Returns a summary dict: {"success": int, "failed": int}
    """
    counts = {"success": 0, "failed": 0}
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open(encoding="utf-8") as fin, \
         output_path.open("w", encoding="utf-8") as fout:

        for lineno, raw in enumerate(fin, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                print(f"[WARN] line {lineno}: JSON parse error — {exc}", file=sys.stderr)
                continue

            result = annotate_record(record, model=model, url=url)
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")

            if result["audit_narrative"] is not None:
                counts["success"] += 1
                print(f"[OK] {result.get('rule_id', lineno)} — narrative generated")
            else:
                counts["failed"] += 1

    total = counts["success"] + counts["failed"]
    print(f"\n[OK] processed {total} records → {output_path}")
    print(f"     success: {counts['success']}  failed: {counts['failed']}")
    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="M5-OBJ2: LLaMA audit narrative generation"
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="workspace/evidence_chain.jsonl",
        help="Path to evidence_chain.jsonl (default: workspace/evidence_chain.jsonl)",
    )
    parser.add_argument(
        "output",
        nargs="?",
        default="workspace/evidence_chain_narrated.jsonl",
        help="Output path (default: workspace/evidence_chain_narrated.jsonl)",
    )
    parser.add_argument("--model", default=MODEL, help=f"Ollama model (default: {MODEL})")
    parser.add_argument("--url", default=OLLAMA_URL, help=f"Ollama URL (default: {OLLAMA_URL})")
    args = parser.parse_args()

    run(Path(args.input), Path(args.output), model=args.model, url=args.url)
