"""
DQ-74 — M5-OBJ3: Evidence-Chain Record Assembly

Orchestrates the full Module 5 pipeline:
  1. Read normalized.jsonl  (produced by M4-OBJ5)
  2. Run comparator         (DQ-72) -> adds verdict + verdict_reason
  3. Run narrative          (DQ-73) -> adds audit_narrative
  4. Validate schema        (DQ-126)
  5. Write evidence_chain.jsonl

Canonical evidence_chain.jsonl schema
--------------------------------------
Required fields (always present):
  rule_id          str
  rule_name        str
  rule_type        str       slashing | rewards | unbonding | liveness |
                             governance | fees | other
  unit             str       % | bps | permill | seconds | epochs |
                             blocks | token | other
  doc_value        float|null
  code_value       float|null
  onchain_value    float|null
  verdict          str       docs-only | code-only | onchain-only |
                             docs-code | docs-onchain | code-onchain |
                             docs-code-onchain
  verdict_reason   str
  sources_used     list      which sources contributed to the verdict
  audit_narrative  str|null  null when Ollama is unavailable

Optional fields (passed through unchanged when present):
  matched_symbol   str|null
  scale_log        str|null
  evidence_text    str|null
  doc_ref          object|null
  confidence       float|null
  priority_label   str|null
  [any other upstream fields]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

from module5.comparator import compare_record
from module5.narrative import annotate_record
from module5.mechanism_synthesizer import run as run_mechanism_synthesizer

# ---------------------------------------------------------------------------
# Canonical verdict set (imported from comparator for consistency)
# ---------------------------------------------------------------------------
from module5.comparator import (
    DOCS_ONLY,
    CODE_ONLY,
    ONCHAIN_ONLY,
    DOCS_CODE,
    DOCS_ONCHAIN,
    CODE_ONCHAIN,
    DOCS_CODE_ONCHAIN,
)

VALID_VERDICTS = {
    DOCS_ONLY,
    CODE_ONLY,
    ONCHAIN_ONLY,
    DOCS_CODE,
    DOCS_ONCHAIN,
    CODE_ONCHAIN,
    DOCS_CODE_ONCHAIN,
}
VALID_RULE_TYPES = {"slashing", "rewards", "unbonding", "liveness", "governance", "fees", "other"}
VALID_UNITS = {"%", "bps", "permill", "seconds", "epochs", "blocks", "token", "other"}

# ---------------------------------------------------------------------------
# DQ-126 — Schema validation
# ---------------------------------------------------------------------------

class SchemaError(ValueError):
    """Raised when a record fails the evidence_chain.jsonl schema check."""


def validate_record(record: dict) -> None:
    """
    Validate that *record* conforms to the canonical evidence_chain.jsonl schema.
    Raises SchemaError with a descriptive message on the first violation found.
    """
    def _require(field: str, types):
        if field not in record:
            raise SchemaError(f"Missing required field: '{field}'")
        v = record[field]
        if not isinstance(v, types):
            raise SchemaError(
                f"Field '{field}' must be {types}, got {type(v).__name__}: {v!r}"
            )

    def _require_nullable(field: str, base_type):
        if field not in record:
            raise SchemaError(f"Missing required field: '{field}'")
        v = record[field]
        if v is not None and not isinstance(v, base_type):
            raise SchemaError(
                f"Field '{field}' must be {base_type} or null, got {type(v).__name__}: {v!r}"
            )

    # Required string fields
    for f in ("rule_id", "rule_name", "rule_type", "unit", "verdict", "verdict_reason"):
        _require(f, str)

    # Controlled vocabularies
    if record["rule_type"] not in VALID_RULE_TYPES:
        raise SchemaError(
            f"'rule_type' must be one of {sorted(VALID_RULE_TYPES)}, "
            f"got {record['rule_type']!r}"
        )
    if record["unit"] not in VALID_UNITS:
        raise SchemaError(
            f"'unit' must be one of {sorted(VALID_UNITS)}, got {record['unit']!r}"
        )
    if record["verdict"] not in VALID_VERDICTS:
        raise SchemaError(
            f"'verdict' must be one of {sorted(VALID_VERDICTS)}, got {record['verdict']!r}"
        )

    # Nullable numeric fields
    for f in ("doc_value", "code_value", "onchain_value"):
        _require_nullable(f, (int, float))

    # audit_narrative: required key, value may be str or null
    if "audit_narrative" not in record:
        raise SchemaError("Missing required field: 'audit_narrative'")
    if record["audit_narrative"] is not None and not isinstance(record["audit_narrative"], str):
        raise SchemaError(
            f"'audit_narrative' must be str or null, got "
            f"{type(record['audit_narrative']).__name__}"
        )

    # sources_used: required list of strings
    if "sources_used" not in record:
        raise SchemaError("Missing required field: 'sources_used'")
    if not isinstance(record["sources_used"], list):
        raise SchemaError(
            f"'sources_used' must be a list, got {type(record['sources_used']).__name__}"
        )

    if "verified" in record and not isinstance(record["verified"], bool):
        raise SchemaError(
            f"'verified' must be bool, got {type(record['verified']).__name__}"
        )
    if "consistency" in record and not isinstance(record["consistency"], str):
        raise SchemaError(
            f"'consistency' must be str, got {type(record['consistency']).__name__}"
        )


# ---------------------------------------------------------------------------
# DQ-125 — Record assembly
# ---------------------------------------------------------------------------

def assemble_record(
    normalized_record: dict,
    ollama_model: str = "llama3.1:8b",
    ollama_url: str = "http://localhost:11434/api/generate",
) -> dict:
    """
    Run the full M5 pipeline on a single normalized.jsonl record:
      comparator -> narrative -> schema validation

    Returns the validated evidence_chain record.
    Raises SchemaError if the assembled record fails validation.
    """
    record = compare_record(normalized_record)
    record = annotate_record(record, model=ollama_model, url=ollama_url)
    validate_record(record)
    return record


# ---------------------------------------------------------------------------
# File-level entry point
# ---------------------------------------------------------------------------

def run(
    input_path: Path,
    output_path: Path,
    ollama_model: str = "llama3.1:8b",
    ollama_url: str = "http://localhost:11434/api/generate",
    skip_invalid: bool = False,
    claims_path: Path | None = None,
    mechanism_output_path: Path | None = None,
) -> dict:
    """
    Assemble evidence_chain.jsonl from normalized.jsonl.

    Parameters
    ----------
    input_path    : Path to normalized.jsonl
    output_path   : Path for evidence_chain.jsonl output
    ollama_model  : Ollama model name
    ollama_url    : Ollama API endpoint
    skip_invalid  : If True, log schema errors and continue; if False, raise.

    Returns a summary dict:
      {"assembled": int, "schema_errors": int, "parse_errors": int}
    """
    counts = {"assembled": 0, "schema_errors": 0, "parse_errors": 0}
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open(encoding="utf-8") as fin, \
         output_path.open("w", encoding="utf-8") as fout:

        for lineno, raw in enumerate(fin, start=1):
            raw = raw.strip()
            if not raw:
                continue

            # Parse
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                print(f"[WARN] line {lineno}: JSON parse error - {exc}", file=sys.stderr)
                counts["parse_errors"] += 1
                continue

            # Assemble
            try:
                result = assemble_record(record, ollama_model=ollama_model, ollama_url=ollama_url)
            except SchemaError as exc:
                msg = f"[WARN] line {lineno} ({record.get('rule_id', '?')}): schema error - {exc}"
                print(msg, file=sys.stderr)
                counts["schema_errors"] += 1
                if not skip_invalid:
                    raise
                continue

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            counts["assembled"] += 1
            print(f"[OK] {result.get('rule_id', lineno)}  verdict={result['verdict']}")

    total = sum(counts.values())
    print(f"\n[OK] processed {total} records -> {output_path}")
    print(f"     assembled={counts['assembled']}  "
          f"schema_errors={counts['schema_errors']}  "
          f"parse_errors={counts['parse_errors']}")
    if claims_path and mechanism_output_path:
        mechanism_count = run_mechanism_synthesizer(output_path, claims_path, mechanism_output_path)
        counts["mechanisms"] = mechanism_count
        print(f"[OK] synthesized {mechanism_count} mechanisms -> {mechanism_output_path}")

    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="M5-OBJ3: Evidence-chain record assembly"
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="workspace/normalized.jsonl",
        help="Path to normalized.jsonl (default: workspace/normalized.jsonl)",
    )
    parser.add_argument(
        "output",
        nargs="?",
        default="workspace/evidence_chain.jsonl",
        help="Output path (default: workspace/evidence_chain.jsonl)",
    )
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--url", default="http://localhost:11434/api/generate")
    parser.add_argument(
        "--skip-invalid",
        action="store_true",
        help="Skip records that fail schema validation instead of aborting",
    )
    parser.add_argument("--claims-path", default=None, help="Optional claims/all_claims JSONL for mechanism synthesis")
    parser.add_argument("--mechanism-output", default=None, help="Optional output path for mechanism_analysis.jsonl")
    args = parser.parse_args()

    run(
        Path(args.input),
        Path(args.output),
        ollama_model=args.model,
        ollama_url=args.url,
        skip_invalid=args.skip_invalid,
        claims_path=Path(args.claims_path) if args.claims_path else None,
        mechanism_output_path=Path(args.mechanism_output) if args.mechanism_output else None,
    )
