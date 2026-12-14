"""
DQ-61 — M2-OBJ5: Semantic Matching and Re-ranking

Reads rules (mechanisms.jsonl / rules.jsonl) and symbols (symbols.jsonl),
scores every rule-symbol pair with the fine-tuned cross-encoder, selects
the top-K matches per rule, and writes matches.jsonl.

matches.jsonl schema
---------------------
{
  "rule_id":     str,
  "rule_name":   str,
  "matches": [
    {
      "rank":        int,    1-based rank
      "symbol_id":   str,
      "name":        str,
      "file":        str,
      "line":        int,
      "raw_value":   str,
      "lineage":     str,
      "score":       float,  cross-encoder confidence (0–1)
      "context":     str,
    },
    ...
  ]
}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_TOP_K = 3
FALLBACK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# ---------------------------------------------------------------------------
# DQ-89 — Score all rule-symbol pairs
# ---------------------------------------------------------------------------

def score_pairs(
    rules: list[dict],
    symbols: list[dict],
    model_path: str,
    batch_size: int = 64,
) -> list[tuple[str, str, float]]:
    """
    Score every (rule, symbol) pair using the cross-encoder.

    Returns a list of (rule_id, symbol_id, score) triples.
    """
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_path)

    # Build (query, document) pairs for all combinations
    flat_pairs = []
    pair_keys = []
    for rule in rules:
        query = f"{rule.get('rule_name', '')} {rule.get('evidence_text', '')}"[:512]
        for sym in symbols:
            document = f"{sym['name']} {sym.get('context', '')}"[:512]
            flat_pairs.append([query, document])
            pair_keys.append((rule["rule_id"], sym["symbol_id"]))

    if not flat_pairs:
        return []

    scores = model.predict(flat_pairs, batch_size=batch_size, show_progress_bar=True)

    return [
        (rule_id, sym_id, float(score))
        for (rule_id, sym_id), score in zip(pair_keys, scores)
    ]


# ---------------------------------------------------------------------------
# DQ-90 — Select top-K and write matches.jsonl
# ---------------------------------------------------------------------------

def select_top_k(
    scored: list[tuple[str, str, float]],
    symbols_by_id: dict[str, dict],
    rules_by_id: dict[str, dict],
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:
    """
    Group scores by rule_id, sort descending, and return top-K match records.
    """
    from collections import defaultdict

    rule_scores: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for rule_id, sym_id, score in scored:
        rule_scores[rule_id].append((sym_id, score))

    results = []
    for rule_id, sym_scores in rule_scores.items():
        sym_scores.sort(key=lambda x: x[1], reverse=True)
        top = sym_scores[:top_k]

        rule = rules_by_id.get(rule_id, {})
        matches = []
        for rank, (sym_id, score) in enumerate(top, start=1):
            sym = symbols_by_id.get(sym_id, {})
            matches.append({
                "rank":      rank,
                "symbol_id": sym_id,
                "name":      sym.get("name", ""),
                "file":      sym.get("file", ""),
                "line":      sym.get("line", 0),
                "raw_value": sym.get("raw_value", ""),
                "lineage":   sym.get("lineage", "unknown"),
                "score":     round(score, 6),
                "context":   sym.get("context", ""),
            })

        results.append({
            "rule_id":   rule_id,
            "rule_name": rule.get("rule_name", ""),
            "matches":   matches,
        })

    return results


def run(
    rules_path: Path,
    symbols_path: Path,
    output_path: Path,
    model_path: str = FALLBACK_MODEL,
    top_k: int = DEFAULT_TOP_K,
    batch_size: int = 64,
) -> dict:
    """
    Full M2-OBJ5 pipeline: score all pairs → select top-K → write matches.jsonl.

    Returns summary dict.
    """
    # Load rules
    rules = []
    with rules_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                if "rule_id" in r:
                    rules.append(r)
            except json.JSONDecodeError:
                continue

    # Load symbols
    symbols = []
    with symbols_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                symbols.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not rules:
        raise ValueError(f"No rules found in {rules_path}")
    if not symbols:
        raise ValueError(f"No symbols found in {symbols_path}")

    print(f"[OK] {len(rules)} rules × {len(symbols)} symbols = "
          f"{len(rules) * len(symbols)} pairs to score")

    symbols_by_id = {s["symbol_id"]: s for s in symbols}
    rules_by_id   = {r["rule_id"]: r for r in rules}

    # Score
    scored = score_pairs(rules, symbols, model_path, batch_size=batch_size)

    # Select top-K
    matches = select_top_k(scored, symbols_by_id, rules_by_id, top_k=top_k)

    # Write
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fout:
        for record in matches:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    counts = {
        "rules": len(rules),
        "symbols": len(symbols),
        "matches_written": len(matches),
    }
    print(f"[OK] {len(matches)} match records → {output_path}")
    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M2-OBJ5: Semantic matching and re-ranking")
    parser.add_argument("--rules",   default="rules.jsonl")
    parser.add_argument("--symbols", default="workspace/symbols.jsonl")
    parser.add_argument("--output",  default="workspace/matches.jsonl")
    parser.add_argument("--model",   default=FALLBACK_MODEL,
                        help="Path to fine-tuned model or HuggingFace model ID")
    parser.add_argument("--top-k",   type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--batch",   type=int, default=64)
    args = parser.parse_args()

    run(
        rules_path=Path(args.rules),
        symbols_path=Path(args.symbols),
        output_path=Path(args.output),
        model_path=args.model,
        top_k=args.top_k,
        batch_size=args.batch,
    )
