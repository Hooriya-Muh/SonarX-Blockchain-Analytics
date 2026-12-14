"""
DQ-60 — M2-OBJ4: Cross-Encoder Fine-Tuning

Pipeline:
  1. DQ-85: Auto-generate positive/negative training pairs using LLaMA
             from mechanisms.jsonl (rules) × symbols.jsonl
  2. DQ-86: Write training dataset to train_pairs.jsonl
  3. DQ-87: Fine-tune cross-encoder/ms-marco-MiniLM-L-6-v2
  4. DQ-88: Evaluate fine-tuned model vs manual ground-truth

The actual GPU training (DQ-87) is designed to run on Google Colab.
This script handles steps 1-2 locally (pair generation) and step 4
(evaluation). The training step can be run anywhere with GPU access.

train_pairs.jsonl schema
-------------------------
{
  "rule_id":     str,
  "symbol_id":   str,
  "query":       str,   rule_name + " " + evidence_text (truncated)
  "document":    str,   symbol name + " " + context
  "label":       int,   1 = positive match, 0 = negative
}
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Optional

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.1:8b"
BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_NEGATIVES = 3   # negatives sampled per positive


# ---------------------------------------------------------------------------
# DQ-85 — LLaMA pair labeler
# ---------------------------------------------------------------------------

def _label_pair_prompt(rule_name: str, evidence_text: str,
                        symbol_name: str, context: str) -> str:
    return f"""You are a blockchain code auditor.

Does the code symbol match the protocol rule?

Rule: {rule_name}
Evidence: {evidence_text[:300]}

Symbol: {symbol_name}
Code context: {context[:300]}

Answer with exactly one digit: 1 if this symbol implements or encodes the rule value, 0 if not.
Answer:""".strip()


def _call_ollama_label(prompt: str, url: str = OLLAMA_URL, model: str = MODEL) -> int:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 1, "top_k": 1},
    }
    resp = requests.post(url, json=payload, timeout=60)
    resp.raise_for_status()
    raw = resp.json().get("response", "").strip()
    return 1 if "1" in raw else 0


def generate_pairs(
    rules_path: Path,
    symbols_path: Path,
    output_path: Path,
    url: str = OLLAMA_URL,
    model: str = MODEL,
    max_rules: Optional[int] = None,
) -> dict:
    """
    DQ-85/86: Cross rules × symbols, label with LLaMA, write train_pairs.jsonl.

    For each rule, picks up to TOP_K_NEGATIVES random symbols to label negative
    plus labels every symbol whose name fuzzy-matches the rule as a candidate.
    Returns summary counts.
    """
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

    if max_rules:
        rules = rules[:max_rules]

    counts = {"pairs_generated": 0, "positives": 0, "negatives": 0, "errors": 0}
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as fout:
        for rule in rules:
            rule_id = rule.get("rule_id", "")
            rule_name = rule.get("rule_name", "")
            evidence = rule.get("evidence_text", "")

            # Candidate symbols: name overlaps with rule keywords + random sample
            keywords = set(rule_name.lower().replace("_", " ").split())
            candidates = [
                s for s in symbols
                if any(kw in s["name"].lower() for kw in keywords)
            ]
            negatives = random.sample(
                [s for s in symbols if s not in candidates],
                min(TOP_K_NEGATIVES, len(symbols) - len(candidates)),
            )
            to_label = [(s, None) for s in candidates] + [(s, 0) for s in negatives]

            for sym, forced_label in to_label:
                query = f"{rule_name} {evidence}"[:512]
                document = f"{sym['name']} {sym.get('context', '')}"[:512]

                if forced_label is not None:
                    label = forced_label
                else:
                    try:
                        prompt = _label_pair_prompt(
                            rule_name, evidence, sym["name"], sym.get("context", "")
                        )
                        label = _call_ollama_label(prompt, url=url, model=model)
                    except Exception as exc:
                        print(f"[WARN] labeling error: {exc}", file=sys.stderr)
                        counts["errors"] += 1
                        continue

                pair = {
                    "rule_id": rule_id,
                    "symbol_id": sym["symbol_id"],
                    "query": query,
                    "document": document,
                    "label": label,
                }
                fout.write(json.dumps(pair, ensure_ascii=False) + "\n")
                counts["pairs_generated"] += 1
                counts["positives" if label == 1 else "negatives"] += 1

    print(f"[OK] {counts['pairs_generated']} pairs → {output_path}")
    print(f"     positives={counts['positives']}  negatives={counts['negatives']}")
    return counts


# ---------------------------------------------------------------------------
# DQ-87 — Fine-tune cross-encoder (runs locally or on Colab)
# ---------------------------------------------------------------------------

def fine_tune(
    train_pairs_path: Path,
    output_model_path: Path,
    base_model: str = BASE_MODEL,
    epochs: int = 3,
    batch_size: int = 16,
    max_train_samples: Optional[int] = None,
) -> None:
    """
    DQ-87: Fine-tune cross-encoder/ms-marco-MiniLM-L-6-v2 on labeled pairs.

    Saves the fine-tuned model to output_model_path.
    For GPU training, run this on Google Colab with the train_pairs.jsonl
    uploaded to Colab or Google Drive.
    """
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder.evaluation import CERerankingEvaluator
    from torch.utils.data import DataLoader
    from sentence_transformers import InputExample

    pairs = []
    with train_pairs_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                p = json.loads(line)
                pairs.append(p)
            except json.JSONDecodeError:
                continue

    if max_train_samples:
        pairs = pairs[:max_train_samples]

    train_samples = [
        InputExample(texts=[p["query"], p["document"]], label=float(p["label"]))
        for p in pairs
    ]

    model = CrossEncoder(base_model, num_labels=1)
    train_dataloader = DataLoader(train_samples, shuffle=True, batch_size=batch_size)

    output_model_path.mkdir(parents=True, exist_ok=True)
    model.fit(
        train_dataloader=train_dataloader,
        epochs=epochs,
        warmup_steps=max(1, len(train_samples) // batch_size // 10),
        output_path=str(output_model_path),
        show_progress_bar=True,
    )
    print(f"[OK] fine-tuned model saved → {output_model_path}")


# ---------------------------------------------------------------------------
# DQ-88 — Evaluate against manual ground-truth pairs
# ---------------------------------------------------------------------------

def evaluate(
    model_path: Path,
    ground_truth_path: Path,
) -> dict:
    """
    DQ-88: Evaluate the fine-tuned model against manually labeled pairs.

    ground_truth_path is a JSONL file with the same schema as train_pairs.jsonl
    but with human-verified labels.

    Returns {"accuracy": float, "precision": float, "recall": float, "f1": float}
    """
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(str(model_path))

    pairs, labels = [], []
    with ground_truth_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                p = json.loads(line)
                pairs.append([p["query"], p["document"]])
                labels.append(p["label"])
            except (json.JSONDecodeError, KeyError):
                continue

    if not pairs:
        raise ValueError("No ground-truth pairs found.")

    scores = model.predict(pairs)
    predictions = [1 if s >= 0.5 else 0 for s in scores]

    tp = sum(p == 1 and l == 1 for p, l in zip(predictions, labels))
    fp = sum(p == 1 and l == 0 for p, l in zip(predictions, labels))
    fn = sum(p == 0 and l == 1 for p, l in zip(predictions, labels))
    tn = sum(p == 0 and l == 0 for p, l in zip(predictions, labels))

    accuracy  = (tp + tn) / len(labels) if labels else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    metrics = {"accuracy": accuracy, "precision": precision,
               "recall": recall, "f1": f1, "total": len(labels)}
    print(f"[OK] evaluation complete: {metrics}")
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M2-OBJ4: Cross-encoder fine-tuning")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # generate pairs
    gen = sub.add_parser("generate", help="Generate LLaMA-labeled training pairs")
    gen.add_argument("--rules",   default="rules.jsonl")
    gen.add_argument("--symbols", default="workspace/symbols.jsonl")
    gen.add_argument("--output",  default="workspace/train_pairs.jsonl")
    gen.add_argument("--max-rules", type=int, default=None)

    # fine-tune
    ft = sub.add_parser("train", help="Fine-tune cross-encoder on labeled pairs")
    ft.add_argument("--pairs",   default="workspace/train_pairs.jsonl")
    ft.add_argument("--output",  default="workspace/fine_tuned_model")
    ft.add_argument("--epochs",  type=int, default=3)
    ft.add_argument("--batch",   type=int, default=16)

    # evaluate
    ev = sub.add_parser("evaluate", help="Evaluate fine-tuned model on ground-truth")
    ev.add_argument("--model",  required=True)
    ev.add_argument("--ground-truth", required=True)

    args = parser.parse_args()

    if args.cmd == "generate":
        generate_pairs(
            Path(args.rules), Path(args.symbols),
            Path(args.output), max_rules=args.max_rules,
        )
    elif args.cmd == "train":
        fine_tune(Path(args.pairs), Path(args.output),
                  epochs=args.epochs, batch_size=args.batch)
    elif args.cmd == "evaluate":
        evaluate(Path(args.model), Path(args.ground_truth))
