from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from module3.relatedness_scorer import candidate_pair, pair_features


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "workspace"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _positive_label(sym_a: dict[str, Any], sym_b: dict[str, Any]) -> bool:
    assigned_a = set(sym_a.get("assigned_doc_claim_ids", []))
    assigned_b = set(sym_b.get("assigned_doc_claim_ids", []))
    if assigned_a and assigned_b and assigned_a & assigned_b:
        return True
    if sym_a.get("primary_doc_claim_id") and sym_a.get("primary_doc_claim_id") == sym_b.get("primary_doc_claim_id"):
        return True
    if sym_a.get("symbol") == sym_b.get("symbol"):
        return True
    return False


def build_dataset(chains: list[str], seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for chain in chains:
        symbols_path = WORKSPACE / chain / "docs" / f"{chain}_symbols.jsonl"
        symbols = _read_jsonl(symbols_path)
        pairs: list[dict[str, Any]] = []
        for i, sym_a in enumerate(symbols):
            for j in range(i + 1, len(symbols)):
                sym_b = symbols[j]
                if not candidate_pair(sym_a, sym_b):
                    continue
                pairs.append({
                    "chain": chain,
                    "symbol_a_id": sym_a.get("symbol_id"),
                    "symbol_b_id": sym_b.get("symbol_id"),
                    "label": int(_positive_label(sym_a, sym_b)),
                    **pair_features(sym_a, sym_b),
                })
        positives = [row for row in pairs if row["label"] == 1]
        negatives = [row for row in pairs if row["label"] == 0]
        if positives and negatives:
            negatives = rng.sample(negatives, min(len(negatives), max(len(positives) * 3, 200)))
        rows.extend(positives + negatives)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mechanism relatedness training dataset")
    parser.add_argument("--chains", nargs="+", required=True, help="Workspace chain names to include")
    parser.add_argument(
        "--output",
        default=str(ROOT / "module3" / "training" / "artifacts" / "mechanism_dataset.jsonl"),
        help="Output JSONL path",
    )
    args = parser.parse_args()
    rows = build_dataset(args.chains)
    out_path = Path(args.output)
    write_jsonl(out_path, rows)
    positives = sum(1 for row in rows if row["label"] == 1)
    negatives = len(rows) - positives
    print(f"[mechanism_dataset_builder] wrote {len(rows)} rows ({positives} positive / {negatives} negative) -> {out_path}")


if __name__ == "__main__":
    main()
