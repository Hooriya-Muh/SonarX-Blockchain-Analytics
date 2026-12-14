"""
update_model.py — Incremental Model Update with Experience Replay

When a new blockchain's labeled data arrives, this script:
    1. Loads new chain's labeled candidates
    2. Loads the existing core_set.jsonl (representative samples from past chains)
    3. Trains the MLP head on: new_data + core_set  (NOT full retrain)
    4. Rebuilds core_set.jsonl to include the new chain (stratified sampling)

This avoids catastrophic forgetting while being much faster than full retraining.
Core set is capped at CORE_SET_SIZE records (default 150).

Usage:
    python module2/training/update_model.py \
        --new-data training_data/module2_training/cosmos_labeled_candidates.jsonl \
        --model-dir module2/my_codebert_matcher/ \
        --core-set-size 150
"""

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from finetune_codebert import (
    CODEBERT_MODEL,
    MAX_LENGTH,
    BATCH_SIZE,
    CodeBERTClassifier,
    CandidateDataset,
    train,
)

ROOT = Path(__file__).resolve().parent.parent.parent
TRAINING_DIR = ROOT / "training_data" / "module2_training"
CORE_SET_SIZE_DEFAULT = 150


def parse_args():
    parser = argparse.ArgumentParser(description="Incremental update with experience replay")
    parser.add_argument("--new-data", required=True,
                        help="Labeled JSONL for the new blockchain")
    parser.add_argument("--model-dir", required=True,
                        help="Directory containing head_weights.pt and threshold.json")
    parser.add_argument("--core-set-size", type=int, default=CORE_SET_SIZE_DEFAULT,
                        help="Max number of records to keep in the core set")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Training epochs for incremental update (lower than initial)")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate (lower than initial to preserve prior knowledge)")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                if rec.get("llama_label") in (0, 1):
                    records.append(rec)
    return records


def build_core_set(
    existing_core: list[dict],
    new_records: list[dict],
    max_size: int,
) -> list[dict]:
    """
    Merge existing core set with new records, then down-sample to max_size.

    Strategy:
    - Hard samples (CodeBERT score near threshold 0.70–0.90) get priority
    - Label balance (50/50) is maintained
    - New chain data gets at least 20% of slots
    """
    combined = existing_core + new_records

    # Hard samples: scores near the decision boundary
    hard = [r for r in combined
            if 0.65 <= r.get("codebert_score", 0.0) <= 0.92]
    easy = [r for r in combined if r not in hard]

    # Reserve at least 20% slots for new chain records
    new_slot = max(int(max_size * 0.20), min(len(new_records), max_size // 4))
    new_sample = _stratified_sample(new_records, new_slot)

    # Fill the rest from hard samples first, then easy
    remaining = max_size - len(new_sample)
    pool = [r for r in hard + easy if r not in new_sample]
    rest = _stratified_sample(pool, remaining)

    core = new_sample + rest
    random.shuffle(core)
    print(f"[update] Core set: {len(core)} records "
          f"({sum(1 for r in core if r['llama_label']==1)} pos / "
          f"{sum(1 for r in core if r['llama_label']==0)} neg)")
    return core


def _stratified_sample(records: list[dict], n: int) -> list[dict]:
    """Sample n records with balanced label distribution."""
    if len(records) <= n:
        return list(records)
    pos = [r for r in records if r.get("llama_label") == 1]
    neg = [r for r in records if r.get("llama_label") == 0]
    random.shuffle(pos)
    random.shuffle(neg)
    half = n // 2
    return pos[:half] + neg[:n - half]


def main():
    args = parse_args()
    model_dir = Path(args.model_dir)
    new_data_path = Path(args.new_data)
    core_set_path = TRAINING_DIR / "core_set.jsonl"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[update] Device: {device}")

    # Load new chain's labeled data
    new_records = load_jsonl(new_data_path)
    print(f"[update] New chain records: {len(new_records)}")

    # Load existing core set (empty list if first run)
    existing_core: list[dict] = []
    if core_set_path.exists():
        existing_core = load_jsonl(core_set_path)
        print(f"[update] Existing core set: {len(existing_core)} records")

    # Training set = new records + existing core set
    training_records = new_records + existing_core
    if len(training_records) < 10:
        print("[ERROR] Not enough data to update (need at least 10 records)")
        return
    random.shuffle(training_records)
    print(f"[update] Training on {len(training_records)} records total")

    # Load tokenizer and model
    print(f"[update] Loading {CODEBERT_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(CODEBERT_MODEL)
    base_model = AutoModel.from_pretrained(CODEBERT_MODEL)
    model = CodeBERTClassifier(base_model).to(device)

    # Load existing head weights
    head_path = model_dir / "head_weights.pt"
    if head_path.exists():
        model.head.load_state_dict(torch.load(head_path, map_location=device))
        print(f"[update] Loaded existing head from {head_path}")
    else:
        print("[update] No existing head found — training from scratch")

    dataset = CandidateDataset(training_records, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.head.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    print(f"[update] Training {args.epochs} epochs (LR={args.lr}) ...")
    for epoch in range(1, args.epochs + 1):
        loss, acc = train(model, loader, optimizer, criterion, device)
        print(f"  Epoch {epoch:2d}  loss={loss:.4f}  acc={acc:.3f}")

    # Save updated head
    torch.save(model.head.state_dict(), head_path)
    print(f"[update] Head updated at {head_path}")

    # Rebuild core set with new chain included
    new_core = build_core_set(existing_core, new_records, args.core_set_size)
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    with core_set_path.open("w", encoding="utf-8") as f:
        for rec in new_core:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[update] Core set rebuilt: {len(new_core)} records → {core_set_path}")

    # Update training log in threshold.json
    threshold_path = model_dir / "threshold.json"
    meta: dict = {}
    if threshold_path.exists():
        meta = json.loads(threshold_path.read_text(encoding="utf-8"))

    chain_name = new_data_path.stem.replace("_labeled_candidates", "")
    chains = meta.get("chains_trained", [])
    if chain_name not in chains:
        chains.append(chain_name)
    meta["chains_trained"] = chains
    meta["total_records"] = len(training_records)
    threshold_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[update] Training log updated: chains = {chains}")


if __name__ == "__main__":
    main()
