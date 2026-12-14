"""
finetune_codebert.py — Frozen CodeBERT + MLP Head (First Training)

Trains a lightweight binary classification head on top of frozen CodeBERT.
Only the MLP head is updated — CodeBERT weights stay frozen.
This means training is fast and requires much less data than full fine-tuning.

Architecture:
    [Frozen CodeBERT] → CLS embedding (768-d)
                      → Linear(768, 256) → ReLU
                      → Linear(256, 1)   → Sigmoid
                      → binary label (0 / 1)

Usage:
    # Train on a single chain
    python module2/training/finetune_codebert.py \
        --data training_data/module2_training/polkadot_labeled_candidates.jsonl \
        --output module2/my_codebert_matcher/

    # Train on all chains combined
    python module2/training/finetune_codebert.py \
        --data training_data/module2_training/ \
        --output module2/my_codebert_matcher/
"""

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

CODEBERT_MODEL = "microsoft/codebert-base"
MAX_LENGTH = 512
BATCH_SIZE = 16
EPOCHS = 10
LR = 3e-4  # Higher LR is fine since CodeBERT is frozen — only head trains


# ---------------------------------------------------------------------------
# MLP Classification Head
# ---------------------------------------------------------------------------

class CodeBERTClassifier(nn.Module):
    """Frozen CodeBERT encoder + trainable MLP head."""

    def __init__(self, codebert_model):
        super().__init__()
        self.encoder = codebert_model
        # Freeze all CodeBERT parameters
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.head = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # [batch, 768]
        return self.head(cls_embedding).squeeze(-1)         # [batch]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class CandidateDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer):
        self.records = records
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        # Concatenate rule description and code snippet as CodeBERT input
        text = f"{rec['rule_description']} [SEP] {rec['code_snippet']}"
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            return_tensors="pt",
        )
        label = float(rec["llama_label"])
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.float),
        }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_records(data_path: Path) -> list[dict]:
    """Load labeled JSONL records from a file or all files in a directory."""
    records = []
    paths = list(data_path.glob("*_labeled_candidates.jsonl")) if data_path.is_dir() \
        else [data_path]

    for p in paths:
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                # Skip failed LLaMA calls and ambiguous labels
                if rec.get("llama_label") not in (0, 1):
                    continue
                records.append(rec)

    print(f"[finetune] Loaded {len(records)} labeled records")
    return records


def balance_classes(records: list[dict]) -> list[dict]:
    """Downsample majority class to match minority class size."""
    pos = [r for r in records if r["llama_label"] == 1]
    neg = [r for r in records if r["llama_label"] == 0]
    min_size = min(len(pos), len(neg))
    if min_size == 0:
        return records
    random.shuffle(pos)
    random.shuffle(neg)
    balanced = pos[:min_size] + neg[:min_size]
    random.shuffle(balanced)
    print(f"[finetune] Balanced: {min_size} positive + {min_size} negative")
    return balanced


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        preds = model(input_ids, attention_mask)
        loss = criterion(preds, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += ((preds > 0.5) == labels.bool()).sum().item()

    n = len(loader.dataset)
    return total_loss / len(loader), correct / n


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train CodeBERT head for Module 2")
    parser.add_argument("--data", required=True,
                        help="Labeled JSONL file or directory of JSONL files")
    parser.add_argument("--output", required=True,
                        help="Output directory for head_weights.pt and threshold.json")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[finetune] Device: {device}")

    # Load and balance data
    records = load_records(data_path)
    records = balance_classes(records)
    if len(records) < 10:
        print("[ERROR] Not enough labeled data to train (need at least 10 records)")
        return

    # Load tokenizer and frozen CodeBERT
    print(f"[finetune] Loading {CODEBERT_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(CODEBERT_MODEL)
    base_model = AutoModel.from_pretrained(CODEBERT_MODEL)
    model = CodeBERTClassifier(base_model).to(device)

    dataset = CandidateDataset(records, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Only optimize the head parameters (CodeBERT is frozen)
    optimizer = torch.optim.Adam(model.head.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    print(f"[finetune] Training {args.epochs} epochs ...")
    for epoch in range(1, args.epochs + 1):
        loss, acc = train(model, loader, optimizer, criterion, device)
        print(f"  Epoch {epoch:2d}  loss={loss:.4f}  acc={acc:.3f}")

    # Save head weights only (not the full CodeBERT model)
    head_path = output_dir / "head_weights.pt"
    torch.save(model.head.state_dict(), head_path)
    print(f"[finetune] Head weights saved to {head_path}")

    # Save threshold and training metadata
    chains_used = list({
        Path(r.get("file", "")).parts[0] if r.get("file") else "unknown"
        for r in records
    })
    meta = {
        "threshold": 0.80,
        "chains_trained": chains_used,
        "total_records": len(records),
        "epochs": args.epochs,
        "lr": args.lr,
        "codebert_base": CODEBERT_MODEL,
    }
    threshold_path = output_dir / "threshold.json"
    threshold_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[finetune] Metadata saved to {threshold_path}")


if __name__ == "__main__":
    main()
