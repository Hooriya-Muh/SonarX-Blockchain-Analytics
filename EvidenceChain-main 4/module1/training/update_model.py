# update_model.py
# Incremental (stacked) DeBERTa update — fine-tunes the existing model on new labeled
# data without forgetting previously learned weights (lower LR, fewer epochs).
#
# "Stacked" means every run loads the current model weights from the stage directory
# and saves back to the same place. Each training run builds on top of the previous one.
#
# Use this when you have labeled data for a new blockchain and want to extend
# the classifier without running a full retrain from scratch.
# For a full retrain across all chains, use finetune_deberta.py instead.
#
# Key differences from finetune_deberta.py:
#   - Loads existing model weights (not pretrained HuggingFace weights)
#   - LR = 1e-5 (vs 3e-5 / 2e-5) to avoid catastrophic forgetting
#   - Epochs = 5 / 3 (chunk / sentence)
#   - save_strategy = "no" — only saves the final state
#
# Usage (chunk classifier — stage 1):
#   python module1/training/update_model.py \
#     --stage 1 \
#     --data training_data/module1_training/cosmos_labeled_docs.jsonl
#
# Usage (sentence classifier — stage 2):
#   python module1/training/update_model.py \
#     --stage 2 \
#     --data training_data/module1_training/cosmos_sentence_labels.jsonl
#
# --model and --output default to the correct stage subdirectory automatically.
# Override only if you want to load/save from a custom path.

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset
from scipy.special import softmax
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

set_seed(42)

MODULE1_DIR = Path(__file__).resolve().parent.parent

# Per-stage defaults: subdir inside my_blockchain_classifier/, default threshold, epochs
STAGE_DEFAULTS = {
    "1": {
        "subdir": "stage1_chunk_classifier",
        "thresh": 0.35,
        "epochs": 5,
        "batch": 8,
        "text_key": "chunk_text",
    },
    "2": {
        "subdir": "stage2_sentence_classifier",
        "thresh": 0.80,
        "epochs": 3,
        "batch": 16,
        "text_key": "sentence_text",   # sentence-level labeled data uses this key
    },
}


def load_data(data_path: Path, text_key: str) -> pd.DataFrame:
    """Load a single labeled JSONL file for incremental training."""
    rows = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            # Accept either the stage-specific key or a generic "text" fallback
            text = r.get(text_key) or r.get("text", "")
            rows.append({"text": text, "labels": int(r["label"])})
    df = pd.DataFrame(rows)
    print(f"[Data] New samples: {len(df)}")
    print(f"[Data] Label distribution:\n{df['labels'].value_counts()}")
    return df


class WeightedTrainer(Trainer):
    """
    Trainer with class-weighted loss — same as in finetune_deberta.py.
    Needed because new chain data may still have label imbalance.
    """
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser(description="Incremental stacked DeBERTa update")
    parser.add_argument(
        "--stage", required=True, choices=["1", "2"],
        help="Which classifier to update: 1=chunk (stage1_chunk_classifier), 2=sentence (stage2_sentence_classifier)"
    )
    parser.add_argument("--data", required=True, help="Path to new labeled JSONL file")
    parser.add_argument(
        "--model", default=None,
        help="Path to existing model directory (default: resolved from --stage)"
    )
    parser.add_argument(
        "--output", default=None,
        help="Directory to save the updated model (default: same as --model)"
    )
    args = parser.parse_args()

    cfg = STAGE_DEFAULTS[args.stage]
    base_dir = MODULE1_DIR / "my_blockchain_classifier"

    model_dir = Path(args.model) if args.model else base_dir / cfg["subdir"]
    output_dir = Path(args.output) if args.output else model_dir

    print(f"[Stage {args.stage}] Loading from: {model_dir}")
    print(f"[Stage {args.stage}] Will save to:  {output_dir}")

    df = load_data(Path(args.data), cfg["text_key"])

    # Use a 15% validation split to monitor update quality
    train_df, val_df = train_test_split(
        df, test_size=0.15, random_state=42, stratify=df["labels"]
    )

    # Load the existing fine-tuned model — NOT the base pretrained weights (this is what makes it stacked)
    print(f"[Model] Loading existing weights from {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), num_labels=2)

    def tokenize(examples):
        return tokenizer(examples["text"], truncation=True, max_length=256)

    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True)).map(tokenize, batched=True)
    val_ds = Dataset.from_pandas(val_df.reset_index(drop=True)).map(tokenize, batched=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    counts = train_df["labels"].value_counts().to_dict()
    w1 = counts.get(0, 1) / max(counts.get(1, 1), 1)
    class_weights = torch.tensor([1.0, w1], dtype=torch.float)

    # Inherit the threshold from the existing model; fall back to stage default
    thresh_path = model_dir / "best_threshold.txt"
    if thresh_path.exists():
        with open(thresh_path, "r") as f:
            thresh = float(f.read())
        print(f"[Model] Loaded threshold: {thresh}")
    else:
        thresh = cfg["thresh"]
        print(f"[Model] best_threshold.txt not found — using stage {args.stage} default: {thresh}")

    def compute_metrics(pred):
        labels = pred.label_ids
        probs = softmax(pred.predictions, axis=1)[:, 1]
        preds = (probs >= thresh).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="binary", zero_division=0
        )
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1,
            "precision": precision,
            "recall": recall,
        }

    training_args = TrainingArguments(
        output_dir=str(output_dir / "update_logs"),
        learning_rate=1e-5,                        # Lower LR to prevent overwriting prior knowledge
        per_device_train_batch_size=cfg["batch"],
        num_train_epochs=cfg["epochs"],
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",                        # Only save once at the end (no per-epoch checkpoints)
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    print(f"[Training] Starting stacked update for stage {args.stage}...")
    trainer.train()

    # Save updated model weights back to the same directory — stacking complete
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    with open(output_dir / "best_threshold.txt", "w", encoding="utf-8") as f:
        f.write(str(thresh))

    print(f"[Done] Stacked model saved to {output_dir}")


if __name__ == "__main__":
    main()
