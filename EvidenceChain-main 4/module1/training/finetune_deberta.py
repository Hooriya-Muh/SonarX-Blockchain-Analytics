# finetune_deberta.py
# Full DeBERTa fine-tuning from the microsoft/deberta-v3-small base.
# Use this for a complete retrain across all chains, or to bootstrap a stage from scratch.
# For incremental stacked updates on new data, use update_model.py instead.
#
# --data can be either:
#   A single file:  training_data/module1_training/polkadot_labeled_docs.jsonl
#   A directory:    training_data/module1_training/
#                   -> merges ALL *_labeled_docs.jsonl files found in the directory
#
# Stage 1 (chunk classifier):
#   LR=3e-5, batch=8, epochs=8, threshold=0.35
#   Output: module1/my_blockchain_classifier/stage1_chunk_classifier/
#
# Stage 2 (sentence classifier):
#   LR=2e-5, batch=16, epochs=3, threshold=0.80
#   Output: module1/my_blockchain_classifier/stage2_sentence_classifier/
#
# Usage (chunk — stage 1, single chain):
#   python module1/training/finetune_deberta.py \
#     --stage 1 \
#     --data training_data/module1_training/polkadot_labeled_docs.jsonl
#
# Usage (chunk — stage 1, merge all chains):
#   python module1/training/finetune_deberta.py \
#     --stage 1 \
#     --data training_data/module1_training/
#
# Usage (sentence — stage 2):
#   python module1/training/finetune_deberta.py \
#     --stage 2 \
#     --data training_data/module1_training/polkadot_sentence_labels.jsonl
#
# --output defaults to the correct stage subdirectory automatically.

import argparse
import json
from pathlib import Path

import numpy as np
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
BASE_MODEL = "microsoft/deberta-v3-small"
MAX_LEN = 256

# Per-stage hyperparameters (from CLAUDE.md)
STAGE_CONFIG = {
    "1": {
        "subdir":    "stage1_chunk_classifier",
        "thresh":    0.35,
        "lr":        3e-5,
        "epochs":    8,
        "batch":     8,
        "text_key":  "chunk_text",
        "glob":      "*_labeled_docs.jsonl",
    },
    "2": {
        "subdir":    "stage2_sentence_classifier",
        "thresh":    0.80,
        "lr":        2e-5,
        "epochs":    3,
        "batch":     16,
        "text_key":  "sentence_text",
        "glob":      "*_sentence_labels.jsonl",
    },
}


def load_data(data_path: Path, text_key: str, glob: str) -> pd.DataFrame:
    """Load labeled JSONL data from a file or merge all matching files in a directory."""
    rows = []
    if data_path.is_dir():
        files = sorted(data_path.glob(glob))
        print(f"[Data] Merging {len(files)} file(s): {[f.name for f in files]}")
    else:
        files = [data_path]

    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                text = r.get(text_key) or r.get("text", "")
                rows.append({"text": text, "labels": int(r["label"])})

    df = pd.DataFrame(rows)
    print(f"[Data] Total samples: {len(df)}")
    print(f"[Data] Label distribution:\n{df['labels'].value_counts()}")
    return df


class WeightedTrainer(Trainer):
    """
    Custom Trainer that applies class-weighted CrossEntropyLoss.
    Compensates for label=0 / label=1 imbalance in document datasets.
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
    parser = argparse.ArgumentParser(description="Full DeBERTa fine-tune from base model")
    parser.add_argument(
        "--stage", required=True, choices=["1", "2"],
        help="Which classifier to train: 1=chunk (stage1_chunk_classifier), 2=sentence (stage2_sentence_classifier)"
    )
    parser.add_argument("--data", required=True, help="Path to labeled JSONL file or directory")
    parser.add_argument(
        "--base-model", default=None,
        help=f"Base model path or HuggingFace ID (default: {BASE_MODEL})"
    )
    parser.add_argument(
        "--output", default=None,
        help="Directory to save the trained model (default: resolved from --stage)"
    )
    args = parser.parse_args()

    cfg = STAGE_CONFIG[args.stage]
    base_dir = MODULE1_DIR / "my_blockchain_classifier"
    output_dir = Path(args.output) if args.output else base_dir / cfg["subdir"]
    base_model = args.base_model or BASE_MODEL

    print(f"[Stage {args.stage}] Base model: {base_model}")
    print(f"[Stage {args.stage}] Will save to: {output_dir}")
    print(f"[Stage {args.stage}] lr={cfg['lr']}, epochs={cfg['epochs']}, batch={cfg['batch']}, threshold={cfg['thresh']}")

    df = load_data(Path(args.data), cfg["text_key"], cfg["glob"])

    # Stratified split to preserve label ratio in both train and test sets
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["labels"]
    )
    print(f"[Split] Train={len(train_df)}, Test={len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=False)

    def tokenize(examples):
        return tokenizer(examples["text"], truncation=True, max_length=MAX_LEN)

    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True)).map(tokenize, batched=True)
    test_ds = Dataset.from_pandas(test_df.reset_index(drop=True)).map(tokenize, batched=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Compute class weights: w(label=1) = count(label=0) / count(label=1)
    counts = train_df["labels"].value_counts().to_dict()
    w1 = counts.get(0, 1) / max(counts.get(1, 1), 1)
    class_weights = torch.tensor([1.0, w1], dtype=torch.float)
    print(f"[Weights] class_weights: {class_weights.tolist()}")

    thresh = cfg["thresh"]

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
        output_dir=str(output_dir / "checkpoints"),
        learning_rate=cfg["lr"],
        per_device_train_batch_size=cfg["batch"],
        per_device_eval_batch_size=16,
        num_train_epochs=cfg["epochs"],
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=2)

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    print("[Training] Starting full retrain...")
    trainer.train()

    print("[Training] Final evaluation:")
    print(trainer.evaluate())

    # Save model, tokenizer, and threshold so inference scripts can load them
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    with open(output_dir / "best_threshold.txt", "w", encoding="utf-8") as f:
        f.write(str(thresh))

    print(f"[Done] Model saved to {output_dir} (threshold={thresh})")


if __name__ == "__main__":
    main()
