from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from module3.relation_classifier import relation_input_text


ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "microsoft/codebert-base"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class RelationDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer, label_to_id: dict[str, int]):
        self.rows = rows
        self.tokenizer = tokenizer
        self.label_to_id = label_to_id

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        text = row.get("relation_input_text") or relation_input_text(row)
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(self.label_to_id[str(row.get("label") or row.get("heuristic_label"))], dtype=torch.long)
        return item


def _metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    accuracy = float((preds == labels).mean())
    return {"accuracy": accuracy}


def train(rows: list[dict[str, Any]], output_dir: Path, epochs: int = 2) -> dict[str, Any]:
    labels = sorted({str(row.get("label") or row.get("heuristic_label")) for row in rows})
    label_to_id = {label: idx for idx, label in enumerate(labels)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    train_rows, eval_rows = train_test_split(
        rows,
        test_size=min(0.2, max(0.1, 64 / max(len(rows), 1))),
        random_state=42,
        stratify=[str(row.get("label") or row.get("heuristic_label")) for row in rows],
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        id2label=id_to_label,
        label2id=label_to_id,
    )

    train_ds = RelationDataset(train_rows, tokenizer, label_to_id)
    eval_ds = RelationDataset(eval_rows, tokenizer, label_to_id)

    args = TrainingArguments(
        output_dir=str(output_dir / "tmp"),
        overwrite_output_dir=True,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=epochs,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="no",
        report_to=[],
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        compute_metrics=_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()

    model_dir = output_dir / "codebert_relation_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    (model_dir / "label_map.json").write_text(json.dumps(id_to_label, indent=2), encoding="utf-8")

    payload = {
        "rows": len(rows),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "labels": labels,
        "eval_metrics": metrics,
        "model_name": MODEL_NAME,
    }
    (output_dir / "codebert_relation_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CodeBERT relation classifier for Module 3")
    parser.add_argument("--dataset", required=True, help="Path to relation_dataset.jsonl")
    parser.add_argument(
        "--artifacts-dir",
        default=str(ROOT / "module3" / "training" / "artifacts" / "codebert_relation"),
        help="Directory to write CodeBERT relation artifacts",
    )
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    rows = _read_jsonl(Path(args.dataset))
    metrics = train(rows, Path(args.artifacts_dir), epochs=args.epochs)
    print(f"[train_codebert_relation_teacher] rows={metrics['rows']} eval_accuracy={metrics['eval_metrics'].get('eval_accuracy', 0.0):.3f}")
    print(f"[train_codebert_relation_teacher] artifacts -> {args.artifacts_dir}")


if __name__ == "__main__":
    main()
