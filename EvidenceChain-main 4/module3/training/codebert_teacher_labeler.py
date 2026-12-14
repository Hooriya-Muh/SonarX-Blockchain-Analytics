from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]

MODEL_NAME = "microsoft/codebert-base"
RELATION_DESCRIPTIONS = {
    "queried_by": "A state value is queried or read by a lookup function.",
    "initialized_in": "A state value is initialized in a setup or initialization function.",
    "updated_in": "A state value is updated or written during a function.",
    "pruned_by": "A state value is pruned or removed during a function.",
    "consulted_in": "A parameter is consulted or read inside a function.",
    "used_as_limit_for": "A parameter limits or caps how many entries or states are retained.",
    "used_as_threshold_for": "A parameter is used as a threshold or bound for a state or process.",
    "used_as_delay_for": "A parameter determines a delay, duration, or timing for a state or process.",
    "used_as_scale_for": "A parameter scales, weights, or multiplies a state or computed value.",
    "derived_from_const": "A symbol is derived from a constant or configuration source.",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _format_row(row: dict[str, Any]) -> str:
    return "\n".join([
        f"source={row.get('source', '')}",
        f"source_type={row.get('source_entity_type', '')}",
        f"source_role={row.get('source_role', '')}",
        f"target={row.get('target', '')}",
        f"target_type={row.get('target_entity_type', '')}",
        f"target_role={row.get('target_role', '')}",
        f"function={row.get('via_function', '')}",
        f"heuristic_relation={row.get('heuristic_relation', '')}",
        f"file={row.get('file', '')}",
        "operations=" + ",".join(sorted(
            key.split("::", 1)[1]
            for key, value in row.items()
            if key.startswith("op::") and value
        )),
    ])


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def _encode_texts(model, tokenizer, texts: list[str], batch_size: int = 16) -> torch.Tensor:
    embeddings: list[torch.Tensor] = []
    device = next(model.parameters()).device
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            outputs = model(**encoded)
        pooled = _mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        embeddings.append(pooled.cpu())
    return torch.cat(embeddings, dim=0)


def label_rows(rows: list[dict[str, Any]], batch_size: int = 16) -> list[dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    label_names = list(RELATION_DESCRIPTIONS.keys())
    label_texts = [RELATION_DESCRIPTIONS[name] for name in label_names]
    label_embs = _encode_texts(model, tokenizer, label_texts, batch_size=len(label_texts))
    row_embs = _encode_texts(model, tokenizer, [_format_row(row) for row in rows], batch_size=batch_size)

    labelled: list[dict[str, Any]] = []
    sims = row_embs @ label_embs.T
    for row, row_sims in zip(rows, sims):
        values = row_sims.tolist()
        best_idx = max(range(len(values)), key=lambda idx: values[idx])
        sorted_values = sorted(values, reverse=True)
        margin = sorted_values[0] - sorted_values[1] if len(sorted_values) > 1 else sorted_values[0]
        labelled.append({
            **row,
            "teacher_label": label_names[best_idx],
            "teacher_score": round(float(values[best_idx]), 6),
            "teacher_margin": round(float(margin), 6),
            "teacher_model": MODEL_NAME,
        })
    return labelled


def main() -> None:
    parser = argparse.ArgumentParser(description="Label relation dataset with CodeBERT teacher similarities")
    parser.add_argument("--dataset", required=True, help="Path to relation_dataset.jsonl")
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSONL path. Defaults to sibling relation_dataset_teacher.jsonl",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    dataset_path = Path(args.dataset)
    rows = _read_jsonl(dataset_path)
    labelled = label_rows(rows, batch_size=args.batch_size)
    out_path = Path(args.output) if args.output else dataset_path.with_name(dataset_path.stem + "_teacher.jsonl")
    _write_jsonl(out_path, labelled)
    print(f"[codebert_teacher_labeler] rows={len(labelled)} -> {out_path}")


if __name__ == "__main__":
    main()
