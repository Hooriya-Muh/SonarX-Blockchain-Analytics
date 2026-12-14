from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[2]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _safe_cv_predictions(model, X, y):
    counts = Counter(y)
    min_class = min(counts.values()) if counts else 0
    if len(counts) < 2 or min_class < 2 or len(y) < 6:
        model.fit(X, y)
        return model.predict(X), {"cv": "train_only"}
    n_splits = min(5, min_class)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    pred = cross_val_predict(model, X, y, cv=cv, method="predict")
    model.fit(X, y)
    return pred, {"cv": f"stratified_{n_splits}_fold"}


def train_model(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    X = [{k: v for k, v in row.items() if k not in {"label", "chain", "symbol_a_id", "symbol_b_id"}} for row in rows]
    y = [row["label"] for row in rows]
    model = Pipeline([
        ("vec", DictVectorizer(sparse=True)),
        ("clf", LogisticRegression(max_iter=1500, class_weight="balanced")),
    ])
    pred, meta = _safe_cv_predictions(model, X, y)
    metrics = {
        **meta,
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "label_counts": dict(Counter(y)),
    }
    return {"vectorizer_model": model}, metrics


def _save_pickle(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(obj, fh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Module 3 mechanism relatedness student model")
    parser.add_argument("--dataset", required=True, help="Path to mechanism_dataset.jsonl")
    parser.add_argument(
        "--artifacts-dir",
        default=str(ROOT / "module3" / "training" / "artifacts"),
        help="Directory to write student model and metrics",
    )
    args = parser.parse_args()
    dataset_path = Path(args.dataset)
    artifacts_dir = Path(args.artifacts_dir)
    rows = _read_jsonl(dataset_path)
    artifact, metrics = train_model(rows)
    _save_pickle(artifacts_dir / "mechanism_relatedness_model.pkl", artifact)
    (artifacts_dir / "mechanism_relatedness_metrics.json").write_text(
        json.dumps({"dataset": str(dataset_path), "rows": len(rows), **metrics}, indent=2),
        encoding="utf-8",
    )
    print(f"[train_relatedness_student] rows={len(rows)}")
    print(f"[train_relatedness_student] accuracy={metrics['accuracy']:.3f} macro_f1={metrics['macro_f1']:.3f}")
    print(f"[train_relatedness_student] artifacts -> {artifacts_dir}")


if __name__ == "__main__":
    main()
