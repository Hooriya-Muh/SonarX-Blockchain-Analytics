from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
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
    pred = cross_val_predict(model, X, y, cv=cv)
    model.fit(X, y)
    return pred, {"cv": f"stratified_{n_splits}_fold"}


def train_type_model(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    X = [row["training_text"] for row in rows]
    y = [row["evidence_type_label"] for row in rows]
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pred, meta = _safe_cv_predictions(model, X, y)
    metrics = {
        **meta,
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "label_counts": dict(Counter(y)),
    }
    artifact = {"vectorizer_model": model}
    return artifact, metrics


def _route_features(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "symbol": row.get("symbol"),
        "file": row.get("file"),
        "lineage": row.get("lineage"),
        "framework": row.get("framework"),
        "candidate_source": row.get("candidate_source"),
        "docs_seeded": int(bool(row.get("docs_seeded"))),
        "has_raw_value": int(bool(row.get("has_raw_value"))),
        "onchain_query": int(bool(row.get("onchain_query"))),
        "structural_relevance": int(bool(row.get("structural_relevance"))),
        "graph_hops": row.get("graph_hops") or 0,
        "evidence_type_label": row.get("evidence_type_label"),
        "training_text": row.get("training_text"),
    }


def train_route_model(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    X = [_route_features(row) for row in rows]
    y = [row["route_label"] for row in rows]
    model = Pipeline([
        ("vec", DictVectorizer(sparse=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pred, meta = _safe_cv_predictions(model, X, y)
    metrics = {
        **meta,
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "label_counts": dict(Counter(y)),
    }
    artifact = {"vectorizer_model": model}
    return artifact, metrics


def _save_pickle(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(obj, fh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Module 3 weakly-supervised models")
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to dataset.jsonl produced by dataset_builder.py",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=str(ROOT / "module3" / "training" / "artifacts"),
        help="Directory to write model artifacts and metrics",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    artifacts_dir = Path(args.artifacts_dir)
    rows = _read_jsonl(dataset_path)

    type_artifact, type_metrics = train_type_model(rows)
    route_artifact, route_metrics = train_route_model(rows)

    _save_pickle(artifacts_dir / "evidence_type_model.pkl", type_artifact)
    _save_pickle(artifacts_dir / "route_model.pkl", route_artifact)
    metrics = {
        "dataset": str(dataset_path),
        "rows": len(rows),
        "type_model": type_metrics,
        "route_model": route_metrics,
    }
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"[train_models] rows={len(rows)}")
    print(f"[train_models] type_model accuracy={type_metrics['accuracy']:.3f} macro_f1={type_metrics['macro_f1']:.3f}")
    print(f"[train_models] route_model accuracy={route_metrics['accuracy']:.3f} macro_f1={route_metrics['macro_f1']:.3f}")
    print(f"[train_models] artifacts -> {artifacts_dir}")


if __name__ == "__main__":
    main()

