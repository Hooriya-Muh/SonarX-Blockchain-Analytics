from __future__ import annotations

import argparse
import json
from pathlib import Path

from module3.training.dataset_builder import build_dataset, write_jsonl
from module3.training.mechanism_dataset_builder import build_dataset as build_mechanism_dataset
from module3.training.relation_dataset_builder import build_dataset as build_relation_dataset
from module3.training.train_models import _save_pickle, train_route_model, train_type_model
from module3.training.train_relation_student import train_model as train_relation_model
from module3.training.train_relatedness_student import train_model as train_relatedness_model


ROOT = Path(__file__).resolve().parents[2]


def run(chains: list[str], artifacts_dir: Path) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset(chains)
    dataset_path = artifacts_dir / "dataset.jsonl"
    write_jsonl(dataset_path, dataset)

    type_artifact, type_metrics = train_type_model(dataset)
    route_artifact, route_metrics = train_route_model(dataset)
    _save_pickle(artifacts_dir / "evidence_type_model.pkl", type_artifact)
    _save_pickle(artifacts_dir / "route_model.pkl", route_artifact)

    mechanism_dataset = build_mechanism_dataset(chains)
    mechanism_dataset_path = artifacts_dir / "mechanism_dataset.jsonl"
    write_jsonl(mechanism_dataset_path, mechanism_dataset)
    mechanism_artifact, mechanism_metrics = train_relatedness_model(mechanism_dataset)
    _save_pickle(artifacts_dir / "mechanism_relatedness_model.pkl", mechanism_artifact)

    relation_dataset = build_relation_dataset(chains)
    relation_dataset_path = artifacts_dir / "relation_dataset.jsonl"
    write_jsonl(relation_dataset_path, relation_dataset)
    relation_artifact, relation_metrics = train_relation_model(relation_dataset)
    _save_pickle(artifacts_dir / "relation_model.pkl", relation_artifact)

    metrics = {
        "chains": chains,
        "rows": len(dataset),
        "type_model": type_metrics,
        "route_model": route_metrics,
        "mechanism_relatedness_model": mechanism_metrics,
        "relation_model": relation_metrics,
    }
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"[pipeline] dataset -> {dataset_path}")
    print(f"[pipeline] mechanism_dataset -> {mechanism_dataset_path}")
    print(f"[pipeline] relation_dataset -> {relation_dataset_path}")
    print(f"[pipeline] rows={len(dataset)}")
    print(f"[pipeline] type_model accuracy={type_metrics['accuracy']:.3f} macro_f1={type_metrics['macro_f1']:.3f}")
    print(f"[pipeline] route_model accuracy={route_metrics['accuracy']:.3f} macro_f1={route_metrics['macro_f1']:.3f}")
    print(f"[pipeline] mechanism_relatedness accuracy={mechanism_metrics['accuracy']:.3f} macro_f1={mechanism_metrics['macro_f1']:.3f}")
    print(f"[pipeline] relation_model accuracy={relation_metrics['accuracy']:.3f} macro_f1={relation_metrics['macro_f1']:.3f}")
    print(f"[pipeline] artifacts -> {artifacts_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end training pipeline for Module 3")
    parser.add_argument("--chains", nargs="+", required=True, help="Workspace chain names to train from")
    parser.add_argument(
        "--artifacts-dir",
        default=str(ROOT / "module3" / "training" / "artifacts"),
        help="Directory to write dataset, models, and metrics",
    )
    args = parser.parse_args()
    run(args.chains, Path(args.artifacts_dir))


if __name__ == "__main__":
    main()
