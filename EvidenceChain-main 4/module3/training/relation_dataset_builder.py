from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from module3.relation_classifier import relation_features, relation_input_text


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "workspace"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_dataset(chains: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for chain in chains:
        mechanism_path = WORKSPACE / chain / "docs" / f"{chain}_mechanism_graphs.jsonl"
        mechanisms = _read_jsonl(mechanism_path)
        for mechanism in mechanisms:
            process_by_function = {
                (process.get("functions") or [None])[0]: process
                for process in mechanism.get("processes", [])
                if process.get("functions")
            }
            for edge in mechanism.get("process_edges", []):
                label = edge.get("relation")
                if not label:
                    continue
                process = process_by_function.get(edge.get("via_function")) or {}
                row = {
                    "chain": chain,
                    "mechanism_id": mechanism.get("mechanism_id"),
                    "mechanism_name": mechanism.get("mechanism_name"),
                    "source": edge.get("from"),
                    "target": edge.get("to"),
                    "via_function": edge.get("via_function"),
                    "label": label,
                    "heuristic_label": label,
                    "source_role": edge.get("source_role") or "",
                    "target_role": edge.get("target_role") or "",
                    "source_entity_type": edge.get("from_entity_type") or "",
                    "target_entity_type": edge.get("to_entity_type") or "",
                    "file": edge.get("file") or "",
                    "function_snippet": process.get("snippet") or "",
                    "process_role": process.get("role") or "",
                    "process_operations": process.get("operations") or [],
                    **relation_features(edge),
                }
                row["relation_input_text"] = relation_input_text({
                    **edge,
                    "snippet": row.get("function_snippet"),
                })
                rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build relation training dataset from Module 3 outputs")
    parser.add_argument("--chains", nargs="+", required=True, help="Workspace chain names to include")
    parser.add_argument(
        "--output",
        default=str(ROOT / "module3" / "training" / "artifacts" / "relation_dataset.jsonl"),
        help="Output JSONL path",
    )
    args = parser.parse_args()
    rows = build_dataset(args.chains)
    out_path = Path(args.output)
    write_jsonl(out_path, rows)
    print(f"[relation_dataset_builder] wrote {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
