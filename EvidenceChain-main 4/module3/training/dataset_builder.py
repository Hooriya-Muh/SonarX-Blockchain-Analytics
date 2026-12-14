from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from module3.training.labels import infer_evidence_type, infer_route_label, is_docs_seeded


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "workspace"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _key(record: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(record.get("rule_id", "")),
        str(record.get("symbol", "")),
        str(record.get("file", "")),
    )


def _merge_chain_records(chain: str) -> list[dict[str, Any]]:
    docs_dir = WORKSPACE / chain / "docs"
    symbols = _read_jsonl(docs_dir / f"{chain}_symbols.jsonl")
    extractions = { _key(r): r for r in _read_jsonl(docs_dir / f"{chain}_extractions.jsonl") }
    normalized = { _key(r): r for r in _read_jsonl(docs_dir / f"{chain}_normalized.jsonl") }

    merged: list[dict[str, Any]] = []
    for sym in symbols:
        key = _key(sym)
        row = dict(sym)
        row.update(extractions.get(key, {}))
        row.update(normalized.get(key, {}))
        merged.append(row)
    return merged


def _feature_record(chain: str, record: dict[str, Any]) -> dict[str, Any]:
    evidence_type = infer_evidence_type(record)
    route_label = infer_route_label(record, evidence_type=evidence_type)
    symbol = str(record.get("symbol") or "")
    file_path = str(record.get("file") or "")
    claim_text = str(record.get("claim_text") or "")
    rule_name = str(record.get("rule_name") or "")
    raw_value = record.get("raw_value")

    return {
        "chain": chain,
        "rule_id": record.get("rule_id"),
        "claim_id": record.get("claim_id"),
        "symbol": symbol,
        "file": file_path,
        "lineage": record.get("lineage"),
        "framework": record.get("framework"),
        "candidate_source": record.get("candidate_source") or record.get("discovery_source") or record.get("label_source"),
        "docs_seeded": is_docs_seeded(record),
        "has_raw_value": raw_value is not None and str(raw_value).strip() != "",
        "raw_value": raw_value,
        "onchain_query": bool(record.get("onchain_query")),
        "symbol_verified": record.get("symbol_verified"),
        "structural_relevance": bool(record.get("structural_relevance")),
        "graph_hops": record.get("graph_hops"),
        "extraction_layer": record.get("extraction_layer"),
        "grounding_status": record.get("grounding_status"),
        "claim_text": claim_text,
        "rule_name": rule_name,
        "training_text": " ".join(
            x for x in (
                symbol,
                file_path,
                str(record.get("lineage") or ""),
                rule_name,
                claim_text,
                str(record.get("doc_ref", {}).get("evidence_text") if isinstance(record.get("doc_ref"), dict) else ""),
            ) if x
        ),
        "evidence_type_label": evidence_type,
        "route_label": route_label,
    }


def build_dataset(chains: list[str]) -> list[dict[str, Any]]:
    dataset: list[dict[str, Any]] = []
    for chain in chains:
        for record in _merge_chain_records(chain):
            dataset.append(_feature_record(chain, record))
    return dataset


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build weakly-labeled Module 3 training dataset")
    parser.add_argument("--chains", nargs="+", required=True, help="Workspace chain names to include")
    parser.add_argument(
        "--output",
        default=str(ROOT / "module3" / "training" / "artifacts" / "dataset.jsonl"),
        help="Output JSONL path",
    )
    args = parser.parse_args()

    rows = build_dataset(args.chains)
    out_path = Path(args.output)
    write_jsonl(out_path, rows)
    print(f"[dataset_builder] wrote {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()

