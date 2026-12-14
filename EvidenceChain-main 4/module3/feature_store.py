"""
module3/feature_store.py — GraphCodeBERT pair similarity 캐시.

첫 실행: relation_records에서 similarity를 harvest해 저장.
이후 실행: 캐시 hit → GPU 없이 grouper coherence check에 바로 사용.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _pair_key(name_a: str, name_b: str) -> str:
    a, b = sorted((name_a.strip(), name_b.strip()))
    return f"{a}|{b}"


class GraphCodeBERTFeatureStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._cache: dict[str, float] = {}
        if path.exists():
            try:
                self._cache = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}
        print(f"[feature_store] Loaded {len(self._cache)} cached pairs from {path.name}")

    def get_pair(self, name_a: str, name_b: str) -> float | None:
        return self._cache.get(_pair_key(name_a, name_b))

    def put_pair(self, name_a: str, name_b: str, sim: float) -> None:
        self._cache[_pair_key(name_a, name_b)] = round(sim, 6)

    def harvest_from_relations(self, relation_records: list[Any], name_map: dict[str, str]) -> int:
        """relation_records에서 graphcodebert_pair_similarity를 추출해 캐시에 추가.

        Returns: 새로 추가된 쌍의 수.
        """
        added = 0
        for rel in relation_records:
            sim = (rel.structural_features or {}).get("graphcodebert_pair_similarity")
            if sim is None:
                continue
            src_name = name_map.get(rel.src_symbol, rel.src_symbol)
            dst_name = name_map.get(rel.dst_symbol, rel.dst_symbol)
            if not src_name or not dst_name or src_name == dst_name:
                continue
            key = _pair_key(src_name, dst_name)
            if key not in self._cache:
                self._cache[key] = round(float(sim), 6)
                added += 1
        if added:
            self._persist()
        print(f"[feature_store] Harvested {added} new pairs → total {len(self._cache)}")
        return added

    def __len__(self) -> int:
        return len(self._cache)

    def _persist(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._cache, indent=None), encoding="utf-8")
