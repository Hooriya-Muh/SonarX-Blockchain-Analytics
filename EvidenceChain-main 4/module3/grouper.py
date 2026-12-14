"""
module3/grouper.py — hybrid symbol clustering.

Tier 1: mechanism_id via docs-linked claim ids
Tier 2: same seed_symbol
Tier 3: same pallet/module with lexical or student-relatedness support
"""

from __future__ import annotations

import re
from pathlib import Path

from relatedness_scorer import RelatednessScorer
from feature_store import GraphCodeBERTFeatureStore

try:
    from nltk.stem import PorterStemmer as _PS
    _STEMMER = _PS()
    _STEM = _STEMMER.stem
except ImportError:
    def _STEM(w: str) -> str:
        return w

_STOP: frozenset[str] = frozenset({"max", "min", "default", "current", "value", "config"})


def module_key(file_path: str) -> str:
    parts = Path(file_path).as_posix().split("/")
    if "src" in parts:
        src_idx = parts.index("src")
        if src_idx >= 3:
            return "/".join(parts[:src_idx])
    if len(parts) >= 3:
        return f"{parts[0]}/{parts[1]}/{parts[2]}"
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return parts[0] if parts else "unknown"


def _split_tokens(text: str) -> list[str]:
    text = text.replace("_", " ")
    parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", text)
    return [p.lower() for p in parts]


def _normalize_tokens(texts: list[str]) -> set[str]:
    tokens: set[str] = set()
    for text in texts:
        for tok in _split_tokens(text or ""):
            if tok not in _STOP and len(tok) > 1:
                tokens.add(_STEM(tok))
    return tokens


def _jaccard(sym_a: dict, sym_b: dict) -> float:
    a = _normalize_tokens([sym_a.get("symbol", "")])
    b = _normalize_tokens([sym_b.get("symbol", "")])
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def top_lexical_token(group: list[dict]) -> str:
    freq: dict[str, int] = {}
    for sym in group:
        for tok in _normalize_tokens([sym.get("symbol", "")]):
            freq[tok] = freq.get(tok, 0) + 1
    if not freq:
        return "unknown"
    max_count = max(freq.values())
    top = [t for t, c in freq.items() if c == max_count]
    return sorted(top)[0]


def _normalize_id(text: str) -> str:
    return re.sub(r"[^\w]+", "_", text.strip().lower()).strip("_")


def get_tier1_key(symbol: dict, claims_by_id: dict) -> str | None:
    candidate_ids = [symbol.get("primary_claim_id"), symbol.get("primary_doc_claim_id")]
    candidate_ids.extend(symbol.get("assigned_doc_claim_ids", []))
    for claim_id in candidate_ids:
        if claim_id and claim_id in claims_by_id:
            return claims_by_id[claim_id].get("mechanism_id")
    return None


def derive_mechanism_id(group: list[dict], claims_by_id: dict) -> str:
    tier1 = get_tier1_key(group[0], claims_by_id)
    if tier1:
        return tier1
    seed = group[0].get("seed_symbol")
    if seed:
        return _normalize_id(seed)
    mod = module_key(group[0].get("file") or "unknown/unknown")
    token = top_lexical_token(group)
    return _normalize_id(f"{mod}__{token}")


def build_graph_basis(group: list[dict], tier: str) -> dict:
    caller_count: dict[str, int] = {}
    for sym in group:
        seen_callers: set[str] = set()
        for edge in sym.get("call_edges", []):
            caller = edge.get("caller")
            if caller and caller not in seen_callers:
                seen_callers.add(caller)
                caller_count[caller] = caller_count.get(caller, 0) + 1
    shared = [caller for caller, count in caller_count.items() if count >= 2]
    jaccard = None
    if tier in {"lexical", "hybrid"} and len(group) >= 2:
        scores = [
            _jaccard(group[i], group[j])
            for i in range(len(group))
            for j in range(i + 1, len(group))
        ]
        jaccard = max(scores) if scores else None
    return {
        "grouping_tier": tier,
        "linked_by_call_graph": bool(shared),
        "shared_functions": list(dict.fromkeys(shared)),
        "jaccard_score": jaccard,
    }


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[rx] = ry


def _sort_group(group: list[dict]) -> list[dict]:
    def _key(sym: dict) -> tuple:
        max_score = max((lc.get("score", 0.0) for lc in sym.get("linked_claims", [])), default=0.0)
        max_score = max(max_score, max((lc.get("score", 0.0) for lc in sym.get("assigned_doc_claims", [])), default=0.0))
        return (-max_score, sym.get("symbol_id") or sym.get("symbol") or "")

    return sorted(group, key=_key)


def _split_by_coherence(
    syms: list[dict],
    store: GraphCodeBERTFeatureStore | None,
    threshold: float = 0.40,
) -> list[list[dict]]:
    """GraphCodeBERT 캐시 기반 응집도 검사. 이질 심볼을 singleton으로 분리.

    캐시 데이터가 없는 심볼은 보수적으로 그룹에 유지 (false split 방지).
    3개 미만 그룹이나 store 없으면 그대로 반환.
    """
    if store is None or len(syms) < 3:
        return [syms]

    names = [s.get("symbol", "") for s in syms]
    core: list[dict] = []
    outliers: list[dict] = []

    for i, sym in enumerate(syms):
        peers = [names[j] for j in range(len(names)) if j != i]
        sims = [store.get_pair(names[i], p) for p in peers]
        sims = [s for s in sims if s is not None]
        if not sims:
            # 캐시 없으면 판단 보류 → 그룹 유지
            core.append(sym)
            continue
        avg_sim = sum(sims) / len(sims)
        (outliers if avg_sim < threshold else core).append(sym)

    if not core:
        return [syms]

    result = [core]
    result.extend([o] for o in outliers)
    if outliers:
        outlier_names = [o.get("symbol", "?") for o in outliers]
        print(f"[grouper] coherence split: removed outliers {outlier_names} (avg_sim < {threshold})")
    return result


def group_symbols(
    symbols: list[dict],
    claims_by_id: dict,
    relatedness_scorer: RelatednessScorer | None = None,
    relatedness_threshold: float = 0.62,
    feature_store: GraphCodeBERTFeatureStore | None = None,
) -> list[dict]:
    tier1_groups: dict[str, list[dict]] = {}
    tier1_remaining: list[dict] = []
    for sym in symbols:
        key = get_tier1_key(sym, claims_by_id)
        if key:
            tier1_groups.setdefault(key, []).append(sym)
        else:
            tier1_remaining.append(sym)

    tier2_groups: dict[str, list[dict]] = {}
    tier2_remaining: list[dict] = []
    for sym in tier1_remaining:
        seed = sym.get("seed_symbol")
        if seed:
            tier2_groups.setdefault(seed, []).append(sym)
        else:
            tier2_remaining.append(sym)

    n = len(tier2_remaining)
    uf = _UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = tier2_remaining[i], tier2_remaining[j]
            file_i = si.get("file") or ""
            file_j = sj.get("file") or ""
            if not file_i or not file_j:
                continue
            if module_key(file_i) != module_key(file_j):
                continue
            lexical_score = _jaccard(si, sj)
            semantic_score = 0.0
            if relatedness_scorer is not None:
                semantic_score = relatedness_scorer.score_pair(si, sj)
            if lexical_score >= 0.5 or semantic_score >= relatedness_threshold:
                uf.union(i, j)

    tier3_groups: dict[int, list[dict]] = {}
    for i, sym in enumerate(tier2_remaining):
        tier3_groups.setdefault(uf.find(i), []).append(sym)

    result: list[dict] = []

    def _build_group(syms: list[dict], tier: str) -> dict:
        sorted_syms = _sort_group(syms)
        mech_id = derive_mechanism_id(sorted_syms, claims_by_id)
        if get_tier1_key(sorted_syms[0], claims_by_id):
            source = "claim_rule_id"
        elif sorted_syms[0].get("seed_symbol"):
            source = "seed_symbol"
        else:
            source = "module_token"

        all_claim_ids: list[str] = []
        seen_claim_ids: set[str] = set()
        for sym in sorted_syms:
            candidate_claim_ids = (
                list(sym.get("linked_claim_ids", []))
                + list(sym.get("linked_doc_claim_ids", []))
                + list(sym.get("assigned_doc_claim_ids", []))
            )
            for cid in candidate_claim_ids:
                if cid not in seen_claim_ids:
                    seen_claim_ids.add(cid)
                    all_claim_ids.append(cid)

        primary_cid = (
            sorted_syms[0].get("primary_claim_id")
            or sorted_syms[0].get("primary_doc_claim_id")
            or (sorted_syms[0].get("assigned_doc_claim_ids") or [None])[0]
        )
        origins = {sym.get("claim_origin", "code") for sym in sorted_syms}
        if any(sym.get("assigned_doc_claim_ids") or sym.get("primary_doc_claim_id") for sym in sorted_syms):
            origins.add("docs")
        if "docs" in origins and "code" in origins:
            claim_origin = "both"
        elif "docs" in origins:
            claim_origin = "docs"
        else:
            claim_origin = "code"
        frameworks = [sym.get("framework", "unknown") for sym in sorted_syms]
        framework = next((f for f in frameworks if f != "unknown"), "unknown")
        return {
            "mechanism_id": mech_id,
            "mechanism_id_source": source,
            "grouping_tier": tier,
            "symbols": sorted_syms,
            "graph_basis": build_graph_basis(sorted_syms, tier),
            "linked_claim_ids": all_claim_ids,
            "primary_claim_id": primary_cid,
            "claim_origin": claim_origin,
            "framework": framework,
        }

    for syms in tier1_groups.values():
        result.append(_build_group(syms, "claim"))
    for syms in tier2_groups.values():
        result.append(_build_group(syms, "seed"))
    for syms in tier3_groups.values():
        if len(syms) > 1:
            tier = "hybrid" if relatedness_scorer is not None else "lexical"
            # Tier 3만 coherence check 적용 (Tier 1/2는 claim/seed 기반이므로 신뢰)
            sub_groups = _split_by_coherence(syms, feature_store)
        else:
            tier = "singleton"
            sub_groups = [syms]
        for sub in sub_groups:
            sub_tier = tier if len(sub) > 1 else "singleton"
            result.append(_build_group(sub, sub_tier))

    print(f"[grouper] {len(symbols)} symbols -> {len(result)} mechanism groups")
    return result
