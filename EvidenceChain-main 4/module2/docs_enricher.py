"""
module2/docs_enricher.py — Score-based linking of code symbols to doc claims.

Adds linked_claims, linked_claim_ids, primary_claim_id to each symbol record.
Does NOT overwrite rule_id.
"""

from __future__ import annotations

import re
from pathlib import Path

try:
    from nltk.stem import PorterStemmer as _PorterStemmer
    _STEMMER = _PorterStemmer()
    _STEM = _STEMMER.stem
except ImportError:
    # Fallback: identity function
    def _STEM(w: str) -> str:
        return w


_STOP: frozenset[str] = frozenset({
    "max", "min", "default", "current", "value", "config", "get", "set",
})


# ---------------------------------------------------------------------------
# Module key helper (shared with module3/grouper.py)
# ---------------------------------------------------------------------------

def module_key(file_path: str) -> str:
    """Return the first two path segments (e.g. 'frame/staking')."""
    parts = Path(file_path).as_posix().split("/")
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return parts[0] if parts else "unknown"


# ---------------------------------------------------------------------------
# Token normalization
# ---------------------------------------------------------------------------

def _split_tokens(text: str) -> list[str]:
    """Split camelCase, snake_case, and plain text into lowercase tokens."""
    text = text.replace("_", " ")
    parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", text)
    return [p.lower() for p in parts]


def normalize_tokens(texts: list[str]) -> set[str]:
    """
    Apply shared normalization pipeline to a list of text strings.
    camelCase split → snake_case split → lowercase → stopword removal → PorterStemmer
    """
    tokens: set[str] = set()
    for text in texts:
        for tok in _split_tokens(text or ""):
            if tok not in _STOP and len(tok) > 1:
                tokens.add(_STEM(tok))
    return tokens


def tokenize_symbol(name: str) -> set[str]:
    return normalize_tokens([name])


def tokenize_seed_terms(seed_terms: list[str]) -> set[str]:
    return normalize_tokens(seed_terms)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def lexical_overlap(symbol_name: str, seed_terms: list[str]) -> float:
    """Jaccard similarity after shared PorterStemmer normalization."""
    a = tokenize_symbol(symbol_name)
    b = tokenize_seed_terms(seed_terms)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def same_pallet(symbol_file: str, module_hints: list[str]) -> bool:
    return module_key(symbol_file) in set(module_hints)


def score_claim_match(symbol: dict, claim: dict) -> float:
    """
    Score how well a symbol matches a doc claim.

    Weights:
      lexical_overlap * 0.4  — primary signal
      same_pallet     +0.3   — soft signal (cap: no false-positive boost)
      graph boost     +0.3   — amplifier when lo > 0 and graph_hops <= 2
    """
    lo = lexical_overlap(symbol.get("symbol", ""), claim.get("doc_seed_terms") or [])
    score = lo * 0.4

    hints = claim.get("module_hints") or []
    sym_file = symbol.get("file") or ""
    if hints and sym_file and same_pallet(sym_file, hints):
        score += 0.3

    # Graph boost: only amplifies existing lexical hit
    if lo > 0 and symbol.get("seed_symbol") and (symbol.get("graph_hops") or 99) <= 2:
        score += 0.3

    return score


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_LINK_THRESHOLD = 0.40
_PRIMARY_THRESHOLD = 0.65


def enrich_with_claims(
    symbols: list[dict],
    claims: list[dict],
) -> list[dict]:
    """
    For each symbol, compute score against all doc claims and attach:
      - linked_claims:    [{"claim_id": ..., "score": ...}, ...]  (score >= 0.40)
      - linked_claim_ids: [claim_id, ...]
      - primary_claim_id: best claim_id with score >= 0.65, or None

    Does NOT overwrite existing primary_claim_id set by path_a (doc-linked symbols).
    """
    enriched: list[dict] = []
    for sym in symbols:
        rec = dict(sym)

        # Doc-linked symbols from path_a already have primary_claim_id set
        if rec.get("primary_claim_id") and rec.get("claim_origin", "docs") == "docs":
            # Still compute linked_claims for completeness
            matches = _score_all(rec, claims)
            rec["linked_claims"] = matches
            rec["linked_claim_ids"] = [m["claim_id"] for m in matches]
            enriched.append(rec)
            continue

        matches = _score_all(rec, claims)
        rec["linked_claims"] = matches
        rec["linked_claim_ids"] = [m["claim_id"] for m in matches]

        # Choose primary: highest scoring claim above threshold with tie-break
        primary = _pick_primary(rec, claims, matches)
        if primary and not rec.get("primary_claim_id"):
            rec["primary_claim_id"] = primary

        enriched.append(rec)

    return enriched


def _score_all(symbol: dict, claims: list[dict]) -> list[dict]:
    """Return all claims with score >= LINK_THRESHOLD, sorted desc."""
    results = []
    for claim in claims:
        score = score_claim_match(symbol, claim)
        if score >= _LINK_THRESHOLD:
            results.append({"claim_id": claim["claim_id"], "score": round(score, 4)})
    results.sort(key=lambda x: -x["score"])
    return results


def _pick_primary(symbol: dict, claims: list[dict], matches: list[dict]) -> str | None:
    """
    Pick primary claim from matches above PRIMARY_THRESHOLD.

    Tie-break order:
    1. Score highest
    2. Same pallet / module
    3. Explicit doc_value present
    """
    candidates = [m for m in matches if m["score"] >= _PRIMARY_THRESHOLD]
    if not candidates:
        return None

    claims_by_id = {c["claim_id"]: c for c in claims}
    sym_file = symbol.get("file") or ""

    def _sort_key(m: dict) -> tuple:
        claim = claims_by_id.get(m["claim_id"], {})
        hints = claim.get("module_hints") or []
        is_same = int(hints and same_pallet(sym_file, hints))
        has_val = int(claim.get("doc_value") is not None)
        return (-m["score"], -is_same, -has_val)

    candidates.sort(key=_sort_key)
    return candidates[0]["claim_id"]
