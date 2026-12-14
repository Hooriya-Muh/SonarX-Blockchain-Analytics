from __future__ import annotations

import json
from pathlib import Path

try:
    from module2.docs_enricher import module_key, normalize_tokens
except ImportError:
    from docs_enricher import module_key, normalize_tokens


_ALIASES_RAW: dict[str, set[str]] = {
    "stake": {"bond", "bonding", "staking"},
    "bond": {"stake", "bonding", "unbond", "unbonding", "lockup"},
    "slash": {"slashing", "penalty", "equivocation", "offense", "defer"},
    "reward": {"rewards", "payout", "inflation", "issuance", "commission"},
    "fee": {"fees", "weight", "byte", "payment", "multiplier"},
    "weight": {"fee", "fees", "payment", "byte"},
    "era": {"session", "epoch", "duration"},
    "session": {"era", "epoch", "keys"},
    "validator": {"validators", "validatorset", "activation"},
    "election": {"validator", "validators", "nomination", "phragmen"},
    "governance": {"referendum", "approval", "support", "vote"},
}
_ALIASES: dict[str, set[str]] = {
    token: normalize_tokens(list(values | {token}))
    for token, values in _ALIASES_RAW.items()
}

_CONCEPT_HINTS: dict[str, set[str]] = {
    "staking": normalize_tokens(["stake", "staking", "bond", "unbond", "validator", "nominator", "era", "session", "slash", "reward", "election"]),
    "fees": normalize_tokens(["fee", "fees", "transaction", "weight", "byte", "payment", "payload"]),
    "governance": normalize_tokens(["governance", "referendum", "approval", "support", "vote"]),
    "xcm": normalize_tokens(["xcm", "bridge", "delivery", "message"]),
}
_RULE_TYPE_TO_CONCEPTS: dict[str, set[str]] = {
    "slashing": {"staking"},
    "penalty": {"staking"},
    "reward": {"staking"},
    "rewards": {"staking"},
    "consensus": {"staking"},
    "governance": {"governance"},
    "transaction": {"fees", "xcm"},
    "fees": {"fees"},
}
_CROSS_FAMILY_REJECTS: set[tuple[str, str]] = {
    ("governance", "fees"),
    ("governance", "xcm"),
    ("fees", "governance"),
    ("xcm", "governance"),
}
_GENERIC_TOKENS = normalize_tokens([
    "transaction", "transactions", "block", "runtime", "polkadot", "relay", "chain",
    "parameter", "value", "values", "dynamic", "adjustment", "mechanism", "rule",
    "calculate", "calculation", "component", "components", "tracking", "required",
    "state", "system", "based", "using", "allows", "support", "supports", "with",
    "without", "default", "minimum", "maximum", "max", "min", "size", "amount",
    "period", "duration", "update", "updates",
])
_BROAD_ANCHOR_TOKENS = normalize_tokens([
    "fee", "fees", "weight", "transaction", "validator", "validators", "stake",
    "bond", "reward", "slash", "proof", "size", "block", "era", "session",
])
_TUTORIAL_NOISE_TOKENS = normalize_tokens([
    "nodejs", "javascript", "typescript", "tsx", "npm", "papi", "polkadotjs",
    "chatgpt", "claude", "copy", "page", "markdown", "download", "interface",
    "script", "execute", "open", "view", "testnet",
])


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _symbol_tokens(symbol: dict) -> tuple[set[str], set[str], set[str]]:
    name_tokens = normalize_tokens([symbol.get("symbol", "")])
    file_tokens = normalize_tokens([
        symbol.get("file", ""),
        module_key(symbol.get("file", "")),
    ])
    text_tokens = normalize_tokens([
        symbol.get("symbol", ""),
        symbol.get("file", ""),
        symbol.get("lineage", ""),
        symbol.get("rule_name", ""),
    ])
    return name_tokens, file_tokens, text_tokens


def _claim_tokens(claim: dict) -> tuple[set[str], set[str], set[str]]:
    subject_fields = [claim.get("claim_subject", "")]
    for param in claim.get("parameters", []):
        subject_fields.append(param.get("name", ""))
    subject_tokens = normalize_tokens(subject_fields)
    rich_fields = [
        claim.get("claim_subject", ""),
        claim.get("claim_text", ""),
        claim.get("description", ""),
        claim.get("rule_name", ""),
        claim.get("mechanism_name", ""),
        claim.get("claim_object_text", ""),
        " ".join(claim.get("doc_seed_terms", [])),
        " ".join(claim.get("related_code_hint", [])),
    ]
    for param in claim.get("parameters", []):
        rich_fields.append(param.get("name", ""))
        rich_fields.append(" ".join(param.get("code_hint", [])))
    text_tokens = normalize_tokens(rich_fields)
    hint_tokens = normalize_tokens(
        list(claim.get("doc_seed_terms", []))
        + list(claim.get("related_code_hint", []))
    )
    return subject_tokens, text_tokens, hint_tokens


def _anchor_tokens(tokens: set[str]) -> set[str]:
    return {token for token in tokens if token not in _GENERIC_TOKENS and len(token) > 2}


def _identifier_key(text: str | None) -> str:
    if not text:
        return ""
    chars = [char.lower() for char in str(text) if char.isalnum()]
    return "".join(chars)


def _claim_noise_penalty(claim: dict, claim_text_tokens: set[str], claim_hint_tokens: set[str]) -> float:
    noise_hits = (claim_text_tokens | claim_hint_tokens) & _TUTORIAL_NOISE_TOKENS
    if not noise_hits:
        return 0.0
    if claim.get("needs_review"):
        return 0.2
    return 0.08


def _expand_alias_tokens(tokens: set[str]) -> set[str]:
    expanded = set(tokens)
    for token in tokens:
        expanded |= _ALIASES.get(token, set())
    return expanded


def _detect_concepts(tokens: set[str], rule_type: str | None = None) -> set[str]:
    concepts = {
        concept
        for concept, concept_tokens in _CONCEPT_HINTS.items()
        if tokens & concept_tokens
    }
    if rule_type:
        concepts |= _RULE_TYPE_TO_CONCEPTS.get(str(rule_type).lower(), set())
    return concepts


def _symbol_families(symbol: dict) -> set[str]:
    name_tokens, file_tokens, text_tokens = _symbol_tokens(symbol)
    return _detect_concepts(name_tokens | file_tokens | text_tokens, symbol.get("rule_type"))


def _claim_families(claim: dict) -> set[str]:
    subject_tokens, text_tokens, hint_tokens = _claim_tokens(claim)
    return _detect_concepts(subject_tokens | text_tokens | hint_tokens, claim.get("rule_type"))


def _path_family_hint(symbol: dict, claim: dict) -> float:
    symbol_families = _symbol_families(symbol)
    claim_families = _claim_families(claim)
    overlap = symbol_families & claim_families
    if overlap:
        return min(0.35, 0.2 + 0.05 * (len(overlap) - 1))
    if symbol_families and claim_families:
        return -0.1
    return 0.0


def _anchor_alignment(
    symbol: dict,
    claim: dict,
    symbol_name_tokens: set[str],
    symbol_file_tokens: set[str],
    claim_subject_tokens: set[str],
    claim_text_tokens: set[str],
) -> tuple[float, set[str], set[str]]:
    symbol_anchors = _anchor_tokens(symbol_name_tokens)
    claim_anchors = _anchor_tokens(claim_subject_tokens)
    text_anchors = _anchor_tokens(claim_text_tokens)

    subject_overlap = symbol_anchors & claim_anchors
    strong_subject_overlap = {token for token in subject_overlap if token not in _BROAD_ANCHOR_TOKENS}
    text_overlap = (symbol_anchors | _anchor_tokens(symbol_file_tokens)) & text_anchors
    alias_symbol_anchors = _expand_alias_tokens(symbol_anchors)
    alias_claim_anchors = _expand_alias_tokens(claim_anchors)
    alias_overlap = alias_symbol_anchors & alias_claim_anchors
    strong_alias_overlap = {token for token in alias_overlap if token not in _BROAD_ANCHOR_TOKENS}

    symbol_key = _identifier_key(symbol.get("symbol"))
    claim_subject_key = _identifier_key(claim.get("claim_subject"))
    param_keys = {
        _identifier_key(param.get("name"))
        for param in claim.get("parameters", [])
        if _identifier_key(param.get("name"))
    }
    exact_identifier_match = bool(symbol_key and (symbol_key == claim_subject_key or symbol_key in param_keys))

    score = 0.0
    if exact_identifier_match:
        score += 1.0
    elif strong_subject_overlap:
        score += 0.75
    elif subject_overlap:
        score += 0.35
    elif strong_alias_overlap:
        score += 0.45
    elif text_overlap:
        score += 0.2

    claim_families = _claim_families(claim)
    if claim_families and not subject_overlap and not alias_overlap:
        score -= 0.2

    return max(0.0, min(score, 1.0)), subject_overlap, alias_overlap


def _should_reject_low_anchor(
    symbol: dict,
    claim: dict,
    name_score: float,
    alias_score: float,
    structure_score: float,
    anchor_score: float,
) -> bool:
    claim_families = _claim_families(claim)
    if not claim_families:
        return False
    if anchor_score >= 0.45:
        return False
    if name_score >= 0.55:
        return False
    if alias_score >= 0.22 and structure_score >= 0.55:
        return False
    if structure_score >= 0.9 and claim.get("claim_subject") == symbol.get("symbol"):
        return False
    return True


def _should_reject_cross_family(symbol: dict, claim: dict) -> bool:
    symbol_families = _symbol_families(symbol)
    claim_families = _claim_families(claim)
    if not symbol_families or not claim_families:
        return False
    if symbol_families & claim_families:
        return False
    return any((claim_family, symbol_family) in _CROSS_FAMILY_REJECTS for claim_family in claim_families for symbol_family in symbol_families)


def _structure_score(symbol: dict, claim: dict, claim_tokens: set[str], file_tokens: set[str]) -> float:
    score = 0.0
    symbol_concepts = _detect_concepts(file_tokens | normalize_tokens([symbol.get("symbol", "")]), symbol.get("rule_type"))
    claim_concepts = _detect_concepts(claim_tokens, claim.get("rule_type"))

    overlap = symbol_concepts & claim_concepts
    if overlap:
        score += min(0.75, 0.4 * len(overlap))
    elif symbol_concepts and claim_concepts:
        score -= 0.2

    comparison_mode = claim.get("comparison_mode")
    raw_value = symbol.get("raw_value")
    lineage = symbol.get("lineage") or ""
    if comparison_mode == "scalar" and (raw_value is not None or lineage in {"CONFIG", "HARDCODED"}):
        score += 0.2
    if comparison_mode == "not_comparable" and lineage == "GOVERNANCE_DYNAMIC":
        score += 0.2
    if claim.get("claim_shape") == "structural_rule" and lineage == "CONFIG":
        score += 0.1
    score += _path_family_hint(symbol, claim)
    return max(0.0, min(score, 1.0))


def _score_link(symbol: dict, claim: dict) -> tuple[float, dict, list[str]]:
    if _should_reject_cross_family(symbol, claim):
        breakdown = {
            "name_score": 0.0,
            "subject_score": 0.0,
            "alias_score": 0.0,
            "structure_score": 0.0,
        }
        return 0.0, breakdown, []

    symbol_name_tokens, symbol_file_tokens, symbol_text_tokens = _symbol_tokens(symbol)
    claim_subject_tokens, claim_text_tokens, claim_hint_tokens = _claim_tokens(claim)

    name_overlap = symbol_name_tokens & claim_subject_tokens
    name_score = max(
        _jaccard(symbol_name_tokens, claim_subject_tokens),
        (len(name_overlap) / max(1, len(claim_subject_tokens))) if claim_subject_tokens else 0.0,
    )
    subject_score = max(
        _jaccard(symbol_name_tokens | symbol_file_tokens, claim_text_tokens | claim_hint_tokens),
        _jaccard(symbol_name_tokens, claim_hint_tokens),
    )

    alias_symbol_tokens = _expand_alias_tokens(symbol_name_tokens | symbol_file_tokens)
    alias_claim_tokens = _expand_alias_tokens(claim_subject_tokens | claim_text_tokens | claim_hint_tokens)
    alias_score = _jaccard(alias_symbol_tokens, alias_claim_tokens)

    structure_score = _structure_score(
        symbol=symbol,
        claim=claim,
        claim_tokens=claim_subject_tokens | claim_text_tokens | claim_hint_tokens,
        file_tokens=symbol_file_tokens | symbol_text_tokens,
    )
    anchor_score, subject_anchor_hits, alias_anchor_hits = _anchor_alignment(
        symbol=symbol,
        claim=claim,
        symbol_name_tokens=symbol_name_tokens,
        symbol_file_tokens=symbol_file_tokens,
        claim_subject_tokens=claim_subject_tokens,
        claim_text_tokens=claim_text_tokens | claim_hint_tokens,
    )
    if _should_reject_low_anchor(
        symbol=symbol,
        claim=claim,
        name_score=name_score,
        alias_score=alias_score,
        structure_score=structure_score,
        anchor_score=anchor_score,
    ):
        breakdown = {
            "name_score": round(name_score, 4),
            "subject_score": round(subject_score, 4),
            "alias_score": round(alias_score, 4),
            "structure_score": round(structure_score, 4),
            "anchor_score": round(anchor_score, 4),
        }
        return 0.0, breakdown, []
    noise_penalty = _claim_noise_penalty(claim, claim_text_tokens, claim_hint_tokens)

    final_score = (
        0.30 * name_score
        + 0.15 * subject_score
        + 0.10 * alias_score
        + 0.20 * structure_score
        + 0.25 * anchor_score
    )
    final_score -= noise_penalty

    alias_hits = sorted(
        token for token in (symbol_name_tokens | symbol_file_tokens)
        if token in _ALIASES and _ALIASES[token] & (claim_subject_tokens | claim_text_tokens | claim_hint_tokens)
    )
    alias_hits.extend(sorted(subject_anchor_hits))
    alias_hits.extend(sorted(alias_anchor_hits))
    alias_hits = sorted(set(alias_hits))
    breakdown = {
        "name_score": round(name_score, 4),
        "subject_score": round(subject_score, 4),
        "alias_score": round(alias_score, 4),
        "structure_score": round(structure_score, 4),
        "anchor_score": round(anchor_score, 4),
    }
    return round(max(0.0, final_score), 4), breakdown, alias_hits


def _match_explanation(symbol: dict, claim: dict, breakdown: dict, alias_hits: list[str]) -> str:
    parts: list[str] = []
    if breakdown["name_score"] > 0:
        parts.append("name overlap")
    if breakdown["subject_score"] > 0:
        parts.append("claim text overlap")
    if breakdown["alias_score"] > 0 and alias_hits:
        parts.append(f"alias bridge via {', '.join(alias_hits[:3])}")
    if breakdown["structure_score"] > 0:
        parts.append(f"structure match in {module_key(symbol.get('file', ''))}")
    if not parts:
        parts.append("weak fallback match")
    return "; ".join(parts)


def link_doc_claims_to_code(
    code_symbols: list[dict],
    doc_claims: list[dict],
    link_threshold: float = 0.20,
    primary_threshold: float = 0.32,
    ambiguity_margin: float = 0.03,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Link doc claims onto code-first symbols.

    Returns
    -------
    (linked_symbols, linked_doc_claims, docs_only_claims)
    """
    claim_matches: dict[str, list[dict]] = {claim["claim_id"]: [] for claim in doc_claims}
    raw_symbol_records: list[dict] = []

    for symbol in code_symbols:
        matches = []
        for claim in doc_claims:
            score, breakdown, alias_hits = _score_link(symbol, claim)
            if score >= link_threshold:
                match = {
                    "claim_id": claim["claim_id"],
                    "score": score,
                    "breakdown": breakdown,
                    "alias_hits": alias_hits,
                    "match_explanation": _match_explanation(symbol, claim, breakdown, alias_hits),
                }
                matches.append(match)
                claim_matches[claim["claim_id"]].append({
                    **match,
                    "symbol_id": symbol.get("symbol_id"),
                    "symbol": symbol.get("symbol"),
                    "file": symbol.get("file"),
                    "line": symbol.get("line"),
                    "raw_value": symbol.get("raw_value"),
                    "lineage": symbol.get("lineage"),
                    "framework": symbol.get("framework"),
                    "claim_origin": symbol.get("claim_origin"),
                    "candidate_source": symbol.get("candidate_source"),
                })

        matches.sort(key=lambda item: -item["score"])
        ambiguity = None
        if len(matches) >= 2 and (matches[0]["score"] - matches[1]["score"]) < ambiguity_margin:
            ambiguity = {
                "top_claim_id": matches[0]["claim_id"],
                "runner_up_claim_id": matches[1]["claim_id"],
                "score_gap": round(matches[0]["score"] - matches[1]["score"], 4),
            }

        raw_symbol_records.append({
            **symbol,
            "linked_doc_claims": matches,
            "linked_doc_claim_ids": [match["claim_id"] for match in matches],
            "primary_doc_claim_id": None,
            "doc_link_ambiguity": ambiguity,
            "assigned_doc_claim_ids": [],
            "assigned_doc_claims": [],
        })

    symbol_index = {symbol["symbol_id"]: idx for idx, symbol in enumerate(raw_symbol_records)}
    docs_with_match: set[str] = set()
    linked_doc_claims: list[dict] = []

    for claim in doc_claims:
        candidates = claim_matches.get(claim["claim_id"], [])
        candidates.sort(key=lambda item: -item["score"])
        if not candidates or candidates[0]["score"] < primary_threshold:
            continue
        if len(candidates) >= 2 and (candidates[0]["score"] - candidates[1]["score"]) < ambiguity_margin:
            continue

        best = candidates[0]
        docs_with_match.add(claim["claim_id"])
        idx = symbol_index[best["symbol_id"]]
        raw_symbol_records[idx]["assigned_doc_claim_ids"].append(claim["claim_id"])
        raw_symbol_records[idx]["assigned_doc_claims"].append({
            "claim_id": claim["claim_id"],
            "score": best["score"],
            "breakdown": best["breakdown"],
            "alias_hits": best["alias_hits"],
            "match_explanation": best["match_explanation"],
        })
        if raw_symbol_records[idx]["primary_doc_claim_id"] is None:
            raw_symbol_records[idx]["primary_doc_claim_id"] = claim["claim_id"]

        linked_doc_claims.append({
            **claim,
            "matched_symbol_id": best.get("symbol_id"),
            "matched_symbol": best.get("symbol"),
            "matched_file": best.get("file"),
            "matched_line": best.get("line"),
            "matched_raw_value": best.get("raw_value"),
            "matched_lineage": best.get("lineage"),
            "matched_framework": best.get("framework"),
            "matched_claim_origin": best.get("claim_origin"),
            "matched_candidate_source": best.get("candidate_source"),
            "link_score": best.get("score"),
            "link_breakdown": best.get("breakdown"),
            "alias_hits": best.get("alias_hits", []),
            "match_explanation": best.get("match_explanation"),
        })

    docs_only_claims = [claim for claim in doc_claims if claim["claim_id"] not in docs_with_match]
    return raw_symbol_records, linked_doc_claims, docs_only_claims


def save_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
