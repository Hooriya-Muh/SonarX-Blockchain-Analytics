from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

MODULE5_DIR = Path(__file__).resolve().parent
ROOT = MODULE5_DIR.parent
WORKSPACE = ROOT / "workspace"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module5.preview_mechanism import match_summary_to_normalized


def _read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _summary_claim_ids(summary: dict) -> list[str]:
    return [
        str(claim_id)
        for claim_id in (summary.get("rule_alignment") or {}).get("linked_claim_ids", []) or []
        if claim_id
    ]


def _claim_text(claim: dict) -> str | None:
    return claim.get("claim_text") or claim.get("evidence_text")


_SYMBOL_TOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|\d+")
_GENERIC_CLAIM_TOKENS = {
    "config",
    "configuration",
    "parameter",
    "runtime",
    "state",
    "value",
    "rule",
    "effect",
    "update",
    "updates",
    "invariant",
}
_MOJIBAKE_REPLACEMENTS = {
    "â‰¤": "≤",
    "â‰¥": "≥",
    "â†’": "→",
    "Â¶": "¶",
    "Â§": "§",
}


def _clean_text(value: object) -> str:
    text = "" if value is None else str(value)
    if any(marker in text for marker in ("â", "Â", "Ã")):
        try:
            repaired = text.encode("latin-1").decode("utf-8")
            if repaired:
                text = repaired
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    for bad, good in _MOJIBAKE_REPLACEMENTS.items():
        text = text.replace(bad, good)
    return text


def _direct_code_evidence(summary: dict) -> list[dict]:
    return [
        item
        for item in summary.get("evidence", []) or []
        if not _clean_text(item.get("why")).lower().startswith("structural context:")
    ]


def _contextual_code_evidence(summary: dict) -> list[dict]:
    return [
        item
        for item in summary.get("evidence", []) or []
        if _clean_text(item.get("why")).lower().startswith("structural context:")
    ]


def _symbol_tokens(symbol: str) -> set[str]:
    tokens: set[str] = set()
    for part in _SYMBOL_TOKEN_RE.findall(_clean_text(symbol).replace("_", " ")):
        lowered = part.lower()
        if len(lowered) < 3:
            continue
        if lowered.endswith("s") and len(lowered) > 4:
            lowered = lowered[:-1]
        tokens.add(lowered)
    return tokens


def _summary_symbol_names(summary: dict) -> set[str]:
    names = {
        _clean_text(item.get("name"))
        for item in summary.get("symbols", []) or []
        if item.get("name")
    }
    left, right, _ = _parse_title(_clean_text(summary.get("title", "")))
    for name in (left, right):
        if name:
            names.add(_clean_text(name))
    return {name for name in names if name}


def _normalized_symbol_names(normalized: dict) -> set[str]:
    names: set[str] = set()
    for bucket in ("parameter_values", "runtime_state_values", "structural_summaries"):
        for item in normalized.get(bucket, []) or []:
            if item.get("symbol"):
                names.add(_clean_text(item.get("symbol")))
    for flow in normalized.get("data_flow", []) or []:
        if flow.get("from"):
            names.add(_clean_text(flow.get("from")))
        if flow.get("to"):
            names.add(_clean_text(flow.get("to")))
    return names


def _filter_normalized_to_mechanism(summary: dict, normalized: dict) -> dict:
    if not normalized:
        return {}
    relevant_symbols = _summary_symbol_names(summary)
    scoped = dict(normalized)
    scoped["parameter_values"] = [
        item for item in normalized.get("parameter_values", []) or []
        if _clean_text(item.get("symbol")) in relevant_symbols
    ]
    scoped["runtime_state_values"] = [
        item for item in normalized.get("runtime_state_values", []) or []
        if _clean_text(item.get("symbol")) in relevant_symbols
    ]
    scoped["structural_summaries"] = [
        item for item in normalized.get("structural_summaries", []) or []
        if _clean_text(item.get("symbol")) in relevant_symbols
    ]
    scoped["data_flow"] = [
        item
        for item in normalized.get("data_flow", []) or []
        if _clean_text(item.get("from")) in relevant_symbols or _clean_text(item.get("to")) in relevant_symbols
    ]
    return scoped


def _score_summary_to_normalized(summary: dict, normalized: dict) -> tuple[int, int, int, int, int, int, int] | None:
    summary_claims = set(_summary_claim_ids(summary))
    normalized_claims = {
        str(claim_id)
        for claim_id in normalized.get("linked_claim_ids", []) or []
        if claim_id
    }
    claim_overlap = len(summary_claims & normalized_claims)
    if claim_overlap == 0:
        return None

    summary_symbols = _summary_symbol_names(summary)
    normalized_symbols = _normalized_symbol_names(normalized)
    symbol_overlap = len(summary_symbols & normalized_symbols)
    scoped = _filter_normalized_to_mechanism(summary, normalized)
    direct_code_hits = sum(
        1 for item in scoped.get("parameter_values", []) or []
        if item.get("code_value") is not None
    )
    direct_onchain_hits = sum(
        1 for item in scoped.get("runtime_state_values", []) or []
        if item.get("onchain_value") is not None
    )
    data_flow_hits = len(scoped.get("data_flow", []) or [])
    primary_claim_id = str((summary.get("rule_alignment") or {}).get("primary_claim_id") or "")
    primary_claim_match = 1 if primary_claim_id and primary_claim_id in normalized_claims else 0
    exact_symbol_match = 1 if summary_symbols and summary_symbols <= normalized_symbols else 0
    claim_delta = -abs(len(summary_claims) - len(normalized_claims))
    return (
        symbol_overlap,
        data_flow_hits,
        direct_code_hits + direct_onchain_hits,
        exact_symbol_match,
        primary_claim_match,
        claim_overlap,
        claim_delta,
    )


def _match_summary_to_normalized(summary: dict, normalized_records: list[dict]) -> tuple[dict | None, tuple | None]:
    best_record: dict | None = None
    best_score: tuple | None = None
    for normalized in normalized_records:
        score = _score_summary_to_normalized(summary, normalized)
        if score is None:
            continue
        if best_score is None or score > best_score:
            best_record = normalized
            best_score = score
    if best_record is not None:
        return best_record, best_score
    return match_summary_to_normalized(summary, normalized_records)


def _claim_relevance_score(summary: dict, claim_id: str, claim: dict) -> int:
    text = " ".join(
        part
        for part in (
            _clean_text(claim.get("rule_id")),
            _clean_text(_claim_text(claim)),
        )
        if part
    ).lower()
    if not text:
        return 0
    summary_symbols = _summary_symbol_names(summary)
    text_tokens = {
        token[:-1] if token.endswith("s") and len(token) > 4 else token
        for token in re.findall(r"[a-z0-9]+", text)
    }
    exact_mentions = 0
    matched_tokens: set[str] = set()
    for symbol in summary_symbols:
        useful_tokens = {
            token for token in _symbol_tokens(symbol)
            if token not in _GENERIC_CLAIM_TOKENS
        }
        if len(useful_tokens) > 1 and symbol.lower() in text:
            exact_mentions += 1
        matched_tokens.update(token for token in useful_tokens if token in text_tokens)
    token_hits = len(matched_tokens)
    primary_claim_id = str((summary.get("rule_alignment") or {}).get("primary_claim_id") or "")
    primary_bonus = 1 if primary_claim_id and claim_id == primary_claim_id else 0
    doc_value_bonus = 1 if claim.get("doc_value") is not None else 0
    return (exact_mentions * 4) + min(token_hits, 4) + primary_bonus + doc_value_bonus


def _scope_claims(summary: dict, claims_by_id: dict[str, dict]) -> dict[str, list[dict] | dict | None]:
    direct_claims: list[dict] = []
    contextual_claims: list[dict] = []
    primary_claim_id = str((summary.get("rule_alignment") or {}).get("primary_claim_id") or "")

    for claim_id in _summary_claim_ids(summary):
        claim = claims_by_id.get(claim_id)
        if not claim:
            continue
        score = _claim_relevance_score(summary, claim_id, claim)
        record = {
            "artifact": "polkadot_all_claims.jsonl",
            "claim_id": claim_id,
            "rule_id": _clean_text(claim.get("rule_id")),
            "text": _clean_text(_claim_text(claim)),
            "doc_value": claim.get("doc_value"),
            "doc_unit": claim.get("doc_unit"),
            "relevance_score": score,
        }
        if score >= 3:
            direct_claims.append(record)
        elif claim_id == primary_claim_id or score >= 1:
            contextual_claims.append(record)

    direct_claims.sort(key=lambda item: (-int(item.get("relevance_score", 0)), str(item.get("claim_id"))))
    contextual_claims.sort(key=lambda item: (-int(item.get("relevance_score", 0)), str(item.get("claim_id"))))

    primary_claim = next((item for item in direct_claims if item.get("claim_id") == primary_claim_id), None)
    if primary_claim is None:
        primary_claim = next((item for item in contextual_claims if item.get("claim_id") == primary_claim_id), None)
    if primary_claim is None and direct_claims:
        primary_claim = direct_claims[0]

    for bucket in (direct_claims, contextual_claims):
        for item in bucket:
            item.pop("relevance_score", None)

    return {
        "primary_claim": primary_claim,
        "direct_claims": direct_claims[:5],
        "contextual_claims": contextual_claims[:3],
    }


def _compute_coverage(summary: dict, normalized: dict, claim_scope: dict) -> str:
    has_doc = bool(claim_scope.get("direct_claims"))
    has_code = bool(_direct_code_evidence(summary)) or any(
        item.get("code_value") is not None for item in normalized.get("parameter_values", []) or []
    )
    has_onchain = any(
        item.get("onchain_value") is not None for item in normalized.get("runtime_state_values", []) or []
    )
    if has_doc and has_code and has_onchain:
        return "docs-code-onchain"
    if has_doc and has_code:
        return "docs-code"
    if has_doc and has_onchain:
        return "docs-onchain"
    if has_code:
        return "code-only"
    return "unknown"


def _flow_meta(mechanism_id: str) -> dict[str, str]:
    # Participation and Safety Controls:
    # validator/nominator eligibility caps, bond requirements, safety invariants
    if mechanism_id in {
        "mech_000011",  # MaxValidatorsCount bounds Validators
        "mech_000012",  # MinValidatorBond bounds Validators
        "mech_000016",  # MaxNominatorsCount bounds Nominators
        "mech_000017",  # MinNominatorBond bounds Nominators
        "mech_000018",  # SlashDeferDuration <= BondingDuration invariant
        "mech_000019",  # BondingDuration <= NominatorFastUnbondDuration invariant
        "mech_000026",  # MaxValidatorSet <= ValidatorCount invariant
        "mech_000035",  # MaxPoolMembers bounds PoolMembers
        "mech_000041",  # MaxSetIdSessionEntries guards SetIdSession
    }:
        return {
            "flow_id": "participation_and_safety_controls",
            "flow_title": "Participation and Safety Controls",
            "flow_summary": (
                "These mechanisms decide who may participate, how large key staking sets may grow, "
                "and which starting conditions the chain refuses to violate."
            ),
        }

    # Time and Configuration Progression:
    # epoch/slot/era time progression, staged config state transitions
    if mechanism_id in {
        "mech_000001",  # EpochLength bounds CurrentSlot
        "mech_000002",  # EpochDuration bounds CurrentSlot
        "mech_000013",  # Validators updates ForceEra
        "mech_000027",  # PendingEpochConfigChange updates EpochConfig
        "mech_000028",  # EpochLength guards GenesisSlot
        "mech_000029",  # NextEpochConfig updates PendingEpochConfigChange
        "mech_000030",  # EpochLength updates EpochIndex
        "mech_000031",  # EpochIndex updates CurrentSlot
        "mech_000032",  # EpochDuration guards EpochIndex
        "mech_000045",  # EpochDuration configures SkippedEpochs
        "mech_000046",  # EpochDuration configures EpochIndex
        "mech_000047",  # EpochDuration bounds EpochIndex
        "mech_000048",  # NextEpochConfig updates EpochIndex
        "mech_000049",  # EpochDuration configures EpochStart
        "mech_000050",  # EpochDuration configures EpochConfig
        "mech_000051",  # NextEpochConfig updates EpochConfig
        "mech_000052",  # EpochDuration configures NextEpochConfig
        "mech_000053",  # GenesisSlot updates CurrentSlot
        "mech_000054",  # SlotDuration guards CurrentSlot
        "mech_000055",  # SlotDuration configures CurrentSlot
    }:
        return {
            "flow_id": "time_and_configuration_progression",
            "flow_title": "Time and Configuration Progression",
            "flow_summary": (
                "These mechanisms show how time, sessions, and staged configuration changes move through the runtime "
                "instead of being handled by a single counter."
            ),
        }

    # Historical Data Retention and Cleanup:
    # era pruning, old record removal
    if mechanism_id in {
        "mech_000020",  # EraPruningState prunes ErasValidatorPrefs
        "mech_000021",  # EraPruningState prunes ErasRewardPoints
        "mech_000022",  # EraPruningState prunes ErasValidatorReward
        "mech_000023",  # EraPruningState prunes ErasStakersOverview
        "mech_000024",  # EraPruningState guards ClaimedRewards
        "mech_000025",  # EraPruningState guards ValidatorSlashInEra
    }:
        return {
            "flow_id": "historical_data_retention_and_cleanup",
            "flow_title": "Historical Data Retention and Cleanup",
            "flow_summary": (
                "These mechanisms explain how the chain keeps historical era data long enough to be useful, "
                "then removes or blocks stale records before they grow without limit."
            ),
        }

    return {
        "flow_id": "pools_payouts_and_operational_updates",
        "flow_title": "Pools, Payouts, and Operational Updates",
        "flow_summary": (
            "These mechanisms cover practical runtime updates around rewards, pools, treasury spending, "
            "slot leases, and related operational state changes."
        ),
    }


def _parse_title(title: str) -> tuple[str | None, str | None, str]:
    if " ≤ " in title:
        left, right = title.split(" ≤ ", 1)
        right = right.replace(" invariant", "")
        return left.strip(), right.strip(), "invariant"
    for marker, relation in (
        (" bounds ", "bounds"),
        (" updates ", "updates"),
        (" prunes ", "prunes"),
        (" guards ", "guards"),
        (" configures ", "configures"),
    ):
        if marker in title:
            left, right = title.split(marker, 1)
            return left.strip(), right.strip(), relation
    return None, None, "generic"


def _plain_explanation(summary: dict) -> str:
    title = str(summary.get("title", ""))
    mechanism_type = str(summary.get("mechanism_type", ""))
    left, right, relation = _parse_title(title)

    if relation == "invariant" and left and right:
        return (
            f"This is a startup safety rule. In plain English, the chain expects `{left}` to stay at or below "
            f"`{right}` before it treats the configuration as valid."
        )
    if relation == "bounds" and left and right:
        return (
            f"This mechanism acts like a gate. The chain checks `{right}` against the limit `{left}` "
            "before it allows the next step to proceed."
        )
    if relation == "guards" and left and right:
        return (
            f"This mechanism is a pre-check. The chain uses `{left}` to decide whether it is safe "
            f"to use or continue with `{right}`."
        )
    if relation == "updates" and left and right:
        return (
            f"This mechanism shows that `{left}` helps drive changes in `{right}`. "
            "In other words, one runtime value is directly tied to another value moving forward."
        )
    if relation == "prunes" and left and right:
        return (
            f"This mechanism removes old `{right}` data under the control of `{left}`. "
            "Its job is to stop historical records from growing forever."
        )
    if relation == "configures" and left and right:
        return (
            f"This mechanism turns the setting `{left}` into live runtime behavior by shaping `{right}`."
        )

    summary_text = str(summary.get("summary") or "")
    if mechanism_type == "era_data_lifecycle":
        return (
            "This mechanism is part of the chain's record-keeping process. "
            f"{summary_text}"
        )
    return summary_text or "This mechanism describes a confirmed structural relationship in the runtime."


def _why_it_matters(summary: dict, flow_title: str) -> str:
    mechanism_type = str(summary.get("mechanism_type", ""))
    if mechanism_type in {"safety_invariant", "eligibility_guard"}:
        return (
            "It matters because the chain is not open-ended: it uses explicit checks to prevent unsafe, oversized, "
            "or ineligible state from being accepted."
        )
    if mechanism_type in {"trigger_flow", "config_to_runtime_effect"}:
        return (
            "It matters because it shows how one part of the protocol causes another part to move. "
            "For a non-specialist reader, this is the difference between a static setting and an active operating rule."
        )
    if mechanism_type == "era_data_lifecycle":
        return (
            "It matters because blockchains accumulate history. Without explicit cleanup and retention rules, "
            "old era data would keep growing and become harder to manage."
        )
    return f"It matters because it is part of the chain's `{flow_title}` flow."


def _technical_summary(summary: dict, normalized: dict) -> str:
    symbols = [item.get("name") for item in summary.get("symbols", []) or [] if item.get("name")]
    relation_names = [item.get("relation") for item in summary.get("relations", []) or [] if item.get("relation")]
    verification = (normalized.get("verification_summary") or {}).get("status", "unmatched")
    evidence = summary.get("evidence", []) or []
    first_span = None
    if evidence:
        first = evidence[0]
        file_name = str(first.get("file", "")).replace("\\", "/")
        first_span = f"{file_name}:{first.get('start_line')}"

    parts = []
    if symbols:
        parts.append(f"Key symbols: {', '.join(f'`{symbol}`' for symbol in symbols[:4])}.")
    if relation_names:
        parts.append(f"Observed relations: {', '.join(f'`{name}`' for name in relation_names[:3])}.")
    if first_span:
        parts.append(f"Primary code evidence appears at `{first_span}`.")
    parts.append(f"Current verification status: `{verification}`.")
    return " ".join(parts)


def _parse_title(title: str) -> tuple[str | None, str | None, str]:
    title = _clean_text(title)
    if " ≤ " in title:
        left, right = title.split(" ≤ ", 1)
        right = right.replace(" invariant", "")
        return left.strip(), right.strip(), "invariant"
    for marker, relation in (
        (" bounds ", "bounds"),
        (" updates ", "updates"),
        (" prunes ", "prunes"),
        (" guards ", "guards"),
        (" configures ", "configures"),
    ):
        if marker in title:
            left, right = title.split(marker, 1)
            return left.strip(), right.strip(), relation
    return None, None, "generic"


def _plain_explanation(summary: dict) -> str:
    title = _clean_text(summary.get("title", ""))
    mechanism_type = str(summary.get("mechanism_type", ""))
    left, right, relation = _parse_title(title)

    if relation == "invariant" and left and right:
        return (
            f"Before the chain accepts this configuration, it checks that `{left}` is not larger than `{right}`. "
            "Think of it as a sanity check that keeps two related waiting periods or limits in sync."
        )
    if relation == "bounds" and left and right:
        return (
            f"`{left}` works as a ceiling or floor for `{right}`. "
            "If the live runtime state would violate that limit, the runtime stops the move instead of accepting it."
        )
    if relation == "guards" and left and right:
        return (
            f"The runtime looks at `{left}` before it trusts or continues with `{right}`. "
            "This is the kind of pre-check that prevents an unsafe path from progressing."
        )
    if relation == "updates" and left and right:
        return (
            f"This path shows `{left}` participating in changes to `{right}`. "
            "For a new reader, that means the symbol is not just stored data; it helps drive live runtime behavior."
        )
    if relation == "prunes" and left and right:
        return (
            f"`{left}` tells the chain when older `{right}` entries can be removed. "
            "That keeps historical data useful without letting it accumulate forever."
        )
    if relation == "configures" and left and right:
        return (
            f"`{left}` is a configuration knob whose effect shows up in `{right}` at runtime. "
            "It connects a static setting to behavior that operators or users can actually observe."
        )

    summary_text = _clean_text(summary.get("summary") or "")
    if mechanism_type == "era_data_lifecycle":
        return f"This mechanism is part of the chain's record-keeping process. {summary_text}"
    return summary_text or "This mechanism describes a confirmed structural relationship inside the runtime."


def _why_it_matters(summary: dict, flow_title: str) -> str:
    mechanism_type = str(summary.get("mechanism_type", ""))
    title = _clean_text(summary.get("title", ""))
    left, right, relation = _parse_title(title)

    if mechanism_type in {"safety_invariant", "eligibility_guard"}:
        if left and right:
            return (
                f"`{left}` acts as a hard constraint on `{right}`. "
                f"The chain enforces this at the configuration layer — it cannot be bypassed "
                f"without an explicit runtime override."
            )
        return (
            "The chain enforces this as a configuration-layer boundary. "
            "Violating it requires an explicit runtime override, not just an operational change."
        )
    if mechanism_type in {"trigger_flow", "config_to_runtime_effect"}:
        if left and right:
            return (
                f"This is where `{left}` translates from a static setting into live behavior in `{right}`. "
                f"For an operator or auditor, it identifies which configuration knob actually drives this part of the protocol."
            )
        return (
            "This is one of the places where a static configuration becomes active runtime behavior. "
            "It identifies which value actually drives this part of the protocol forward."
        )
    if mechanism_type == "era_data_lifecycle":
        if left and right:
            return (
                f"Historical `{right}` records are bounded by `{left}`. "
                f"Without this rule, old era data would accumulate indefinitely and storage costs would grow unchecked."
            )
        return "Explicit cleanup rules keep old era data from accumulating beyond its useful window."
    return f"This is a concrete control inside the chain's `{flow_title}` flow, grounded in observed code and on-chain evidence."


def _technical_summary(summary: dict, normalized: dict) -> str:
    symbols = [_clean_text(item.get("name")) for item in summary.get("symbols", []) or [] if item.get("name")]
    relation_names = [item.get("relation") for item in summary.get("relations", []) or [] if item.get("relation")]
    verification = (normalized.get("verification_summary") or {}).get("status", "unmatched")
    evidence = _direct_code_evidence(summary)
    first_span = None
    if evidence:
        first = evidence[0]
        file_name = str(first.get("file", "")).replace("\\", "/")
        first_span = f"{file_name}:{first.get('start_line')}"

    code_value_count = sum(
        1 for item in normalized.get("parameter_values", []) or []
        if item.get("code_value") is not None
    )
    onchain_value_count = sum(
        1 for item in normalized.get("runtime_state_values", []) or []
        if item.get("onchain_value") is not None
    )

    parts = []
    if symbols:
        parts.append(f"Key symbols: {', '.join(f'`{symbol}`' for symbol in symbols[:4])}.")
    if relation_names:
        parts.append(f"Observed relations: {', '.join(f'`{name}`' for name in relation_names[:3])}.")
    if first_span:
        parts.append(f"Primary code evidence appears at `{first_span}`.")
    parts.append(
        f"Mechanism-specific scalar support: `{code_value_count}` code value(s), `{onchain_value_count}` on-chain value(s)."
    )
    parts.append(f"Current verification status: `{verification}`.")
    return " ".join(parts)


def _build_inputs(summary: dict, normalized: dict) -> tuple[list[dict], list[dict], list[dict]]:
    symbols = summary.get("symbols", []) or []
    title = str(summary.get("title", ""))
    left, right, relation = _parse_title(title)
    symbol_map = {str(item.get("name")): item for item in symbols if item.get("name")}

    inputs: list[dict] = []
    guards: list[dict] = []
    state_updates: list[dict] = []

    code_values = {
        str(item.get("symbol")): item
        for item in normalized.get("parameter_values", []) or []
        if item.get("symbol")
    }
    onchain_values = {
        str(item.get("symbol")): item
        for item in normalized.get("runtime_state_values", []) or []
        if item.get("symbol")
    }

    if relation == "invariant" and left and right:
        for name in (left, right):
            symbol = symbol_map.get(name, {"name": name, "role": "config_parameter"})
            code_item = code_values.get(name, {})
            inputs.append(
                {
                    "name": name,
                    "role": symbol.get("role"),
                    "kind": "configuration",
                    "confirmed_code_value": code_item.get("code_value"),
                    "unit": None,
                }
            )
        guards.append(
            {
                "name": title,
                "role": "safety_rule",
                "guard_relation": "must_not_exceed",
                "notes": summary.get("summary"),
            }
        )
        return inputs, guards, state_updates

    if left:
        left_role = symbol_map.get(left, {}).get("role")
        left_kind = "configuration" if left_role in {"config_parameter", "threshold_or_bound"} else "runtime_state"
        code_item = code_values.get(left, {})
        onchain_item = onchain_values.get(left, {})
        inputs.append(
            {
                "name": left,
                "role": left_role,
                "kind": left_kind,
                "confirmed_code_value": code_item.get("code_value"),
                "confirmed_onchain_value": onchain_item.get("onchain_value"),
                "unit": None,
            }
        )
    if right:
        target_role = symbol_map.get(right, {}).get("role")
        onchain_item = onchain_values.get(right, {})
        target = {
            "name": right,
            "role": target_role,
            "unit": None,
        }
        if relation in {"bounds", "guards"}:
            target["guard_relation"] = relation
            target["confirmed_onchain_value"] = onchain_item.get("onchain_value")
            guards.append(target)
        else:
            target["update_relation"] = relation
            target["confirmed_onchain_value"] = onchain_item.get("onchain_value")
            state_updates.append(target)

    return inputs, guards, state_updates


def _build_confirmed_values(summary: dict, normalized: dict) -> list[dict]:
    symbol_names = {
        str(item.get("name"))
        for item in summary.get("symbols", []) or []
        if item.get("name")
    }
    values: list[dict] = []
    seen: set[tuple[str, str, object]] = set()

    for item in normalized.get("parameter_values", []) or []:
        symbol = item.get("symbol")
        code_value = item.get("code_value")
        if symbol not in symbol_names or code_value is None:
            continue
        key = (str(symbol), "code", code_value)
        if key in seen:
            continue
        seen.add(key)
        values.append(
            {
                "item": symbol,
                "source": "code",
                "value": code_value,
                "unit": None,
                "status": "confirmed",
            }
        )

    for item in normalized.get("runtime_state_values", []) or []:
        symbol = item.get("symbol")
        onchain_value = item.get("onchain_value")
        if symbol not in symbol_names or onchain_value is None:
            continue
        key = (str(symbol), "onchain", onchain_value)
        if key in seen:
            continue
        seen.add(key)
        values.append(
            {
                "item": symbol,
                "source": "onchain",
                "value": onchain_value,
                "unit": None,
                "status": "confirmed",
            }
        )

    if not values:
        for item in (normalized.get("runtime_state_values", []) or [])[:2]:
            if item.get("onchain_value") is None:
                continue
            key = (str(item.get("symbol")), "onchain", item.get("onchain_value"))
            if key in seen:
                continue
            seen.add(key)
            values.append(
                {
                    "item": item.get("symbol"),
                    "source": "onchain",
                    "value": item.get("onchain_value"),
                    "unit": None,
                    "status": "contextual_support",
                }
            )
            if len(values) >= 2:
                break

    return values


def _build_limitations(summary: dict, normalized: dict, matched: bool) -> list[str]:
    verification = normalized.get("verification_summary", {}) or {}
    limitations: list[str] = []
    if not matched:
        limitations.append("No normalized record could be matched to this mechanism with the current heuristic.")
        return limitations
    status = verification.get("status")
    if status == "not_comparable":
        limitations.append("The current bundle links related evidence, but it does not support a direct value-to-value comparison.")
    elif status == "unverified":
        limitations.append("The mechanism is present in the structural evidence, but the current bundle does not fully verify it.")
    if not any(item.get("onchain_value") is not None for item in normalized.get("runtime_state_values", []) or []):
        limitations.append("No direct on-chain scalar was found for the main runtime state in the matched normalized record.")
    if not any(item.get("code_value") is not None for item in normalized.get("parameter_values", []) or []):
        limitations.append("No direct resolved code scalar was found for the main parameter in the matched normalized record.")
    if not _summary_claim_ids(summary):
        limitations.append("No documentation claims were linked to this mechanism in the current summary layer.")
    return limitations


def _build_evidence_basis(summary: dict, normalized: dict, claims_by_id: dict[str, dict], score: tuple | None, matched: bool) -> dict:
    claim_ids = _summary_claim_ids(summary)
    primary_claim_id = (summary.get("rule_alignment") or {}).get("primary_claim_id")
    primary_claim = claims_by_id.get(str(primary_claim_id)) if primary_claim_id else None
    supporting_claims: list[dict] = []
    for claim_id in claim_ids[:5]:
        claim = claims_by_id.get(str(claim_id))
        if not claim:
            continue
        supporting_claims.append(
            {
                "artifact": "polkadot_all_claims.jsonl",
                "claim_id": claim_id,
                "rule_id": claim.get("rule_id"),
                "text": _claim_text(claim),
                "doc_value": claim.get("doc_value"),
                "doc_unit": claim.get("doc_unit"),
            }
        )

    primary_record = None
    if primary_claim:
        primary_record = {
            "artifact": "polkadot_all_claims.jsonl",
            "claim_id": primary_claim_id,
            "rule_id": primary_claim.get("rule_id"),
            "text": _claim_text(primary_claim),
            "doc_value": primary_claim.get("doc_value"),
            "doc_unit": primary_claim.get("doc_unit"),
        }

    code_evidence = [
        {
            "file": str(item.get("file", "")).replace("\\", "/"),
            "line": item.get("start_line"),
            "why": item.get("why"),
        }
        for item in summary.get("evidence", []) or []
    ]
    matched_values = []
    for item in normalized.get("parameter_values", []) or []:
        if item.get("code_value") is None:
            continue
        matched_values.append(
            {
                "item": item.get("symbol"),
                "source": "code",
                "value": item.get("code_value"),
            }
        )
    for item in normalized.get("runtime_state_values", []) or []:
        if item.get("onchain_value") is None:
            continue
        matched_values.append(
            {
                "item": item.get("symbol"),
                "source": "onchain",
                "value": item.get("onchain_value"),
            }
        )

    return {
        "summary_record": {
            "artifact": "polkadot_mechanism_summary.jsonl",
            "mechanism_id": summary.get("mechanism_id"),
        },
        "normalized_record": {
            "artifact": "polkadot_normalized.jsonl",
            "mechanism_id": normalized.get("mechanism_id") if matched else None,
        },
        "primary_claim": primary_record,
        "claim_ids": claim_ids,
        "supporting_claims": supporting_claims,
        "code_evidence": code_evidence,
        "matched_values": matched_values[:8],
        "match_score": list(score) if score else None,
        "limitations": _build_limitations(summary, normalized, matched),
    }


def build_dossier(summary: dict, claims_by_id: dict[str, dict], normalized_records: list[dict]) -> dict:
    normalized, score = match_summary_to_normalized(summary, normalized_records)
    matched = normalized is not None
    normalized = normalized or {}
    flow_meta = _flow_meta(str(summary.get("mechanism_id")))
    inputs, guards, state_updates = _build_inputs(summary, normalized)
    confirmed_values = _build_confirmed_values(summary, normalized)
    verification = (normalized.get("verification_summary") or {}).get("status", "unmatched" if not matched else "not_available")
    coverage = _compute_coverage(summary, normalized)
    confidence = float(summary.get("final_confidence") or 0.0)

    return {
        "dossier_id": f"dossier_{summary.get('mechanism_id')}",
        "mechanism_id": summary.get("mechanism_id"),
        "title": summary.get("title"),
        "mechanism_type": summary.get("mechanism_type"),
        "mechanism_pattern": summary.get("mechanism_pattern"),
        "flow_id": flow_meta["flow_id"],
        "flow_title": flow_meta["flow_title"],
        "plain_explanation": _plain_explanation(summary),
        "business_summary": str(summary.get("summary") or ""),
        "technical_summary": _technical_summary(summary, normalized),
        "why_it_matters": _why_it_matters(summary, flow_meta["flow_title"]),
        "operational_role": flow_meta["flow_summary"],
        "inputs": inputs,
        "guards": guards,
        "state_updates": state_updates,
        "confirmed_values": confirmed_values,
        "verification_status": verification,
        "coverage": coverage,
        "confidence": confidence,
        "needs_review": bool(summary.get("needs_review", False)),
        "evidence_basis": _build_evidence_basis(summary, normalized, claims_by_id, score, matched),
    }


def _build_inputs(summary: dict, normalized: dict) -> tuple[list[dict], list[dict], list[dict]]:
    symbols = summary.get("symbols", []) or []
    title = _clean_text(summary.get("title", ""))
    left, right, relation = _parse_title(title)
    symbol_map = {_clean_text(item.get("name")): item for item in symbols if item.get("name")}

    inputs: list[dict] = []
    guards: list[dict] = []
    state_updates: list[dict] = []

    code_values = {
        _clean_text(item.get("symbol")): item
        for item in normalized.get("parameter_values", []) or []
        if item.get("symbol")
    }
    onchain_values = {
        _clean_text(item.get("symbol")): item
        for item in normalized.get("runtime_state_values", []) or []
        if item.get("symbol")
    }

    if relation == "invariant" and left and right:
        for name in (left, right):
            symbol = symbol_map.get(name, {"name": name, "role": "config_parameter"})
            code_item = code_values.get(name, {})
            inputs.append(
                {
                    "name": name,
                    "role": symbol.get("role"),
                    "kind": "configuration",
                    "confirmed_code_value": code_item.get("code_value"),
                    "unit": None,
                }
            )
        guards.append(
            {
                "name": title,
                "role": "safety_rule",
                "guard_relation": "must_not_exceed",
                "notes": _clean_text(summary.get("summary")),
            }
        )
        return inputs, guards, state_updates

    if left:
        left_role = symbol_map.get(left, {}).get("role")
        left_kind = "configuration" if left_role in {"config_parameter", "threshold_or_bound"} else "runtime_state"
        code_item = code_values.get(left, {})
        onchain_item = onchain_values.get(left, {})
        inputs.append(
            {
                "name": left,
                "role": left_role,
                "kind": left_kind,
                "confirmed_code_value": code_item.get("code_value"),
                "confirmed_onchain_value": onchain_item.get("onchain_value"),
                "unit": None,
            }
        )
    if right:
        target_role = symbol_map.get(right, {}).get("role")
        onchain_item = onchain_values.get(right, {})
        target = {
            "name": right,
            "role": target_role,
            "unit": None,
        }
        if relation in {"bounds", "guards"}:
            target["guard_relation"] = relation
            target["confirmed_onchain_value"] = onchain_item.get("onchain_value")
            guards.append(target)
        else:
            target["update_relation"] = relation
            target["confirmed_onchain_value"] = onchain_item.get("onchain_value")
            state_updates.append(target)

    return inputs, guards, state_updates


def _build_confirmed_values(summary: dict, normalized: dict) -> list[dict]:
    symbol_names = _summary_symbol_names(summary)
    values: list[dict] = []
    seen: set[tuple[str, str, object]] = set()

    for item in normalized.get("parameter_values", []) or []:
        symbol = _clean_text(item.get("symbol"))
        code_value = item.get("code_value")
        if symbol not in symbol_names or code_value is None:
            continue
        key = (symbol, "code", code_value)
        if key in seen:
            continue
        seen.add(key)
        values.append(
            {
                "item": symbol,
                "source": "code",
                "value": code_value,
                "unit": None,
                "status": "confirmed",
            }
        )

    for item in normalized.get("runtime_state_values", []) or []:
        symbol = _clean_text(item.get("symbol"))
        onchain_value = item.get("onchain_value")
        if symbol not in symbol_names or onchain_value is None:
            continue
        key = (symbol, "onchain", onchain_value)
        if key in seen:
            continue
        seen.add(key)
        values.append(
            {
                "item": symbol,
                "source": "onchain",
                "value": onchain_value,
                "unit": None,
                "status": "confirmed",
            }
        )

    return values


def _build_contextual_support(summary: dict, claim_scope: dict) -> dict:
    direct_claim_ids = {item.get("claim_id") for item in claim_scope.get("direct_claims", []) or []}
    contextual_claims = [
        item
        for item in claim_scope.get("contextual_claims", []) or []
        if item.get("claim_id") not in direct_claim_ids
    ]
    contextual_code = [
        {
            "file": str(item.get("file", "")).replace("\\", "/"),
            "line": item.get("start_line"),
            "why": _clean_text(item.get("why")),
        }
        for item in _contextual_code_evidence(summary)
    ]
    return {
        "claims": contextual_claims,
        "code_context": contextual_code,
    }


def _build_limitations(summary: dict, normalized: dict, matched: bool, claim_scope: dict) -> list[str]:
    verification = normalized.get("verification_summary", {}) or {}
    limitations: list[str] = []
    if not matched:
        return ["No normalized record could be matched to this mechanism with the current heuristic."]

    status = verification.get("status")
    if status == "not_comparable":
        limitations.append("Related evidence was found, but this bundle still does not support a clean value-to-value comparison for the mechanism.")
    elif status == "unverified":
        limitations.append("The structural path is present in code, but the current bundle does not fully verify the mechanism yet.")

    summary_symbols = sorted(_summary_symbol_names(summary))
    if not any(item.get("onchain_value") is not None for item in normalized.get("runtime_state_values", []) or []):
        limitations.append(
            "No mechanism-specific on-chain value was found for "
            + ", ".join(f"`{symbol}`" for symbol in summary_symbols[:4])
            + " in the matched normalized record."
        )
    if not any(item.get("code_value") is not None for item in normalized.get("parameter_values", []) or []):
        limitations.append(
            "No mechanism-specific resolved code scalar was found for "
            + ", ".join(f"`{symbol}`" for symbol in summary_symbols[:4])
            + " in the matched normalized record."
        )
    if not claim_scope.get("direct_claims"):
        limitations.append("Linked documentation claims were present, but none were specific enough to treat as direct support for this mechanism.")
    return limitations


def _build_evidence_basis(
    summary: dict,
    matched_normalized: dict,
    scoped_normalized: dict,
    claim_scope: dict,
    score: tuple | None,
    matched: bool,
) -> dict:
    direct_claims = claim_scope.get("direct_claims", []) or []
    contextual_claims = claim_scope.get("contextual_claims", []) or []
    code_evidence = [
        {
            "file": str(item.get("file", "")).replace("\\", "/"),
            "line": item.get("start_line"),
            "why": _clean_text(item.get("why")),
        }
        for item in _direct_code_evidence(summary)
    ]
    contextual_code = [
        {
            "file": str(item.get("file", "")).replace("\\", "/"),
            "line": item.get("start_line"),
            "why": _clean_text(item.get("why")),
        }
        for item in _contextual_code_evidence(summary)
    ]
    matched_values = []
    for item in scoped_normalized.get("parameter_values", []) or []:
        if item.get("code_value") is None:
            continue
        matched_values.append(
            {
                "item": _clean_text(item.get("symbol")),
                "source": "code",
                "value": item.get("code_value"),
            }
        )
    for item in scoped_normalized.get("runtime_state_values", []) or []:
        if item.get("onchain_value") is None:
            continue
        matched_values.append(
            {
                "item": _clean_text(item.get("symbol")),
                "source": "onchain",
                "value": item.get("onchain_value"),
            }
        )

    return {
        "summary_record": {
            "artifact": "polkadot_mechanism_summary.jsonl",
            "mechanism_id": summary.get("mechanism_id"),
        },
        "normalized_record": {
            "artifact": "polkadot_normalized.jsonl",
            "mechanism_id": matched_normalized.get("mechanism_id") if matched else None,
        },
        "primary_claim": claim_scope.get("primary_claim"),
        "claim_ids": [item.get("claim_id") for item in direct_claims],
        "contextual_claim_ids": [item.get("claim_id") for item in contextual_claims],
        "supporting_claims": direct_claims,
        "contextual_claims": contextual_claims,
        "code_evidence": code_evidence,
        "contextual_code_evidence": contextual_code,
        "matched_values": matched_values[:8],
        "match_score": list(score) if score else None,
        "limitations": _build_limitations(summary, scoped_normalized, matched, claim_scope),
    }


def build_dossier(summary: dict, claims_by_id: dict[str, dict], normalized_records: list[dict]) -> dict:
    matched_normalized, score = _match_summary_to_normalized(summary, normalized_records)
    matched = matched_normalized is not None
    matched_normalized = matched_normalized or {}
    scoped_normalized = _filter_normalized_to_mechanism(summary, matched_normalized)
    claim_scope = _scope_claims(summary, claims_by_id)
    flow_meta = _flow_meta(str(summary.get("mechanism_id")))
    inputs, guards, state_updates = _build_inputs(summary, scoped_normalized)
    confirmed_values = _build_confirmed_values(summary, scoped_normalized)
    verification = (scoped_normalized.get("verification_summary") or {}).get(
        "status",
        "unmatched" if not matched else "not_available",
    )
    coverage = _compute_coverage(summary, scoped_normalized, claim_scope)
    confidence = float(summary.get("final_confidence") or 0.0)

    return {
        "dossier_id": f"dossier_{summary.get('mechanism_id')}",
        "mechanism_id": summary.get("mechanism_id"),
        "title": _clean_text(summary.get("title")),
        "mechanism_type": summary.get("mechanism_type"),
        "mechanism_pattern": summary.get("mechanism_pattern"),
        "flow_id": flow_meta["flow_id"],
        "flow_title": flow_meta["flow_title"],
        "plain_explanation": _plain_explanation(summary),
        "business_summary": _clean_text(summary.get("summary") or ""),
        "technical_summary": _technical_summary(summary, scoped_normalized),
        "why_it_matters": _why_it_matters(summary, flow_meta["flow_title"]),
        "operational_role": flow_meta["flow_summary"],
        "inputs": inputs,
        "guards": guards,
        "state_updates": state_updates,
        "confirmed_values": confirmed_values,
        "contextual_support": _build_contextual_support(summary, claim_scope),
        "verification_status": verification,
        "coverage": coverage,
        "confidence": confidence,
        "needs_review": bool(summary.get("needs_review", False)),
        "evidence_basis": _build_evidence_basis(
            summary,
            matched_normalized,
            scoped_normalized,
            claim_scope,
            score,
            matched,
        ),
    }


def _value_sort_key(item: dict) -> tuple[int, str]:
    priority = 0 if item.get("status") == "confirmed" else 1
    return (priority, str(item.get("item", "")))


def build_conclusions(dossiers: list[dict], chain: str) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    flow_titles: dict[str, str] = {}
    for dossier in dossiers:
        flow_id = str(dossier.get("flow_id"))
        grouped.setdefault(flow_id, []).append(dossier)
        flow_titles[flow_id] = str(dossier.get("flow_title"))

    templates = {
        "participation_and_safety_controls": "Participation in the chain is governed by explicit caps, thresholds, and startup safety checks rather than open-ended state changes.",
        "time_and_configuration_progression": "Time-based progression is driven by staged configuration and session state, which means the runtime advances through explicit control points rather than a single timer.",
        "historical_data_retention_and_cleanup": "Historical era data is managed by dedicated retention and pruning rules, showing that old records are intentionally controlled instead of passively accumulating.",
        "pools_payouts_and_operational_updates": "Operational updates around rewards, pools, and payouts are handled through explicit state transitions and caps, not informal side effects.",
    }

    conclusions: list[dict] = []
    for flow_id, members in grouped.items():
        values: list[dict] = []
        for dossier in members:
            values.extend(dossier.get("confirmed_values", []))
        unique_values: list[dict] = []
        seen = set()
        for value in sorted(values, key=_value_sort_key):
            key = (value.get("item"), value.get("source"), value.get("value"))
            if key in seen:
                continue
            seen.add(key)
            unique_values.append(value)
            if len(unique_values) >= 8:
                break

        limitations: list[str] = []
        for dossier in members:
            for limitation in dossier.get("evidence_basis", {}).get("limitations", []) or []:
                if limitation not in limitations:
                    limitations.append(limitation)
        confidence = round(mean(float(member.get("confidence") or 0.0) for member in members), 3)
        conclusion = {
            "conclusion_id": f"{chain}_{flow_id}",
            "title": flow_titles[flow_id],
            "conclusion_text": templates.get(flow_id, flow_titles[flow_id]),
            "scope": "flow",
            "supported_by_dossiers": [member.get("dossier_id") for member in members],
            "supported_by_mechanisms": [member.get("mechanism_id") for member in members],
            "supported_by_values": unique_values,
            "supported_by_outputs": [
                f"{chain}_mechanism_summary.jsonl",
                f"{chain}_normalized.jsonl",
                f"{chain}_all_claims.jsonl",
            ],
            "confidence": confidence,
            "limitations": limitations[:5],
        }
        conclusions.append(conclusion)

    conclusions.sort(key=lambda item: str(item.get("title")))
    return conclusions


def _format_values(values: list[dict]) -> list[str]:
    if not values:
        return ["- None directly confirmed in the mechanism-scoped record."]
    lines = []
    for value in values:
        label = f"`{value.get('item')}` = `{value.get('value')}`"
        source = value.get("source")
        status = value.get("status")
        if source or status:
            label += f" ({source}, {status})"
        lines.append(f"- {label}")
    return lines


def _format_claim_ids(claim_ids: list[str]) -> str:
    if not claim_ids:
        return "_none_"
    return ", ".join(f"`{claim_id}`" for claim_id in claim_ids)


def _format_code_spans(code_evidence: list[dict]) -> list[str]:
    if not code_evidence:
        return ["- _none_"]
    lines = []
    for item in code_evidence:
        lines.append(f"- `{item.get('file')}:{item.get('line')}` - {item.get('why')}")
    return lines


def render_report(chain: str, dossiers: list[dict], conclusions: list[dict], normalized_records: list[dict]) -> str:
    top_level_count = len(dossiers)
    raw_group_count = len(normalized_records)
    type_counts = Counter(str(dossier.get("mechanism_type")) for dossier in dossiers)
    coverage_counts = Counter(str(dossier.get("coverage")) for dossier in dossiers)
    verification_counts = Counter(str(dossier.get("verification_status")) for dossier in dossiers)

    quantitative_signals: list[dict] = []
    seen = set()
    for dossier in dossiers:
        for value in dossier.get("confirmed_values", []):
            key = (value.get("item"), value.get("source"), value.get("value"))
            if key in seen:
                continue
            seen.add(key)
            quantitative_signals.append({
                "item": value.get("item"),
                "value": value.get("value"),
                "source": value.get("source"),
                "status": value.get("status"),
                "mechanism_id": dossier.get("mechanism_id"),
            })
    quantitative_signals = quantitative_signals[:15]

    flow_order = [
        "Participation and Safety Controls",
        "Time and Configuration Progression",
        "Historical Data Retention and Cleanup",
        "Pools, Payouts, and Operational Updates",
    ]
    dossiers_by_flow: dict[str, list[dict]] = {}
    for dossier in dossiers:
        dossiers_by_flow.setdefault(str(dossier.get("flow_title")), []).append(dossier)

    lines = [
        f"# {chain.capitalize()} Protocol Report",
        "",
        "## Executive Summary",
        "",
        (
            f"This report combines the current top-level mechanism summaries with matched normalized evidence so that a reader "
            f"can understand how the chain operates without already knowing blockchain internals. The current bundle contains "
            f"`{top_level_count}` top-level mechanisms backed by `{raw_group_count}` lower-level normalized mechanism groups."
        ),
        "",
        (
            "The report is written for readability, but every major statement below is tied to explicit mechanism ids, "
            "claim ids, normalized ids, and code spans. That means the narrative is a rendering layer over evidence, not a separate source of truth."
        ),
        "",
        "## Operating Model",
        "",
        (
            "At a high level, the chain operates through four visible control patterns: participation gates, time and configuration "
            "progression, historical data cleanup, and operational updates around pools or payouts. In practical terms, the runtime is not a single monolithic state machine. "
            "It is a set of smaller rules that decide who may enter, which values may change, how time-driven configuration is staged, and when old records are removed."
        ),
        "",
        "Top-level mechanism counts by type:",
        "",
    ]
    for mechanism_type, count in sorted(type_counts.items()):
        lines.append(f"- `{mechanism_type}`: {count}")

    lines.extend(["", "## Core Operational Flows", ""])
    conclusions_by_title = {str(item.get("title")): item for item in conclusions}
    for flow_title in flow_order:
        conclusion = conclusions_by_title.get(flow_title)
        members = dossiers_by_flow.get(flow_title, [])
        if not conclusion or not members:
            continue
        lines.extend([
            f"### {flow_title}",
            "",
            str(conclusion.get("conclusion_text")),
            "",
            f"Supported by `{len(members)}` mechanisms: " + ", ".join(f"`{member.get('mechanism_id')}`" for member in members),
            "",
        ])
        supported_values = conclusion.get("supported_by_values", []) or []
        if supported_values:
            lines.append("Representative directly confirmed values:")
            lines.extend(_format_values(supported_values[:5]))
            lines.append("")
        limitations = conclusion.get("limitations", []) or []
        if limitations:
            lines.append("Current caution points:")
            for limitation in limitations[:3]:
                lines.append(f"- {limitation}")
            lines.append("")

    lines.extend(["## Confirmed Quantitative Signals", ""])
    if quantitative_signals:
        lines.append("| Item | Value | Source | Status | Mechanism |")
        lines.append("|------|-------|--------|--------|-----------|")
        for item in quantitative_signals:
            lines.append(
                f"| `{item.get('item')}` | `{item.get('value')}` | `{item.get('source')}` | `{item.get('status')}` | `{item.get('mechanism_id')}` |"
            )
    else:
        lines.append("No confirmed quantitative signals were found in the matched mechanism set.")

    lines.extend(["", "## Mechanism Details", ""])
    for flow_title in flow_order:
        members = sorted(dossiers_by_flow.get(flow_title, []), key=lambda item: str(item.get("mechanism_id")))
        if not members:
            continue
        lines.extend([f"### {flow_title}", ""])
        for dossier in members:
            evidence_basis = dossier.get("evidence_basis", {})
            lines.extend([
                f"#### {dossier.get('mechanism_id')} - {dossier.get('title')}",
                "",
                "**Plain-English explanation**",
                str(dossier.get("plain_explanation")),
                "",
                "**What the current evidence says**",
                str(dossier.get("business_summary")),
                "",
                "**Why it matters**",
                str(dossier.get("why_it_matters")),
                "",
                "**Technical reading**",
                str(dossier.get("technical_summary")),
                "",
            ])
            if dossier.get("inputs"):
                lines.append("**Inputs**")
                for item in dossier["inputs"]:
                    detail = f"- `{item.get('name')}` ({item.get('role')}, {item.get('kind')})"
                    if item.get("confirmed_code_value") is not None:
                        detail += f", code value `{item.get('confirmed_code_value')}`"
                    if item.get("confirmed_onchain_value") is not None:
                        detail += f", on-chain value `{item.get('confirmed_onchain_value')}`"
                    lines.append(detail)
                lines.append("")
            if dossier.get("guards"):
                lines.append("**Guards**")
                for item in dossier["guards"]:
                    detail = f"- `{item.get('name')}` ({item.get('role')})"
                    if item.get("guard_relation"):
                        detail += f", relation `{item.get('guard_relation')}`"
                    if item.get("confirmed_onchain_value") is not None:
                        detail += f", on-chain value `{item.get('confirmed_onchain_value')}`"
                    if item.get("notes"):
                        detail += f" - {item.get('notes')}"
                    lines.append(detail)
                lines.append("")
            if dossier.get("state_updates"):
                lines.append("**State updates**")
                for item in dossier["state_updates"]:
                    detail = f"- `{item.get('name')}` ({item.get('role')})"
                    if item.get("update_relation"):
                        detail += f", relation `{item.get('update_relation')}`"
                    if item.get("confirmed_onchain_value") is not None:
                        detail += f", on-chain value `{item.get('confirmed_onchain_value')}`"
                    lines.append(detail)
                lines.append("")
            lines.append("**Directly confirmed values**")
            lines.extend(_format_values(dossier.get("confirmed_values", [])))
            contextual_support = dossier.get("contextual_support", {}) or {}
            contextual_claims = contextual_support.get("claims", []) or []
            contextual_code = contextual_support.get("code_context", []) or []
            if contextual_claims or contextual_code:
                lines.extend(["", "**Contextual support**"])
                if contextual_claims:
                    for claim in contextual_claims:
                        lines.append(
                            f"- claim `{claim.get('claim_id')}` (`{claim.get('rule_id')}`) - {claim.get('text')}"
                        )
                if contextual_code:
                    for item in contextual_code:
                        lines.append(
                            f"- context `{item.get('file')}:{item.get('line')}` - {item.get('why')}"
                        )
            lines.extend([
                "",
                f"**Verification status**: `{dossier.get('verification_status')}`",
                f"**Coverage**: `{dossier.get('coverage')}`",
                f"**Confidence**: `{dossier.get('confidence')}`",
                "",
                "**Evidence basis**",
                f"- dossier_id: `{dossier.get('dossier_id')}`",
                f"- summary_id: `{(evidence_basis.get('summary_record') or {}).get('mechanism_id')}`",
                f"- normalized_id: `{(evidence_basis.get('normalized_record') or {}).get('mechanism_id')}`",
                f"- claim_ids: {_format_claim_ids(evidence_basis.get('claim_ids', []))}",
            ])
            contextual_claim_ids = evidence_basis.get("contextual_claim_ids", []) or []
            if contextual_claim_ids:
                lines.append(f"- contextual_claim_ids: {_format_claim_ids(contextual_claim_ids)}")
            primary_claim = evidence_basis.get("primary_claim")
            if primary_claim:
                lines.append(
                    f"- primary_claim: `{primary_claim.get('claim_id')}` (`{primary_claim.get('rule_id')}`) - "
                    f"{primary_claim.get('text')}"
                )
            lines.append("- code_spans:")
            lines.extend(_format_code_spans(evidence_basis.get("code_evidence", [])))
            contextual_code_spans = evidence_basis.get("contextual_code_evidence", []) or []
            if contextual_code_spans:
                lines.append("- contextual_code_spans:")
                lines.extend(_format_code_spans(contextual_code_spans))
            limitations = evidence_basis.get("limitations", []) or []
            if limitations:
                lines.append("- limitations:")
                for limitation in limitations:
                    lines.append(f"  - {limitation}")
            lines.append("")

    lines.extend([
        "## Verification Posture",
        "",
        f"- Top-level coverage `docs-code-onchain`: {coverage_counts.get('docs-code-onchain', 0)}",
        f"- Top-level coverage `docs-code`: {coverage_counts.get('docs-code', 0)}",
        f"- Top-level coverage `code-only`: {coverage_counts.get('code-only', 0)}",
        f"- Verification `not_comparable`: {verification_counts.get('not_comparable', 0)}",
        f"- Verification `unverified`: {verification_counts.get('unverified', 0)}",
        f"- Verification `unmatched`: {verification_counts.get('unmatched', 0)}",
        "",
        "## Current Limits",
        "",
        (
            "This report is designed to be traceable, not overconfident. Several mechanisms have strong structural evidence "
            "from code but still lack direct value-level comparability across documentation, code, and on-chain observations."
        ),
        "",
        "- Direct confirmations are now limited to mechanism-specific symbols; broader matched claims and structural context stay in the contextual support sections.",
        "- Several mechanisms still expose a matched normalized record without a direct scalar for the exact target state.",
        "- A reader should treat `not_comparable` as 'related evidence exists, but the bundle does not support a clean numeric check yet.'",
        "",
        "## Bottom Line",
        "",
        (
            "A non-specialist reader can use this report to understand the chain in three layers: first, what each mechanism does in plain language; "
            "second, which values or states it touches; and third, exactly which ids and code spans support that conclusion. "
            "That combination makes the report readable while still keeping it audit-friendly."
        ),
    ])
    return "\n".join(lines) + "\n"


def generate(chain: str, output_dir: Path) -> None:
    docs_dir = WORKSPACE / chain / "docs"
    summaries = _read_jsonl(docs_dir / f"{chain}_mechanism_summary.jsonl")
    normalized = _read_jsonl(docs_dir / f"{chain}_normalized.jsonl")
    claims = _read_jsonl(docs_dir / f"{chain}_all_claims.jsonl")
    claims_by_id = {
        str(record.get("claim_id")): record
        for record in claims
        if record.get("claim_id")
    }

    dossiers = [build_dossier(summary, claims_by_id, normalized) for summary in summaries]
    conclusions = build_conclusions(dossiers, chain)
    report = render_report(chain, dossiers, conclusions, normalized)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "mechanism_dossiers.jsonl", dossiers)
    with (output_dir / "protocol_conclusions.json").open("w", encoding="utf-8") as handle:
        json.dump(conclusions, handle, ensure_ascii=False, indent=2)
    with (output_dir / "protocol_report.md").open("w", encoding="utf-8") as handle:
        handle.write(report)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    parser = argparse.ArgumentParser(description="Generate Module 5 final report outputs for one chain.")
    parser.add_argument("--chain", default="polkadot", help="Chain name under workspace/")
    parser.add_argument(
        "--output-dir",
        help="Optional output directory. Defaults to workspace/<chain>/reports/final_report",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else WORKSPACE / args.chain / "reports" / "final_report"
    generate(args.chain, output_dir)
    print(f"Generated final report outputs in {output_dir}")


if __name__ == "__main__":
    main()
