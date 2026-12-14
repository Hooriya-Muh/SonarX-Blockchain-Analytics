from __future__ import annotations

import itertools
from collections import defaultdict
import re
from typing import Any

from schemas import (
    MechanismRelationRef,
    MechanismSummaryRecord,
    MechanismSymbolRef,
    ReviewQueueRecord,
    TrainingExampleRecord,
    VerificationReadyRecord,
)

# ---------------------------------------------------------------------------
# Framework-generic false-positive filters  —  Epoch 2
# ---------------------------------------------------------------------------

# ── Shared tokenizer ─────────────────────────────────────────────────────────

def _tokenize_identifier(name: str) -> frozenset[str]:
    """Split any identifier convention into lowercase semantic tokens.

    Handles: camelCase, PascalCase, SCREAMING_SNAKE_CASE, snake_case, mixed.
    The lookahead pattern `[A-Z]+(?=[A-Z][a-z])` correctly splits runs like
    HTTPSClient → HTTPS + Client before falling through to normal camelCase.
    """
    tokens: list[str] = []
    for part in name.split("_"):
        if not part:
            continue
        tokens.extend(re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", part))
    return frozenset(t.lower() for t in tokens if len(t) > 1)


# ── Substrate-generic ────────────────────────────────────────────────────────

_SUBSTRATE_STRUCTURAL_NAMES: frozenset[str] = frozenset({
    "Self", "Permill", "Perbill", "Percent", "T", "E", "Ok", "Err", "None", "Some",
})

# Substrate pallet lifecycle hooks + genesis builders.
# Many storage items are written here together without causal dependency.
_SUBSTRATE_LIFECYCLE_HOOKS: frozenset[str] = frozenset({
    "on_initialize", "on_finalize", "on_idle", "on_runtime_upgrade",
    "on_new_session", "start_session", "end_session",
    "new_era", "start_era", "end_era", "on_offence", "on_slash",
    # Epoch 2 additions (blockchain expert Q1):
    "build",            # GenesisBuild::build() — writes all genesis storage together
    "pre_upgrade", "post_upgrade",  # migration hooks
    "rotate_session",   # pallet-session internal, writes CurrentIndex+QueuedKeys together
})

_SUBSTRATE_TIMING_TOKENS: frozenset[str] = frozenset({
    "duration", "period", "length", "interval", "window", "delay", "timeout",
})
_SUBSTRATE_CONFIG_TOKENS: frozenset[str] = frozenset({
    "config", "setting", "params", "param", "conf",
})

_SUBSTRATE_EXCLUDED_PATHS: frozenset[str] = frozenset({"frame\\dap\\", "frame/dap/"})

# Relations that have higher prior probability of being real even inside
# lifecycle hooks — they describe explicit state derivation.
_HIGH_PRIOR_RELATIONS: frozenset[str] = frozenset({"derived_from", "writes_to"})
_GRAPHCODEBERT_STRONG_SIMILARITY: float = 0.72

# Pairs with a real but CONDITIONAL dependency — keep them out of the suppression
# list; mark them needs_review instead (blockchain expert Q9 / AI expert Q7).
_KNOWN_CONDITIONAL_PAIRS: frozenset[frozenset] = frozenset({
    frozenset({"NextEpochConfig", "EpochIndex"}),
    # EpochIndex is used to decide WHEN to apply NextEpochConfig — conditional causal link.
})

# Chain-specific fallback pairs (Polkadot/Kusama).  Kept as last resort.
# Note: {NextEpochConfig, EpochIndex} moved to _KNOWN_CONDITIONAL_PAIRS.
_POLKADOT_SPECIFIC_PAIRS: frozenset[frozenset] = frozenset({
    frozenset({"Validators", "ActiveEra"}),
    frozenset({"Validators", "CurrentEra"}),
    frozenset({"Validators", "BondedEras"}),
    frozenset({"SkippedEpochs", "PendingEpochConfigChange"}),
    frozenset({"PendingEpochConfigChange", "EpochIndex"}),
    frozenset({"PendingEpochConfigChange", "EpochStart"}),
    frozenset({"EpochIndex", "EpochConfig"}),
    frozenset({"EpochDuration", "EpochConfig"}),
    frozenset({"EpochDuration", "NextEpochConfig"}),
    frozenset({"EpochLength", "EpochConfig"}),
    frozenset({"EpochLength", "NextEpochConfig"}),
    frozenset({"MaxTemporarySlotPerLeasePeriod", "PermanentSlots"}),
})

# ── Cosmos SDK-generic ───────────────────────────────────────────────────────

_COSMOS_STRUCTURAL_NAMES: frozenset[str] = frozenset({
    "Dec", "Int", "LegacyDec", "Duration",
    "Coin", "Coins", "AccAddress", "ValAddress", "ConsAddress",
})

# Functions that register/serialize ALL module params in one call.
# Co-occurrence here is structural registration, not causal interaction.
_COSMOS_STRUCTURAL_FNS: frozenset[str] = frozenset({
    "DefaultParams", "ParamSetPairs", "NewParamSetPair",
    # Epoch 2 additions (blockchain expert Q7, AI expert Q7):
    "DefaultGenesis", "NewGenesisState", "ValidateGenesis",
    "InitGenesis", "ExportGenesis",
    "GetParams", "SetParams",
    "ValidateParams", "validateParams",
    "MarshalParams", "UnmarshalParams", "MustUnmarshalParams",
})

# Cosmos SDK lifecycle functions: EndBlocker writes many state items together.
# Different from Substrate hooks: staking EndBlocker IS a primary derivation site,
# so we apply a higher bar (graphcodebert gate) rather than a blanket suppression.
_COSMOS_LIFECYCLE_FNS: frozenset[str] = frozenset({
    "BeginBlocker", "EndBlocker", "BeginBlock", "EndBlock",
})

# Cosmos SDK modules where lifecycle functions are primary derivation sites.
# For these, the graphcodebert similarity bar is set higher.
_COSMOS_DERIVATION_MODULES: frozenset[str] = frozenset({
    "staking", "slashing", "distribution", "evidence",
})

# Generated protobuf file patterns — relations with ALL evidence from these files
# are structural codegen artifacts, not real protocol interactions.
import re as _re
_GENERATED_FILE_PATTERNS: list = [
    _re.compile(r"\.pb\.go$"),
    _re.compile(r"\.pb\.gw\.go$"),
    _re.compile(r"_pb2\.py$"),
    _re.compile(r"\.gen\.go$"),
]


def _is_generated_file(file_path: str) -> bool:
    return any(p.search(file_path) for p in _GENERATED_FILE_PATTERNS)


def _all_evidence_generated(relation: Any) -> bool:
    """True when EVERY evidence span comes from a codegen file (*.pb.go etc.).

    Mixed evidence (some generated, some handwritten) is allowed through —
    the handwritten spans still show a real interaction.
    """
    files = [span.file or "" for span in relation.evidence if span.file]
    return bool(files) and all(_is_generated_file(f) for f in files)


# ── SG-1: Substrate lifecycle hook co-location (Epoch 2 — composite signal) ──

def _sg1_carveout_score(relation: Any) -> float:
    """Composite score in [0, 1] indicating how likely this is a real interaction.

    Combines multiple weak signals so that no single noisy field is decisive.
    Threshold: >= 0.45 → treat as TP, skip SG-1.
    """
    score = 0.0
    # evidence_source label (weight 0.35; noisy but informative)
    if relation.structural_features.get("evidence_source") == "proof_unit":
        score += 0.35
    # graphcodebert pair similarity (weight 0.25)
    sim = relation.structural_features.get("graphcodebert_pair_similarity") or 0.0
    score += 0.25 * min(sim / 0.85, 1.0)
    # evidence span width: multi-line spans suggest explicit code, not annotations
    if relation.evidence:
        max_span = max((e.end_line - e.start_line) for e in relation.evidence)
        score += 0.20 * min(max_span / 5.0, 1.0)
    # explicit comparison/assignment operation type
    op_kind = getattr(getattr(relation, "operation", None), "expression_kind", "") or ""
    if op_kind in {"binary_comparison", "assignment", "arithmetic", "function_call"}:
        score += 0.10
    # inside a guard branch → likely a real guard, not incidental co-location
    if relation.control_context.get("inside_if"):
        score += 0.10
    return score


_SG1_CARVEOUT_THRESHOLD: float = 0.45


def _is_substrate_lifecycle_colocation(relation: Any) -> bool:
    """Co-location FP inside a Substrate pallet lifecycle hook.

    Passes through when the composite carve-out score suggests a real interaction,
    OR when the relation is a high-prior type (derived_from / writes_to) with
    strong GraphCodeBERT semantic similarity.
    """
    fn = (relation.scope_context.get("function") or "").lower()
    if not fn or not any(hook in fn for hook in _SUBSTRATE_LIFECYCLE_HOOKS):
        return False
    # Composite signal gate (AI expert Q1)
    if _sg1_carveout_score(relation) >= _SG1_CARVEOUT_THRESHOLD:
        return False
    # High-prior relation + strong GraphCodeBERT → trust it (AI expert Q4)
    if relation.relation in _HIGH_PRIOR_RELATIONS:
        sim = relation.structural_features.get("graphcodebert_pair_similarity") or 0.0
        if sim >= _GRAPHCODEBERT_STRONG_SIMILARITY:
            return False
    return True


# ── SG-2: Substrate timing-param → config indirect (Epoch 2 — fixed tokenizer) ─

def _is_substrate_timing_config_indirect(src_name: str, dst_name: str, relation: Any) -> bool:
    """A timing/pacing constant paces WHEN transitions happen but does not SET
    what the transition produces.  Uses the fixed tokenizer for ALL_CAPS names.
    """
    if relation.relation not in {"bounded_by", "compared_with", "configured_by", "derived_from"}:
        return False
    src_tokens = _tokenize_identifier(src_name)
    dst_tokens = _tokenize_identifier(dst_name)
    if not (src_tokens & _SUBSTRATE_TIMING_TOKENS) or not (dst_tokens & _SUBSTRATE_CONFIG_TOKENS):
        return False
    domain_src = src_tokens - _SUBSTRATE_TIMING_TOKENS - {"epoch", "session", "era", "block"}
    domain_dst = dst_tokens - _SUBSTRATE_CONFIG_TOKENS - {"epoch", "session", "era", "block"}
    return not bool(domain_src & domain_dst)


# ── CG-1: Cosmos SDK param-store key identifier ──────────────────────────────

def _is_cosmos_param_key(name: str) -> bool:
    """KeyXxx = []byte("Xxx") is a param-store lookup key, not a parameter value."""
    return len(name) > 3 and name.startswith("Key") and name[3].isupper()


# ── CG-2: Cosmos SDK structural registration function ────────────────────────

def _is_cosmos_structural_fn_only(relation: Any) -> bool:
    """Evidence comes from a param-registration/serialization function."""
    fn = relation.scope_context.get("function") or ""
    return bool(fn) and any(sfn in fn for sfn in _COSMOS_STRUCTURAL_FNS)


# ── CG-3: Cosmos SDK CLI flag constant ───────────────────────────────────────

def _is_cosmos_cli_flag(name: str) -> bool:
    """FlagXxx string constants are CLI registration artifacts."""
    return len(name) > 4 and name.startswith("Flag") and name[4].isupper()


# ── CG-4: Cosmos SDK lifecycle function co-location (Epoch 2) ────────────────

def _is_cosmos_lifecycle_colocation(relation: Any, file_path: str) -> bool:
    """Co-location FP inside Cosmos SDK BeginBlocker / EndBlocker.

    For staking-module EndBlocker: require either proof_unit evidence OR
    strong GraphCodeBERT similarity (higher bar than Substrate, because
    EndBlocker in x/staking IS a primary derivation site).
    For other lifecycle functions: same treatment as SG-1.
    """
    fn = relation.scope_context.get("function") or ""
    if not any(hook in fn for hook in _COSMOS_LIFECYCLE_FNS):
        return False
    ev_source = relation.structural_features.get("evidence_source")
    sim = relation.structural_features.get("graphcodebert_pair_similarity") or 0.0
    is_staking = any(mod in file_path.lower() for mod in _COSMOS_DERIVATION_MODULES)
    if is_staking and "EndBlock" in fn:
        # Staking EndBlocker: require proof_unit OR strong similarity
        return not (ev_source == "proof_unit" or sim >= 0.68)
    # Other Cosmos lifecycle: composite carve-out (same as SG-1)
    if _sg1_carveout_score(relation) >= _SG1_CARVEOUT_THRESHOLD:
        return False
    return True


# ── Framework detection helper ───────────────────────────────────────────────

def _dominant_framework(groups: list[dict]) -> str:
    counts: dict[str, int] = {}
    for g in groups:
        fw = g.get("framework", "unknown")
        counts[fw] = counts.get(fw, 0) + 1
    if not counts:
        return "unknown"
    non_unknown = {k: v for k, v in counts.items() if k != "unknown"}
    return max(non_unknown, key=lambda k: non_unknown[k]) if non_unknown else "unknown"


# ── Tier-3 confidence margin gate (AI expert Q3) ─────────────────────────────

def _is_low_confidence_ambiguous(relation: Any) -> bool:
    """Very low confidence with a near-zero margin: model is confused, likely FP."""
    if relation.final_confidence >= 0.45:
        return False
    candidates = getattr(relation, "relation_candidates", [])
    if len(candidates) < 2:
        return False
    margin = candidates[0].score - candidates[1].score
    return margin < 0.15


# ── Unified FP dispatcher — three-tier (Epoch 2) ─────────────────────────────

def _is_framework_fp(
    src_name: str,
    dst_name: str,
    relation: Any,
    framework: str,
    *,
    high_confidence_override: float = 0.82,
) -> tuple[bool, str | None]:
    """Return (is_fp, reason_code).

    Tier 1 — Deterministic structural rules: always trusted, no model override.
    Tier 2 — Semantic rules: high model confidence can override.
    Tier 3 — Low-confidence ambiguity gate: last-resort catch-all.
    """
    file_path = relation.scope_context.get("file") or ""

    # ── Tier 1: Deterministic (name-pattern / path-based) ────────────────────
    if src_name in _SUBSTRATE_STRUCTURAL_NAMES or dst_name in _SUBSTRATE_STRUCTURAL_NAMES:
        return True, "T1:substrate_structural_type"

    if framework == "cosmos_sdk":
        if src_name in _COSMOS_STRUCTURAL_NAMES or dst_name in _COSMOS_STRUCTURAL_NAMES:
            return True, "T1:cosmos_structural_type"
        if _is_cosmos_param_key(src_name) or _is_cosmos_param_key(dst_name):
            return True, "CG-1:param_store_key"
        if _is_cosmos_cli_flag(src_name) or _is_cosmos_cli_flag(dst_name):
            return True, "CG-3:cli_flag"

    if _all_evidence_generated(relation):
        return True, "T1:protobuf_generated_file"

    # ── Tier 2: Semantic rules — high model confidence overrides ─────────────
    def _high_conf() -> bool:
        return relation.final_confidence >= high_confidence_override

    if framework == "substrate":
        if _is_substrate_lifecycle_colocation(relation):
            if _high_conf():
                return False, None
            return True, "SG-1:lifecycle_colocation"
        if _is_substrate_timing_config_indirect(src_name, dst_name, relation):
            if _high_conf():
                return False, None
            return True, "SG-2:timing_config_indirect"
        pair = frozenset({src_name, dst_name})
        if pair in _POLKADOT_SPECIFIC_PAIRS:
            return True, "T2:polkadot_specific_pair"

    elif framework == "cosmos_sdk":
        if _is_cosmos_structural_fn_only(relation):
            if _high_conf():
                return False, None
            return True, "CG-2:structural_registration_fn"
        if _is_cosmos_lifecycle_colocation(relation, file_path):
            if _high_conf():
                return False, None
            return True, "CG-4:cosmos_lifecycle_colocation"

    # ── Tier 3: Low-confidence ambiguity ─────────────────────────────────────
    if _is_low_confidence_ambiguous(relation):
        return True, "T3:low_confidence_ambiguous"

    return False, None


def _mechanism_pattern(relation: str, src_role: str, dst_role: str, src_name: str = "", dst_name: str = "") -> tuple[str, str]:
    src_lower = src_name.lower()
    dst_lower = dst_name.lower()
    if relation in {"bounded_by", "compared_with"}:
        # State-machine pruner: pruning cursor bounds era storage items (any direction)
        if "pruning" in dst_lower and src_lower.startswith("eras"):
            return "era_data_lifecycle", "state_machine_step"
        # Reversed direction: EraPruningState src bounding any Eras* dst
        if "pruning" in src_lower and dst_lower.startswith("eras"):
            return "era_data_lifecycle", "state_machine_step"
        # Any runtime_state bounded by EraPruningState is part of the pruning pass
        if "pruning" in dst_lower and dst_role in {"threshold_or_bound"}:
            return "era_data_lifecycle", "era_pruning_step"
        # GRANDPA/BEEFY: MaxSetIdSessionEntries is a session retention bound (not eligibility guard)
        if "entries" in dst_lower and any(t in dst_lower for t in ("session", "setid")):
            return "era_data_lifecycle", "session_id_retention"
        if src_role in {"config_parameter", "threshold_or_bound"} and dst_role == "accumulator":
            return "nomination_exposure_guard", "threshold_bounded_accumulator"
        if src_role in {"config_parameter", "threshold_or_bound"} and dst_role in {"config_parameter", "threshold_or_bound"}:
            return "safety_invariant", "config_config_bound"
        if src_role in {"config_parameter", "threshold_or_bound"}:
            return "eligibility_guard", "config_threshold_guard"
        if dst_role in {"config_parameter", "threshold_or_bound"}:
            return "eligibility_guard", "state_threshold_check"
    if relation == "derived_from" and dst_role in {"derived_value", "function_output"}:
        return "derived_penalty_calculation", "derived_penalty_calculation"
    if relation == "writes_to":
        if src_role in {"function_output", "derived_value", "handler_symbol"}:
            return "trigger_flow", "state_write_trigger"
        if src_role in {"config_parameter", "threshold_or_bound"}:
            return "config_to_runtime_effect", "config_writes_to_state"
        # Retention cursor advancing through storage items (e.g. EarliestStoredSession prunes Sessions)
        if any(tok in src_lower for tok in ("earliest", "oldest", "pruning")):
            return "era_data_lifecycle", "retention_cursor_step"
        return "trigger_flow", "state_write_trigger"
    if relation in {"passed_to"} and dst_role in {"function_output", "guard_input"}:
        return "trigger_flow", "dispatch_trigger"
    if relation == "trigger_flow":
        return "trigger_flow", "state_emission_trigger"
    if src_role == "config_parameter" and dst_role == "runtime_state":
        return "config_to_runtime_effect", "config_to_runtime_effect"
    return "normalization_then_check", "normalization_then_check"


def _hypothesis_names_match(src_name: str, dst_name: str, relation_type: str) -> bool:
    """For hypothesis-promoted bounded_by edges, require semantic name alignment."""
    if relation_type not in {"bounded_by", "compared_with"}:
        return True
    src_lower = src_name.lower()
    dst_lower = dst_name.lower()

    # EraPruningState should only be bounded-by era-indexed maps (dst is EraPruningState, src is Eras*)
    if "pruning" in dst_lower and not src_lower.startswith("eras"):
        return False

    # Token overlap check: strip size/qualifier tokens, then require at least one domain token in common.
    # Normalise to stem by stripping trailing 's' so "validator"/"validators" and "nominator"/"nominators" match.
    _QUALIFIER_TOKENS = {"max", "min", "count", "bound", "limit", "minimum", "maximum", "fast", "quick"}
    src_tokens = {t.lower() for t in re.findall(r"[A-Za-z][a-z]+", src_name) if len(t) > 3} - _QUALIFIER_TOKENS
    dst_tokens = {t.lower() for t in re.findall(r"[A-Za-z][a-z]+", dst_name) if len(t) > 3} - _QUALIFIER_TOKENS
    # Stem by stripping trailing 's' to handle plural variants
    src_stems = {t.rstrip("s") for t in src_tokens}
    dst_stems = {t.rstrip("s") for t in dst_tokens}
    # If src has domain tokens, at least one normalised token must overlap with dst
    if src_stems and not (src_stems & dst_stems):
        return False
    return True


def _eligible_for_mechanism(relation: Any, src_role: str, dst_role: str) -> bool:
    if relation.relation == "configured_by":
        return src_role == "config_parameter" and dst_role == "runtime_state"
    if relation.relation in {"bounded_by", "compared_with"}:
        both_config = src_role in {"config_parameter", "threshold_or_bound"} and dst_role in {"config_parameter", "threshold_or_bound"}
        return (
            src_role in {"config_parameter", "threshold_or_bound"} and dst_role in {"runtime_state", "guard_input", "accumulator"}
        ) or (
            dst_role in {"config_parameter", "threshold_or_bound"} and src_role in {"runtime_state", "guard_input", "accumulator"}
        ) or (
            both_config and getattr(relation, "final_confidence", 0.0) >= 0.8
        )
    if relation.relation == "derived_from":
        return dst_role in {"derived_value", "function_output"}
    if relation.relation == "writes_to":
        return dst_role in {"runtime_state", "derived_value"}
    if relation.relation == "trigger_flow":
        return src_role in {"function_output", "derived_value", "handler_symbol", "handler.reward", "handler.slash"}
    return False


def _tokens(text: str | None) -> set[str]:
    if not text:
        return set()
    return {
        token.lower()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_]+", str(text))
        if len(token) > 2
    }


def _rank_claims(owner_group: dict[str, Any], relation: Any, claims_by_id: dict[str, dict[str, Any]], name_map: dict[str, str]) -> tuple[list[str], str | None, str | None]:
    mechanism_tokens = (
        _tokens(name_map.get(relation.src_symbol, relation.src_symbol))
        | _tokens(name_map.get(relation.dst_symbol, relation.dst_symbol))
        | _tokens(relation.relation)
    )
    scored: list[tuple[float, str, str | None]] = []
    for claim_id in owner_group.get("linked_claim_ids", []):
        claim = claims_by_id.get(claim_id, {})
        claim_tokens = (
            _tokens(claim.get("rule_name"))
            | _tokens(claim.get("claim_text"))
            | _tokens(claim.get("evidence_text"))
            | {str(term).lower() for term in (claim.get("doc_seed_terms") or []) if isinstance(term, str)}
        )
        overlap = len(mechanism_tokens & claim_tokens)
        boost = 0.0
        if claim_id == owner_group.get("primary_claim_id"):
            boost += 3.0
        if claim.get("rule_type") in {"staking", "reward", "slashing"}:
            boost += 0.5
        score = overlap + boost
        if score > 0:
            scored.append((score, claim_id, claim.get("rule_id")))
    scored.sort(reverse=True)
    top = scored[:3]
    linked_rule_ids = [str(rule_id) for _score, _claim_id, rule_id in top if rule_id]
    primary_claim_id = top[0][1] if top else owner_group.get("primary_claim_id")
    primary_rule_id = top[0][2] if top and top[0][2] else None
    return linked_rule_ids, primary_claim_id, primary_rule_id


def _is_fallback_relation(relation: Any) -> bool:
    if getattr(relation.operation, "expression_kind", "") == "group_fallback":
        return True
    return any("group-level fallback relation" in str(span.why or "") for span in relation.evidence)


def _mechanism_summary(src_name: str, dst_name: str, relation: Any, src_role: str, dst_role: str) -> str:
    both_config = src_role in {"config_parameter", "threshold_or_bound"} and dst_role in {"config_parameter", "threshold_or_bound"}
    src_lower = src_name.lower()
    dst_lower = dst_name.lower()
    if relation.relation in {"bounded_by", "compared_with"}:
        if "pruning" in dst_lower and src_lower.startswith("eras"):
            return f"{dst_name} is a pruning state machine that sequentially removes {src_name} era data once it exceeds the retention window."
        if src_role in {"config_parameter", "threshold_or_bound"} and dst_role == "accumulator":
            return f"{dst_name} accumulator is bounded by the configured threshold {src_name} to limit exposure."
        if both_config:
            return f"{dst_name} must not exceed {src_name}; enforced as a safety invariant at genesis."
        if src_role in {"config_parameter", "threshold_or_bound"}:
            return f"{dst_name} is checked against configured bound {src_name} before proceeding."
        if dst_role in {"config_parameter", "threshold_or_bound"}:
            return f"{src_name} must satisfy {dst_name} as a guard condition."
    if relation.relation == "configured_by" and src_role == "config_parameter":
        return f"{dst_name} is influenced by configuration value {src_name}."
    if relation.relation == "derived_from":
        return f"{dst_name} is computed or inferred from {src_name}."
    if relation.relation == "writes_to":
        return f"{src_name} contributes to updating runtime state {dst_name}."
    if relation.relation == "compared_with":
        return f"{src_name} is compared with {dst_name} as part of a guard or normalization check."
    return f"{src_name} interacts with {dst_name} through {relation.relation}."


def _mechanism_title(src_name: str, dst_name: str, relation: Any, src_role: str, dst_role: str) -> str:
    both_config = src_role in {"config_parameter", "threshold_or_bound"} and dst_role in {"config_parameter", "threshold_or_bound"}
    src_lower = src_name.lower()
    dst_lower = dst_name.lower()
    if relation.relation in {"bounded_by", "compared_with"}:
        if "pruning" in dst_lower and src_lower.startswith("eras"):
            return f"{dst_name} prunes {src_name}"
        if src_role in {"config_parameter", "threshold_or_bound"} and dst_role == "accumulator":
            return f"{src_name} bounds {dst_name} accumulator"
        if both_config:
            return f"{dst_name} ≤ {src_name} invariant"
        if src_role in {"config_parameter", "threshold_or_bound"}:
            return f"{src_name} bounds {dst_name}"
        if dst_role in {"config_parameter", "threshold_or_bound"}:
            return f"{dst_name} guards {src_name}"
    if relation.relation == "configured_by":
        return f"{src_name} configures {dst_name}"
    if relation.relation == "writes_to":
        return f"{src_name} updates {dst_name}"
    return f"{src_name} vs {dst_name} check"


def build_mechanism_records(
    groups: list[dict[str, Any]],
    lineages: list[dict[str, Any]],
    relation_records: list[dict[str, Any]],
    role_records: list[dict[str, Any]],
    claims_by_id: dict[str, dict[str, Any]] | None = None,
) -> list[MechanismSummaryRecord]:
    claims_by_id = claims_by_id or {}
    role_map = {record.symbol_id: record.role for record in role_records}
    name_map = {record.symbol_id: record.canonical_name for record in role_records}
    relation_by_id = {edge.edge_id: edge for edge in relation_records}
    lineages_by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lineage in lineages:
        lineages_by_target[lineage.target_symbol].append(lineage)

    # collect all eligible (lineage, relation) pairs across all target groups
    eligible_pairs: list[tuple[Any, Any]] = []
    seen_edge_ids: set[str] = set()
    for target_symbol, lineage_group in lineages_by_target.items():
        for exemplar_candidate in lineage_group:
            eid = exemplar_candidate.origin_chain[1].edge_id or ""
            if eid in seen_edge_ids:
                continue
            rel_candidate = relation_by_id.get(eid)
            if rel_candidate is None or _is_fallback_relation(rel_candidate):
                continue
            src_r = role_map.get(rel_candidate.src_symbol, "unknown")
            dst_r = role_map.get(rel_candidate.dst_symbol, "unknown")
            if _eligible_for_mechanism(rel_candidate, src_r, dst_r):
                seen_edge_ids.add(eid)
                eligible_pairs.append((exemplar_candidate, rel_candidate))

    framework = _dominant_framework(groups)
    records: list[MechanismSummaryRecord] = []
    seen_pairs: set[frozenset[str]] = set()
    counter = itertools.count(1)
    for exemplar, relation in eligible_pairs:
        lineage_group = lineages_by_target.get(exemplar.target_symbol, [exemplar])
        owner_group = next(
            (
                group
                for group in groups
                if any(
                    str(sym.get("symbol_id") or sym.get("symbol")) in {relation.src_symbol, relation.dst_symbol}
                    or name_map.get(relation.src_symbol) == str(sym.get("symbol"))
                    or name_map.get(relation.dst_symbol) == str(sym.get("symbol"))
                    for sym in group.get("symbols", [])
                )
            ),
            {},
        )
        src_role = role_map.get(relation.src_symbol, "unknown")
        dst_role = role_map.get(relation.dst_symbol, "unknown")
        src_name = name_map.get(relation.src_symbol, relation.src_symbol)
        dst_name = name_map.get(relation.dst_symbol, relation.dst_symbol)
        # Framework-generic FP filter (Substrate-generic + Cosmos SDK-generic)
        pair = frozenset({src_name, dst_name})
        is_conditional = pair in _KNOWN_CONDITIONAL_PAIRS
        is_fp, fp_reason = _is_framework_fp(src_name, dst_name, relation, framework)
        if is_fp and not is_conditional:
            continue
        # Filter out mechanisms whose evidence is exclusively from out-of-scope paths
        mech_files = {span.file or "" for span in relation.evidence}
        if mech_files and all(
            any(ex in f for ex in _SUBSTRATE_EXCLUDED_PATHS) for f in mech_files if f
        ):
            continue
        # for hypothesis-sourced edges, require semantic name alignment to avoid false positives
        is_hypothesis = relation.structural_features.get("evidence_kind") not in {"explicit"} if hasattr(relation, "structural_features") else False
        if is_hypothesis and not _hypothesis_names_match(src_name, dst_name, relation.relation):
            continue
        # deduplicate by canonical name pair + relation
        # for safety invariants (config-config bounds), omit relation type so bounded_by and
        # compared_with for the same pair don't both appear as separate mechanisms.
        # for config→state pairs, also collapse bounded_by/compared_with/configured_by so the
        # same pair (e.g. EpochDuration→EpochIndex) doesn't appear twice under different relation types.
        both_config_dedup = (
            src_role in {"config_parameter", "threshold_or_bound"}
            and dst_role in {"config_parameter", "threshold_or_bound"}
            and relation.relation in {"bounded_by", "compared_with"}
        )
        cross_relation_dedup = (
            src_role == "config_parameter"
            and dst_role == "runtime_state"
            and relation.relation in {"configured_by", "writes_to"}
        )
        # Era pruning pairs may appear with both bounded_by and compared_with edges — collapse to one
        era_pruning_dedup = (
            "pruning" in src_name.lower() or "pruning" in dst_name.lower()
            or "earliest" in src_name.lower() or "earliest" in dst_name.lower()
        )
        # config/bound ↔ runtime_state 쌍의 bounded_by+compared_with 동시 발생 collapse
        # (예: SpendPeriod bounds LastSpendPeriod / SpendPeriod guards LastSpendPeriod)
        guard_dedup = (
            (
                src_role in {"config_parameter", "threshold_or_bound"}
                and dst_role in {"runtime_state", "guard_input", "accumulator"}
            ) or (
                dst_role in {"config_parameter", "threshold_or_bound"}
                and src_role in {"runtime_state", "guard_input", "accumulator"}
            )
        ) and relation.relation in {"bounded_by", "compared_with"}
        pair_key: frozenset[str] = (
            frozenset({src_name, dst_name}) if (both_config_dedup or cross_relation_dedup or era_pruning_dedup or guard_dedup)
            else frozenset({src_name, dst_name, relation.relation})
        )
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        mechanism_type, pattern = _mechanism_pattern(relation.relation, src_role, dst_role, src_name, dst_name)
        title = _mechanism_title(src_name, dst_name, relation, src_role, dst_role)
        linked_rule_ids, primary_claim_id, primary_rule_id = _rank_claims(owner_group, relation, claims_by_id, name_map)
        records.append(
            MechanismSummaryRecord(
                mechanism_id=f"mech_{next(counter):06d}",
                mechanism_type=mechanism_type,
                mechanism_pattern=pattern,
                title=title,
                summary=_mechanism_summary(src_name, dst_name, relation, src_role, dst_role),
                symbols=[
                    MechanismSymbolRef(symbol_id=relation.src_symbol, name=src_name, role=src_role),
                    MechanismSymbolRef(symbol_id=relation.dst_symbol, name=dst_name, role=dst_role),
                ],
                relations=[MechanismRelationRef(edge_id=relation.edge_id, relation=relation.relation, operation=relation.operation.type)],
                lineage_refs=[item.lineage_id for item in lineage_group],
                control_profile={
                    "precondition": relation.control_context.get("branch_role") == "precondition",
                    "updates_state": relation.relation == "writes_to",
                    "rejects_on_failure": relation.path_type == "guard_check",
                    "emits_event": relation.operation.type == "emit_event",
                },
                evidence=relation.evidence,
                rule_alignment={
                    "linked_rule_ids": linked_rule_ids,
                    "linked_claim_ids": owner_group.get("linked_claim_ids", []),
                    "primary_claim_id": primary_claim_id,
                    "primary_rule_id": primary_rule_id,
                    "alignment_status": "candidate_match" if linked_rule_ids else "code_only",
                },
                # boost confidence for high-graphcodebert hypothesis edges
                final_confidence=round(
                    max(
                        relation.final_confidence,
                        0.80 if relation.structural_features.get("graphcodebert_pair_similarity", 0) >= 0.92
                        and relation.structural_features.get("evidence_kind") != "explicit"
                        else 0
                    ), 4
                ) if hasattr(relation, "structural_features") else relation.final_confidence,
                needs_review=is_conditional or (
                    False if (
                        hasattr(relation, "structural_features")
                        and relation.structural_features.get("graphcodebert_pair_similarity", 0) >= 0.92
                        and relation.structural_features.get("evidence_kind") != "explicit"
                    ) else relation.needs_review
                ),
            )
        )
    return records


def build_review_queue(role_records: list[dict[str, Any]], relation_records: list[dict[str, Any]]) -> list[ReviewQueueRecord]:
    records: list[ReviewQueueRecord] = []
    counter = itertools.count(1)
    for role in role_records:
        if role.needs_review:
            records.append(
                ReviewQueueRecord(
                    review_id=f"rev_{next(counter):06d}",
                    review_type="role_ambiguity",
                    priority="medium",
                    target_ref=role.symbol_id,
                    issue=f"role confidence is low for {role.canonical_name}",
                    candidate_scores=[{"label": candidate.label, "score": candidate.score} for candidate in role.role_candidates],
                    suggested_action="inspect declaration and dominant usage context",
                    evidence=role.evidence,
                )
            )
    for edge in relation_records:
        if edge.needs_review:
            issue = f"{edge.relation} relation is ambiguous"
            if _is_fallback_relation(edge):
                issue = f"{edge.relation} relation is fallback-only and lacks explicit evidence"
            records.append(
                ReviewQueueRecord(
                    review_id=f"rev_{next(counter):06d}",
                    review_type="relation_ambiguity",
                    priority="high" if edge.final_confidence < 0.58 else "medium",
                    target_ref=edge.edge_id,
                    issue=issue,
                    candidate_scores=[{"label": candidate.label, "score": candidate.score} for candidate in edge.relation_candidates],
                    suggested_action="inspect local guard/update semantics and verify file/function-level evidence",
                    evidence=edge.evidence,
                )
            )
    return records


def build_training_examples(relation_records: list[dict[str, Any]]) -> list[TrainingExampleRecord]:
    records: list[TrainingExampleRecord] = []
    for idx, edge in enumerate(relation_records, start=1):
        records.append(
            TrainingExampleRecord(
                train_id=f"train_{idx:06d}",
                task_type="relation_classification",
                input={
                    "src_symbol_id": edge.src_symbol,
                    "dst_symbol_id": edge.dst_symbol,
                    "context_snippets": [{"file": span.file, "start_line": span.start_line, "end_line": span.end_line} for span in edge.evidence],
                    "structural_features": edge.structural_features,
                },
                label={
                    "relation": edge.relation,
                    "operation": edge.operation.type,
                    "control_context": edge.control_context.get("branch_role"),
                },
                teacher=edge.teacher_signals,
                supervision_level="silver" if edge.final_confidence >= 0.7 else "bronze",
                human_verified=False,
            )
        )
    return records


def build_verification_ready(groups: list[dict[str, Any]], mechanisms: list[dict[str, Any]], relation_records: list[dict[str, Any]], role_records: list[dict[str, Any]]) -> list[VerificationReadyRecord]:
    relation_by_edge = {edge.edge_id: edge for edge in relation_records}
    name_map = {record.symbol_id: record.canonical_name for record in role_records}
    records: list[VerificationReadyRecord] = []
    for idx, mechanism in enumerate(mechanisms, start=1):
        linked_rule_ids = list(mechanism.rule_alignment.get("linked_rule_ids", []))
        primary_rule_id = mechanism.rule_alignment.get("primary_rule_id")
        if primary_rule_id and primary_rule_id not in linked_rule_ids:
            linked_rule_ids.insert(0, primary_rule_id)
        if not linked_rule_ids:
            continue
        edge = relation_by_edge.get(mechanism.relations[0].edge_id)
        if edge is None:
            continue
        if _is_fallback_relation(edge):
            continue
        if edge.operation.operator is None:
            continue
        rule_id = linked_rule_ids[0]
        records.append(
            VerificationReadyRecord(
                verification_unit_id=f"ver_{idx:06d}",
                rule_id=rule_id,
                rule_text=rule_id,
                matched_mechanisms=[mechanism.mechanism_id],
                matched_symbols=[symbol.symbol_id for symbol in mechanism.symbols],
                evidence_bundle=mechanism.evidence,
                normalized_logic={
                    "operator": edge.operation.operator,
                    "lhs": name_map.get(edge.dst_symbol, edge.dst_symbol),
                    "rhs": name_map.get(edge.src_symbol, edge.src_symbol),
                },
                verification_status="supported" if mechanism.final_confidence >= 0.72 else "candidate_support",
                support_confidence=mechanism.final_confidence,
                needs_review=mechanism.needs_review,
            )
        )
    return records
