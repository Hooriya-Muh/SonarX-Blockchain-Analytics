from __future__ import annotations

from typing import Any

from schemas import EvidenceSpan, RoleCandidate, RoleLabelRecord
from teacher.graphcodebert_encoder import GraphCodeBERTEncoder
from semantic_classifiers import RoleSemanticClassifier


ROLE_MAP = {
    "parameter.threshold": "threshold_or_bound",
    "parameter.duration": "config_parameter",
    "parameter.multiplier": "derived_value",
    "parameter.conversion": "derived_value",
    "parameter.scalar": "config_parameter",
    "state.queue": "runtime_state",
    "state.membership": "runtime_state",
    "state.current": "runtime_state",
    "state.governed": "runtime_state",
    "state.runtime": "runtime_state",
    "structure.index": "identifier_or_key",
    "structure.presence": "identifier_or_key",
    "function.calculation": "derived_value",
    "function.guard": "guard_input",
    "function.transition": "function_output",
    "handler.reward": "function_output",
    "handler.slash": "function_output",
    "semantic.other": "unknown",
}


def _tokenize(text: str | None) -> set[str]:
    if not text:
        return set()
    pieces: list[str] = []
    current: list[str] = []
    for char in str(text):
        if char.isalnum():
            current.append(char.lower())
        else:
            if current:
                pieces.append("".join(current))
                current = []
    if current:
        pieces.append("".join(current))
    return set(pieces)


def _camel_tokens(text: str | None) -> set[str]:
    import re
    if not text:
        return set()
    pieces = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", str(text).replace("_", " "))
    return {p.lower() for p in pieces if p}


def _anchor_role(canonical: Any, members: list[dict[str, Any]]) -> tuple[str | None, float]:
    scope_tokens = {token.lower() for token in canonical.decl.scope_path}
    name_tokens = _tokenize(canonical.canonical_name)
    name_camel = _camel_tokens(canonical.canonical_name)
    canonical_lower = (canonical.canonical_name or "").lower()
    usage_facts = [fact for member in members for fact in member.get("usage_facts", [])]
    _BOUND_KW = {"min", "max", "limit", "bound", "threshold", "quota", "cap", "pruning", "watermark"}
    _STATE_KW = {"state", "era", "current", "active", "last", "index", "cursor", "step", "queue"}
    # storage_or_config: bound keywords take priority, then state keywords
    if canonical.symbol_kind in {"storage_or_config", "storage", "accessor"}:
        if name_camel & _BOUND_KW:
            return "threshold_or_bound", 0.92
        if name_camel & _STATE_KW or any(kw in canonical_lower for kw in _STATE_KW):
            return "runtime_state", 0.88
    # Epoch duration/length config constants (e.g. T::EpochDuration in BABE, T::EpochLength in SASSAFRAS)
    if name_camel & {"duration", "length"} and "epoch" in canonical_lower and not (name_camel & _BOUND_KW):
        return "config_parameter", 0.90
    if "config" in scope_tokens or canonical.symbol_kind in {"associated_type", "constant_or_parameter"}:
        if name_tokens & {"min", "max", "limit", "bound", "threshold", "quota", "count", "cap"}:
            return "threshold_or_bound", 0.94
        return "config_parameter", 0.92
    if any(member.get("evidence_type") == "runtime_state" for member in members):
        if any(str(fact.get("context") or "") == "state_write" for fact in usage_facts):
            return "runtime_state", 0.91
        _RT_KW = {"validators", "nominators", "session", "era", "queue", "active", "current"} | _STATE_KW
        if name_camel & _RT_KW or any(kw in canonical_lower for kw in _RT_KW):
            return "runtime_state", 0.88
    if any(str(fact.get("context") or "") == "threshold_check" for fact in usage_facts) and name_tokens & {"min", "max", "limit", "bound", "threshold", "count"}:
        return "threshold_or_bound", 0.89
    if canonical.symbol_kind == "function_item":
        return "function_output", 0.82
    semantic_roles = [
        ROLE_MAP.get(str(member.get("semantic_role")))
        for member in members
        if member.get("semantic_role") in ROLE_MAP
    ]
    if semantic_roles:
        return semantic_roles[0], 0.8
    return None, 0.0


def _fallback_role(members: list[dict[str, Any]]) -> str:
    for member in members:
        evidence_type = member.get("evidence_type")
        if evidence_type == "scalar_parameter":
            return "config_parameter"
        if evidence_type == "runtime_state":
            return "runtime_state"
    return "unknown"


def _candidate_scores(role: str) -> list[RoleCandidate]:
    presets = {
        "config_parameter": [("config_parameter", 0.92), ("threshold_or_bound", 0.67), ("derived_value", 0.12)],
        "runtime_state": [("runtime_state", 0.9), ("guard_input", 0.35), ("identifier_or_key", 0.18)],
        "threshold_or_bound": [("threshold_or_bound", 0.91), ("config_parameter", 0.75), ("guard_input", 0.22)],
        "derived_value": [("derived_value", 0.84), ("function_output", 0.44), ("config_parameter", 0.16)],
        "guard_input": [("guard_input", 0.82), ("runtime_state", 0.38), ("unknown", 0.14)],
    }
    rows = presets.get(role, [(role, 0.62), ("unknown", 0.41), ("helper_symbol", 0.18)])
    return [RoleCandidate(label, score) for label, score in rows]


def build_role_records(
    canonical_index: dict[str, dict[str, Any]],
    teacher_backend: str,
    teacher: GraphCodeBERTEncoder | None = None,
    classifier: RoleSemanticClassifier | None = None,
) -> tuple[list[RoleLabelRecord], dict[str, str]]:
    records: list[RoleLabelRecord] = []
    role_by_symbol: dict[str, str] = {}
    for symbol_id, payload in canonical_index.items():
        members = payload["members"]
        canonical = payload["record"]
        anchor_role, anchor_confidence = _anchor_role(canonical, members)
        source_role = next(
            (ROLE_MAP.get(str(member.get("semantic_role"))) for member in members if member.get("semantic_role") in ROLE_MAP),
            None,
        )
        final_role = anchor_role or source_role or _fallback_role(members)
        heuristic_candidates = _candidate_scores(final_role)
        prediction = classifier.predict(canonical, members) if classifier is not None else None
        if prediction is not None:
            fused: dict[str, float] = {candidate.label: candidate.score * 0.25 for candidate in heuristic_candidates}
            if anchor_role is not None:
                fused[anchor_role] = fused.get(anchor_role, 0.0) + (anchor_confidence * 0.45)
            for label, score in prediction.candidates:
                fused[label] = fused.get(label, 0.0) + (score * 0.65)
            ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:3]
            final_role = ordered[0][0]
            candidates = [RoleCandidate(label, round(min(0.999, score), 6)) for label, score in ordered]
            confidence = round(min(0.999, ordered[0][1]), 4)
        else:
            candidates = heuristic_candidates
            confidence = round(min(0.999, max(anchor_confidence, max(candidate.score for candidate in candidates))), 4)
        teacher_embedding_ref = None
        if teacher_backend == "graphcodebert" and teacher is not None:
            prompt = "\n".join(
                [
                    f"symbol={canonical.canonical_name}",
                    f"symbol_kind={canonical.symbol_kind}",
                    f"language={canonical.language}",
                    f"scope={'/'.join(canonical.decl.scope_path)}",
                    f"role_guess={final_role}",
                    "evidence="
                    + "; ".join(
                        f"{member.get('file')}:{member.get('line')}:{member.get('lineage')}"
                        for member in members[:4]
                    ),
                ]
            )
            teacher_embedding_ref = teacher.encode(prompt).get("embedding_ref")
        role_record = RoleLabelRecord(
            symbol_id=symbol_id,
            canonical_name=canonical.canonical_name,
            role=final_role,
            role_candidates=candidates,
            role_features={
                "decl_node_type": canonical.decl.node_type,
                "scope_path": canonical.decl.scope_path,
                "used_in_comparison": any("threshold_check" in str(fact.get("context")) for member in members for fact in member.get("usage_facts", [])),
                "used_in_assignment": any("multiplicative_factor" in str(fact.get("context")) for member in members for fact in member.get("usage_facts", [])),
                "used_in_state_write": any("state_write" in str(fact.get("context")) for member in members for fact in member.get("usage_facts", [])),
                "is_function_parameter": any("function_param" in str(fact.get("context")) for member in members for fact in member.get("usage_facts", [])),
                "is_storage_access": any(str(member.get("lineage")) == "GOVERNANCE_DYNAMIC" for member in members),
            },
            evidence=[
                EvidenceSpan(
                    file=str(member.get("file") or ""),
                    start_line=int(member.get("line") or 0),
                    end_line=int(member.get("line") or 0),
                    why="role evidence",
                )
                for member in members[:8]
            ],
            teacher_signals={
                "graphcodebert_used": teacher_backend == "graphcodebert",
                "embedding_ref": teacher_embedding_ref or (f"emb_{symbol_id}_v1" if teacher_backend == "graphcodebert" else None),
                "teacher_confidence": confidence,
            },
            final_confidence=confidence,
            needs_review=confidence < 0.62 or final_role == "unknown",
        )
        records.append(role_record)
        role_by_symbol[symbol_id] = final_role
    return records, role_by_symbol
