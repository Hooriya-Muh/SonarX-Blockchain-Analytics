from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class EvidenceSpan:
    file: str
    start_line: int
    end_line: int
    why: str | None = None
    snippet_id: str | None = None


@dataclass
class CanonicalDecl:
    file: str
    start_line: int
    end_line: int
    node_type: str
    scope_path: list[str]


@dataclass
class ReferenceSite:
    file: str
    start_line: int
    end_line: int
    context_type: str


@dataclass
class CanonicalSymbolRecord:
    symbol_id: str
    canonical_name: str
    symbol_kind: str
    language: str
    module_path: list[str]
    raw_names: list[str]
    decl: CanonicalDecl
    references: list[ReferenceSite]
    canonicalization_signals: dict[str, Any]
    is_cross_file: bool
    canonicalization_confidence: float


@dataclass
class RoleCandidate:
    label: str
    score: float


@dataclass
class RoleLabelRecord:
    symbol_id: str
    canonical_name: str
    role: str
    role_candidates: list[RoleCandidate]
    role_features: dict[str, Any]
    evidence: list[EvidenceSpan]
    teacher_signals: dict[str, Any]
    final_confidence: float
    needs_review: bool


@dataclass
class RelationCandidate:
    label: str
    score: float


@dataclass
class RelationOperation:
    type: str
    expression_kind: str
    operator: str | None


@dataclass
class RelationEdgeRecord:
    edge_id: str
    src_symbol: str
    dst_symbol: str
    relation: str
    relation_candidates: list[RelationCandidate]
    direction: str
    operation: RelationOperation
    path_type: str
    control_context: dict[str, Any]
    scope_context: dict[str, Any]
    structural_features: dict[str, Any]
    evidence: list[EvidenceSpan]
    teacher_signals: dict[str, Any]
    final_confidence: float
    needs_review: bool


@dataclass
class LineageNode:
    node_type: str
    symbol_id: str | None = None
    edge_id: str | None = None
    name: str | None = None
    role: str | None = None
    relation: str | None = None
    operation: str | None = None


@dataclass
class LineagePathRecord:
    lineage_id: str
    target_symbol: str
    target_name: str
    origin_chain: list[LineageNode]
    path_summary: str
    origin_type: str
    path_files: list[str]
    path_hops: int
    evidence: list[EvidenceSpan]
    final_confidence: float
    needs_review: bool


@dataclass
class MechanismSymbolRef:
    symbol_id: str
    name: str
    role: str


@dataclass
class MechanismRelationRef:
    edge_id: str
    relation: str
    operation: str


@dataclass
class MechanismSummaryRecord:
    mechanism_id: str
    mechanism_type: str
    mechanism_pattern: str
    title: str
    summary: str
    symbols: list[MechanismSymbolRef]
    relations: list[MechanismRelationRef]
    lineage_refs: list[str]
    control_profile: dict[str, Any]
    evidence: list[EvidenceSpan]
    rule_alignment: dict[str, Any]
    final_confidence: float
    needs_review: bool


@dataclass
class ReviewQueueRecord:
    review_id: str
    review_type: str
    priority: str
    target_ref: str
    issue: str
    candidate_scores: list[dict[str, Any]]
    suggested_action: str
    evidence: list[EvidenceSpan]
    status: str = "open"


@dataclass
class TrainingExampleRecord:
    train_id: str
    task_type: str
    input: dict[str, Any]
    label: dict[str, Any]
    teacher: dict[str, Any]
    supervision_level: str
    human_verified: bool


@dataclass
class VerificationReadyRecord:
    verification_unit_id: str
    rule_id: str
    rule_text: str
    matched_mechanisms: list[str]
    matched_symbols: list[str]
    evidence_bundle: list[EvidenceSpan]
    normalized_logic: dict[str, Any]
    verification_status: str
    support_confidence: float
    needs_review: bool


@dataclass
class ProofUnitRecord:
    proof_unit_id: str
    unit_type: str
    file: str
    function: str
    line_start: int
    line_end: int
    symbols: list[dict]
    operator: str | None
    snippet: str
    evidence_strength: str
