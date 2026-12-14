from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    from semantic_taxonomy import control_context_from_edge, default_relation_candidates, normalize_relation_edge
    from teacher.graphcodebert_encoder import GraphCodeBERTEncoder
except ModuleNotFoundError:
    from module3.semantic_taxonomy import control_context_from_edge, default_relation_candidates, normalize_relation_edge
    from module3.teacher.graphcodebert_encoder import GraphCodeBERTEncoder


ROLE_V1 = (
    "config_parameter",
    "runtime_state",
    "derived_value",
    "threshold_or_bound",
    "accumulator",
    "guard_input",
    "function_output",
    "helper_symbol",
    "identifier_or_key",
    "event_or_record_field",
    "unknown",
)

ROLE_DESCRIPTIONS = {
    "config_parameter": "A declared configuration value, constant, associated type, or chain parameter that governs runtime behavior.",
    "runtime_state": "A storage-backed or runtime-tracked value that represents current blockchain state.",
    "derived_value": "A computed intermediate value derived from other symbols through assignments or calculations.",
    "threshold_or_bound": "A minimum, maximum, cap, quota, threshold, or limiting bound used in comparisons or guards.",
    "accumulator": "A value that aggregates counts, sums, or rolling state over time.",
    "guard_input": "An input value checked in a validation or guard condition before proceeding.",
    "function_output": "A value returned or emitted from a function or handler.",
    "helper_symbol": "A helper, constant source, or support symbol used by other logic.",
    "identifier_or_key": "A key, index, identifier, or map/list selector rather than a state value itself.",
    "event_or_record_field": "A field used in emitted events or structured record payloads.",
    "unknown": "The symbol role is unclear from local declaration and usage evidence.",
}

RELATION_DESCRIPTIONS = {
    "bounded_by": "The destination value is constrained by the source threshold or configuration through a comparison or guard.",
    "derived_from": "The destination value is assigned or computed from the source value through local data flow.",
    "writes_to": "The source value contributes to writing or updating the destination runtime state.",
    "reads_from": "The source or destination participates in reading runtime state during execution.",
    "configured_by": "The destination runtime behavior or state is governed by the source configuration value.",
    "compared_with": "The source and destination values are directly compared in a condition or check.",
    "passed_to": "The source value is passed as an argument into the destination function or accessor.",
    "returned_from": "The source value is returned from the destination function.",
    "field_of": "The source value is a field, member, or key associated with the destination entity.",
    "unknown": "The semantic relation is unclear from the local path evidence.",
}

OPERATION_DESCRIPTIONS = {
    "compared_ge": "A greater-than-or-equal comparison is used in the local path.",
    "compared_gt": "A greater-than comparison is used in the local path.",
    "compared_le": "A less-than-or-equal comparison is used in the local path.",
    "compared_lt": "A less-than comparison is used in the local path.",
    "compared_eq": "An equality comparison is used in the local path.",
    "assigned_add": "The destination is updated by additive assignment.",
    "assigned_sub": "The destination is updated by subtractive assignment.",
    "assigned_mul": "The destination is updated by multiplicative assignment.",
    "assigned_div": "The destination is updated by divisive assignment.",
    "assigned_copy": "The destination directly copies or initializes from another value.",
    "bool_and": "A boolean AND operation is involved in the local path.",
    "bool_or": "A boolean OR operation is involved in the local path.",
    "state_read": "The local path performs a state read.",
    "state_write": "The local path performs a state write.",
    "emit_event": "The local path emits an event.",
    "function_call": "The local path passes through a function call.",
    "return_value": "The local path returns a value from a function.",
}

CONTROL_DESCRIPTIONS = {
    "precondition": "The local path is part of a guard or precondition checked before continuing.",
    "postcondition": "The local path validates a condition after computation or update.",
    "inside_if": "The local path occurs inside an if-branch condition.",
    "inside_loop": "The local path occurs inside a loop body or loop condition.",
    "inside_match": "The local path occurs in a match or case branch.",
    "error_branch": "The local path is associated with a failure or reject branch.",
    "success_branch": "The local path is associated with a normal success branch.",
    "update_phase": "The local path belongs to a state update phase.",
    "emit_phase": "The local path belongs to an event emission phase.",
}


def _snippet(file_path: str, line_no: int, file_content_cache: dict[str, list[str]]) -> str:
    if not file_path or file_path not in file_content_cache:
        return ""
    lines = file_content_cache[file_path]
    idx = max(0, line_no - 1)
    start = max(0, idx - 2)
    end = min(len(lines), idx + 3)
    return "\n".join(lines[start:end]).strip()


def _collect_member_snippets(members: list[dict[str, Any]], file_content_cache: dict[str, list[str]], limit: int = 3) -> list[str]:
    seen: set[tuple[str, int]] = set()
    snippets: list[str] = []
    for member in members:
        key = (str(member.get("file") or ""), int(member.get("line") or 0))
        if key in seen:
            continue
        seen.add(key)
        snippet = _snippet(key[0], key[1], file_content_cache)
        if snippet:
            snippets.append(snippet.replace("\r", " ").replace("\n", " "))
        if len(snippets) >= limit:
            break
    return snippets


def _prototype_candidates(
    teacher: GraphCodeBERTEncoder,
    text: str,
    descriptions: dict[str, str],
) -> list[tuple[str, float]]:
    if not teacher.status().available:
        return []
    rows: list[tuple[str, float]] = []
    for label, description in descriptions.items():
        similarity = teacher.cosine_similarity(
            text,
            f"label={label}\nmeaning={description}",
        ).get("score")
        if similarity is None:
            continue
        score = max(0.0, min(1.0, (float(similarity) + 1.0) / 2.0))
        rows.append((label, score))
    rows.sort(key=lambda item: item[1], reverse=True)
    return rows[:3]


def _blend_candidates(
    primary: ClassificationPrediction | None,
    secondary: list[tuple[str, float]],
    primary_weight: float = 0.7,
    secondary_weight: float = 0.3,
) -> ClassificationPrediction | None:
    fused: dict[str, float] = {}
    if primary is not None:
        for label, score in primary.candidates:
            fused[label] = fused.get(label, 0.0) + (float(score) * primary_weight)
    for label, score in secondary:
        fused[label] = fused.get(label, 0.0) + (float(score) * secondary_weight)
    if not fused:
        return primary
    ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:3]
    return ClassificationPrediction(
        label=ordered[0][0],
        confidence=float(ordered[0][1]),
        candidates=[(str(label), float(score)) for label, score in ordered],
    )


def _role_text(canonical_record: Any, members: list[dict[str, Any]], file_content_cache: dict[str, list[str]]) -> str:
    member = members[0]
    snippet = _snippet(str(member.get("file") or ""), int(member.get("line") or 0), file_content_cache)
    member_snippets = _collect_member_snippets(members, file_content_cache)
    return "\n".join(
        [
            f"symbol={canonical_record.canonical_name}",
            f"symbol_kind={canonical_record.symbol_kind}",
            f"language={canonical_record.language}",
            f"scope={'/'.join(canonical_record.decl.scope_path)}",
            "raw_names=" + ",".join(canonical_record.raw_names[:6]),
            "usage=" + ",".join(str(f.get("context") or "") for m in members for f in (m.get("usage_facts") or [])[:4]),
            "lineage=" + ",".join(sorted({str(m.get('lineage') or '') for m in members})),
            "declaration=" + snippet.replace("\r", " ").replace("\n", " "),
            "usage_snippets=" + " || ".join(member_snippets),
        ]
    )


def _role_features(canonical_record: Any, members: list[dict[str, Any]]) -> list[float]:
    usage_facts = [fact for member in members for fact in (member.get("usage_facts") or [])]
    return [
        float(len(members)),
        float(len(canonical_record.raw_names)),
        float(canonical_record.is_cross_file),
        float(any((m.get("raw_value") is not None) for m in members)),
        float(any(str(m.get("lineage")) == "GOVERNANCE_DYNAMIC" for m in members)),
        float(sum(1 for fact in usage_facts if fact.get("context") == "threshold_check")),
        float(sum(1 for fact in usage_facts if fact.get("context") == "state_write")),
        float(sum(1 for fact in usage_facts if fact.get("context") == "function_param")),
    ]


def _pair_text(src_member: dict[str, Any], dst_member: dict[str, Any] | None, src_role: str, dst_role: str, edge: dict[str, Any], file_content_cache: dict[str, list[str]]) -> str:
    src_snippet = _snippet(str(src_member.get("file") or ""), int(src_member.get("line") or 0), file_content_cache)
    dst = dst_member or {
        "symbol": edge.get("to") or "",
        "file": edge.get("file") or src_member.get("file") or "",
        "line": edge.get("line") or src_member.get("line") or 0,
    }
    dst_snippet = (
        str(edge.get("snippet") or "").strip()
        if dst_member is None and edge.get("snippet")
        else _snippet(str(dst.get("file") or ""), int(dst.get("line") or 0), file_content_cache)
    )
    path_snippet = str(edge.get("snippet") or _snippet(str(edge.get("file") or ""), int(edge.get("line") or src_member.get("line") or 0), file_content_cache)).strip()
    operator = edge.get("operator") or ""
    source_kind = edge.get("from_entity_type") or ""
    target_kind = edge.get("to_entity_type") or edge.get("target_kind") or ""
    evidence_source = edge.get("evidence", {}).get("source") or ""
    return "\n".join(
        [
            f"source={src_member.get('symbol') or ''}",
            f"source_type={source_kind}",
            f"source_role={src_role}",
            f"target={dst.get('symbol') or edge.get('to') or ''}",
            f"target_type={target_kind}",
            f"target_role={dst_role}",
            f"via_function={edge.get('via_function') or ''}",
            f"heuristic_relation={edge.get('relation') or edge.get('type') or ''}",
            f"operator={operator}",
            f"evidence_source={evidence_source}",
            "operations=" + ",".join(edge.get("evidence", {}).get("operations", []) or []),
            "source_declaration=" + src_snippet.replace("\r", " ").replace("\n", " "),
            "path_snippet=" + path_snippet.replace("\r", " ").replace("\n", " "),
            "target_declaration=" + dst_snippet.replace("\r", " ").replace("\n", " "),
        ]
    )


def _pair_features(src_member: dict[str, Any], dst_member: dict[str, Any] | None, edge: dict[str, Any]) -> list[float]:
    dst = dst_member or {
        "file": edge.get("file") or src_member.get("file") or "",
        "raw_value": None,
        "lineage": "",
    }
    ops = edge.get("evidence", {}).get("operations", []) or []
    return [
        float(str(src_member.get("file") or "") == str(dst.get("file") or "")),
        float(bool(edge.get("via_function"))),
        float(len(ops)),
        float(src_member.get("raw_value") is not None),
        float((dst or {}).get("raw_value") is not None),
        float(str(src_member.get("lineage") or "") == "GOVERNANCE_DYNAMIC"),
        float(str((dst or {}).get("lineage") or "") == "GOVERNANCE_DYNAMIC"),
    ]


def _external_target_role(edge: dict[str, Any]) -> str:
    target_type = str(edge.get("to_entity_type") or edge.get("target_kind") or "").lower()
    if target_type == "state":
        return "runtime_state"
    if target_type in {"function", "accessor"}:
        return "function_output"
    if target_type == "constant_source":
        return "helper_symbol"
    return "unknown"


@dataclass
class ClassificationPrediction:
    label: str
    confidence: float
    candidates: list[tuple[str, float]]


class _LinearClassifier:
    def __init__(self) -> None:
        self.encoder = LabelEncoder()
        self.model = LogisticRegression(max_iter=2000, class_weight="balanced")
        self.available = False
        self.metrics: dict[str, float] = {}
        self.class_counts: dict[str, int] = {}

    def fit(self, X: list[list[float]], y: list[str]) -> None:
        labels = [label for label in y if label]
        if len(set(labels)) < 2 or len(X) < 8:
            self.available = False
            self.metrics = {"accuracy": 0.0, "macro_f1": 0.0}
            self.class_counts = dict(Counter(labels))
            return
        classes = Counter(labels)
        filtered_X = []
        filtered_y = []
        for row, label in zip(X, y):
            if classes[label] >= 2:
                filtered_X.append(row)
                filtered_y.append(label)
        if len(set(filtered_y)) < 2:
            self.available = False
            self.metrics = {"accuracy": 0.0, "macro_f1": 0.0}
            self.class_counts = dict(Counter(filtered_y))
            return
        self.class_counts = dict(Counter(filtered_y))
        X_train, X_test, y_train, y_test = train_test_split(
            np.array(filtered_X, dtype=np.float32),
            np.array(filtered_y),
            test_size=0.2,
            random_state=42,
            stratify=np.array(filtered_y),
        )
        y_train_enc = self.encoder.fit_transform(y_train)
        y_test_enc = self.encoder.transform(y_test)
        self.model.fit(X_train, y_train_enc)
        preds = self.model.predict(X_test)
        self.metrics = {
            "accuracy": float(accuracy_score(y_test_enc, preds)),
            "macro_f1": float(f1_score(y_test_enc, preds, average="macro")),
        }
        self.available = True

    def predict(self, row: list[float]) -> ClassificationPrediction | None:
        if not self.available:
            return None
        arr = np.array([row], dtype=np.float32)
        probs = self.model.predict_proba(arr)[0]
        best_idx = int(np.argmax(probs))
        labels = self.encoder.inverse_transform(np.arange(len(probs)))
        ordered = sorted(zip(labels.tolist(), probs.tolist()), key=lambda item: item[1], reverse=True)
        return ClassificationPrediction(
            label=str(labels[best_idx]),
            confidence=float(probs[best_idx]),
            candidates=[(str(label), float(score)) for label, score in ordered[:3]],
        )


class RoleSemanticClassifier:
    def __init__(self, teacher: GraphCodeBERTEncoder, file_content_cache: dict[str, list[str]]):
        self.teacher = teacher
        self.file_content_cache = file_content_cache
        self.model = _LinearClassifier()

    def _row(self, canonical_record: Any, members: list[dict[str, Any]]) -> list[float]:
        text = _role_text(canonical_record, members, self.file_content_cache)
        embedding = self.teacher.encode(text).get("vector") or [0.0] * 768
        return list(embedding) + _role_features(canonical_record, members)

    def fit(self, canonical_index: dict[str, dict[str, Any]], weak_roles: dict[str, str]) -> None:
        X: list[list[float]] = []
        y: list[str] = []
        for symbol_id, payload in canonical_index.items():
            label = weak_roles.get(symbol_id)
            if not label or label == "unknown":
                continue
            X.append(self._row(payload["record"], payload["members"]))
            y.append(label)
        self.model.fit(X, y)

    def predict(self, canonical_record: Any, members: list[dict[str, Any]]) -> ClassificationPrediction | None:
        text = _role_text(canonical_record, members, self.file_content_cache)
        linear = self.model.predict(self._row(canonical_record, members))
        prototypes = _prototype_candidates(self.teacher, text, ROLE_DESCRIPTIONS)
        return _blend_candidates(linear, prototypes, primary_weight=0.72, secondary_weight=0.28)


class PairSemanticClassifier:
    def __init__(self, teacher: GraphCodeBERTEncoder, file_content_cache: dict[str, list[str]]):
        self.teacher = teacher
        self.file_content_cache = file_content_cache
        self.relation_model = _LinearClassifier()
        self.operation_model = _LinearClassifier()
        self.control_model = _LinearClassifier()

    def _row(self, src_member: dict[str, Any], dst_member: dict[str, Any] | None, src_role: str, dst_role: str, edge: dict[str, Any]) -> list[float]:
        text = _pair_text(src_member, dst_member, src_role, dst_role, edge, self.file_content_cache)
        embedding = self.teacher.encode(text).get("vector") or [0.0] * 768
        return list(embedding) + _pair_features(src_member, dst_member, edge)

    def fit(self, groups: list[dict[str, Any]], role_hints: dict[str, str]) -> None:
        X_rel: list[list[float]] = []
        y_rel: list[str] = []
        X_op: list[list[float]] = []
        y_op: list[str] = []
        X_ctrl: list[list[float]] = []
        y_ctrl: list[str] = []
        for group in groups:
            raw_edges: list[dict[str, Any]] = []
            group_symbol_names = {str(sym.get("symbol") or "") for sym in group.get("symbols", []) if sym.get("symbol")}
            for edge in group.get("structural_edges", []):
                raw_edges.append({
                    "from": edge.get("source_symbol"),
                    "to": edge.get("target_symbol"),
                    "to_entity_type": "state" if str(edge.get("target_symbol") or "") in group_symbol_names else str(edge.get("target_kind") or "symbol"),
                    "via_function": edge.get("function"),
                    "relation": edge.get("edge_type"),
                    "file": edge.get("file"),
                    "line": edge.get("line"),
                    "snippet": edge.get("snippet"),
                    "evidence": {
                        "operations": [str(edge.get("operator"))] if edge.get("operator") else [],
                        "function_role": "",
                    },
                })
            raw_edges.extend(group.get("process_edges", []))
            for edge in raw_edges:
                src_name = str(edge.get("from") or "")
                dst_name = str(edge.get("to") or "")
                src_member = next((sym for sym in group.get("symbols", []) if str(sym.get("symbol")) == src_name), None)
                dst_member = next((sym for sym in group.get("symbols", []) if str(sym.get("symbol")) == dst_name), None)
                if src_member is None:
                    continue
                src_symbol_id = str(src_member.get("symbol_id") or src_member.get("symbol") or "")
                dst_symbol_id = str((dst_member or {}).get("symbol_id") or (dst_member or {}).get("symbol") or "")
                src_role = role_hints.get(src_symbol_id, "unknown")
                dst_role = role_hints.get(dst_symbol_id, _external_target_role(edge))
                relation, operation, _path_type, _operator = normalize_relation_edge(edge, src_role, dst_role)
                control = control_context_from_edge(edge, relation).get("branch_role", "success_branch")
                row = self._row(src_member, dst_member, src_role, dst_role, edge)
                if relation != "unknown":
                    X_rel.append(row)
                    y_rel.append(relation)
                X_op.append(row)
                y_op.append(operation)
                X_ctrl.append(row)
                y_ctrl.append(control)
        self.relation_model.fit(X_rel, y_rel)
        self.operation_model.fit(X_op, y_op)
        self.control_model.fit(X_ctrl, y_ctrl)

    def predict(self, src_member: dict[str, Any], dst_member: dict[str, Any] | None, src_role: str, dst_role: str, edge: dict[str, Any]) -> dict[str, ClassificationPrediction | None]:
        row = self._row(src_member, dst_member, src_role, dst_role, edge)
        text = _pair_text(src_member, dst_member, src_role, dst_role, edge, self.file_content_cache)
        relation_linear = self.relation_model.predict(row)
        operation_linear = self.operation_model.predict(row)
        control_linear = self.control_model.predict(row)
        return {
            "relation": _blend_candidates(
                relation_linear,
                _prototype_candidates(self.teacher, text, RELATION_DESCRIPTIONS),
                primary_weight=0.68,
                secondary_weight=0.32,
            ),
            "operation": _blend_candidates(
                operation_linear,
                _prototype_candidates(self.teacher, text, OPERATION_DESCRIPTIONS),
                primary_weight=0.72,
                secondary_weight=0.28,
            ),
            "control": _blend_candidates(
                control_linear,
                _prototype_candidates(self.teacher, text, CONTROL_DESCRIPTIONS),
                primary_weight=0.7,
                secondary_weight=0.3,
            ),
        }
