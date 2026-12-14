"""
Module 3 - Global Semantic Graph Pipeline.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

MODULE3_DIR = Path(__file__).resolve().parent
if str(MODULE3_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE3_DIR))

from canonical_registry import build_canonical_symbol_records
from call_graph_builder import build_call_graphs
from config import Module3Paths
from const_chain_tracer import trace_const_chains
from data_flow_tracer import trace_data_flows
from edge_typer import build_typed_edges
from function_entity_builder import build_function_entities
from graph_analyzer import flags_for_group, summarize_group
from grouper import group_symbols
from io_utils import read_json, read_jsonl, write_jsonl
from lineage_layer import build_lineage_records
from mechanism_layer import (
    build_mechanism_records,
    build_review_queue,
    build_training_examples,
    build_verification_ready,
)
from process_builder import build_processes
from process_edge_builder import build_process_edges
from relation_classifier import RelationClassifier
from relation_layer import build_relation_records
from relatedness_scorer import RelatednessScorer
from semantic_classifiers import PairSemanticClassifier, RoleSemanticClassifier
from semantic_layer import build_role_records
from semantic_role_inferer import annotate_semantic_roles
from structural_bridge import attach_file_graphs_to_groups, attach_structural_edges_to_groups, ensure_structural_artifacts, merge_symbol_contexts
from proof_unit_reader import load_and_canonicalize_proof_units, index_proof_units_by_symbol
from teacher.graphcodebert_encoder import GraphCodeBERTEncoder
from feature_store import GraphCodeBERTFeatureStore


_RUNTIME_STATE_MARKERS = frozenset("active current epoch era session index next last keys indices authorities".split())
_STRUCTURE_MARKERS = frozenset("keys indices authorities list map set".split())
_PARAMETER_MARKERS = frozenset("duration period offset delay retention threshold minimum maximum min max quota bound limit fee weight reward slash ratio fraction multiplier".split())
_NUMERIC_RE = re.compile(r"^[+-]?[\d][\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?%?$")
_SEMANTIC_ROLE_TO_ROLE = {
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


def _tokenize_semantic(text: str | None) -> set[str]:
    if not text:
        return set()
    return {tok.lower() for tok in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", str(text).replace("_", " ")) if tok}


def _role_anchor_hint(payload: dict) -> str | None:
    canonical = payload["record"]
    members = payload["members"]
    name_tokens = _tokenize_semantic(canonical.canonical_name)
    scope_tokens = {token.lower() for token in canonical.decl.scope_path}
    usage_facts = [fact for member in members for fact in member.get("usage_facts", [])]
    if "config" in scope_tokens or canonical.symbol_kind in {"associated_type", "constant_or_parameter"}:
        if name_tokens & {"min", "max", "limit", "bound", "threshold", "quota", "count", "cap"}:
            return "threshold_or_bound"
        return "config_parameter"
    if any(member.get("evidence_type") == "runtime_state" for member in members):
        if any(str(fact.get("context") or "") in {"state_write", "state_read"} for fact in usage_facts):
            return "runtime_state"
        if name_tokens & {"validators", "nominators", "session", "era", "queue", "active", "current"}:
            return "runtime_state"
    if any(str(fact.get("context") or "") == "threshold_check" for fact in usage_facts) and name_tokens & {"min", "max", "limit", "bound", "threshold", "count"}:
        return "threshold_or_bound"
    return None


def load_symbols(paths: Module3Paths) -> list[dict]:
    path = paths.symbols_path
    if not path.exists():
        print(f"[ERROR] symbols file not found: {path}")
        print("        Run Module 2 first.")
        sys.exit(1)
    excluded = ("templates/", "templates\\", "/template/", "\\template\\")
    records = read_jsonl(path)
    before = len(records)
    records = [r for r in records if not any(f in (r.get("file") or "") for f in excluded)]
    if before != len(records):
        print(f"[pipeline] Filtered {before - len(records)} template-dir symbols")
    print(f"[pipeline] Loaded {len(records)} symbols from {path}")
    return records


def load_claims(paths: Module3Paths) -> list[dict]:
    path = paths.claims_path
    if not path.exists():
        print("[pipeline] WARNING: claims.jsonl not found - code-only grouping only")
        return []
    records = read_jsonl(path)
    print(f"[pipeline] Loaded {len(records)} claims from {path}")
    return records


def load_const_index(paths: Module3Paths) -> dict:
    path = paths.const_index_path
    if not path.exists():
        print("[pipeline] WARNING: const_index.json not found - const chain tracing disabled")
        return {"by_fqname": {}, "by_symbol": {}}
    return read_json(path, {"by_fqname": {}, "by_symbol": {}})


def load_codebert_predictions(paths: Module3Paths) -> dict[str, str]:
    path = paths.evidence_type_predictions_path
    if not path.exists():
        return {}
    preds: dict[str, str] = {}
    for rec in read_jsonl(path):
        sid = rec.get("symbol_id")
        et = rec.get("evidence_type")
        if sid and et:
            preds[sid] = et
    return preds


def _tokenize_symbolish(text: str | None) -> set[str]:
    if not text:
        return set()
    normalized = str(text).replace("_", " ")
    pieces = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", normalized)
    return {tok.lower() for tok in pieces if tok}


def _has_numeric_value(sym: dict) -> bool:
    raw = sym.get("raw_value")
    return raw is not None and bool(_NUMERIC_RE.match(str(raw).strip()))


def _classify_evidence_type(sym: dict, codebert_preds: dict[str, str]) -> str:
    sym_id = sym.get("symbol_id", "")
    symbol = (sym.get("symbol") or "").lower()
    preset = str(sym.get("evidence_type") or "")
    if preset in {"scalar_parameter", "runtime_state", "structural_presence"}:
        return preset
    tokens = _tokenize_symbolish(sym.get("symbol")) | _tokenize_symbolish(sym.get("rule_name")) | _tokenize_symbolish(sym.get("file"))
    lineage = sym.get("lineage") or ""
    if _has_numeric_value(sym):
        return "scalar_parameter"
    if tokens & _PARAMETER_MARKERS and lineage in {"CONFIG", "HARDCODED"}:
        return "scalar_parameter"
    if any(marker in symbol for marker in _RUNTIME_STATE_MARKERS):
        return "runtime_state"
    if tokens & _RUNTIME_STATE_MARKERS and lineage == "GOVERNANCE_DYNAMIC":
        return "runtime_state"
    if any(marker in symbol for marker in _STRUCTURE_MARKERS):
        return "structural_presence"
    if sym_id and sym_id in codebert_preds:
        return codebert_preds[sym_id]
    if sym.get("raw_value") is not None:
        return "scalar_parameter"
    if lineage == "GOVERNANCE_DYNAMIC":
        return "runtime_state"
    # Storage items with state-like names or write context → runtime_state
    sym_kind = str(sym.get("symbol_kind") or "")
    if sym_kind in {"storage", "accessor", "structural_helper"}:
        return "runtime_state"
    state_markers_extra = {"state", "era", "current", "active", "last", "pruning", "index", "cursor", "step"}
    if tokens & state_markers_extra and sym_kind not in {"constant_or_parameter", "const"}:
        return "runtime_state"
    for fact in (sym.get("usage_facts") or []):
        if str(fact.get("context") or "") in {"state_write", "state_read", "storage_write"}:
            return "runtime_state"
    return "semantic"


def classify_evidence_types(groups: list[dict], codebert_preds: dict[str, str]) -> None:
    for group in groups:
        for sym in group.get("symbols", []):
            sym["evidence_type"] = _classify_evidence_type(sym, codebert_preds)


def _bucket_symbols(group: list[dict]) -> dict[str, list[dict]]:
    buckets = {"parameters": [], "runtime_states": [], "structural": [], "semantic": []}
    for sym in group:
        evidence_type = sym.get("evidence_type", "semantic")
        if evidence_type == "scalar_parameter":
            buckets["parameters"].append(sym)
        elif evidence_type == "runtime_state":
            buckets["runtime_states"].append(sym)
        elif evidence_type == "structural_presence":
            buckets["structural"].append(sym)
        else:
            buckets["semantic"].append(sym)
    return buckets


def _sym_to_bucket_entry(sym: dict) -> dict:
    return {
        "symbol": sym.get("symbol"),
        "symbol_id": sym.get("symbol_id"),
        "raw_value": sym.get("raw_value"),
        "file": sym.get("file"),
        "line": sym.get("line"),
        "framework": sym.get("framework"),
        "evidence_type": sym.get("evidence_type"),
        "semantic_role": sym.get("semantic_role"),
        "role_confidence": sym.get("role_confidence"),
        "usage_facts": sym.get("usage_facts", []),
        "onchain_query": sym.get("lineage") == "GOVERNANCE_DYNAMIC",
    }


def _build_doc_claim_snapshot(primary_cid: str | None, claims_by_id: dict) -> dict | None:
    if not primary_cid:
        return None
    claim = claims_by_id.get(primary_cid)
    if not claim:
        return None
    return {
        "claim_id": claim.get("claim_id"),
        "evidence_text": claim.get("evidence_text") or claim.get("claim_text"),
        "doc_value": claim.get("doc_value"),
    }


def _mechanism_name(group: dict, claims_by_id: dict) -> str:
    primary_cid = group.get("primary_claim_id")
    if primary_cid and primary_cid in claims_by_id:
        name = claims_by_id[primary_cid].get("mechanism_name")
        if name:
            return name
    mechanism_id = group.get("mechanism_id", "unknown")
    return mechanism_id.replace("_", " ").replace("/", " ").title()


def _structural_helper_symbols(groups: list[dict], framework: str) -> list[dict]:
    added: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for group in groups:
        existing = {
            (str(sym.get("file") or ""), str(sym.get("symbol") or ""))
            for sym in group.get("symbols", [])
            if sym.get("file") and sym.get("symbol")
        }
        group_helpers: list[dict] = []
        for edge in group.get("structural_edges", []):
            target_kind = str(edge.get("target_kind") or edge.get("to_entity_type") or "")
            target_symbol = str(edge.get("target_symbol") or "")
            file_rel = str(edge.get("file") or "")
            if target_kind not in {"symbol_candidate", "symbol"}:
                continue
            if not target_symbol or not file_rel:
                continue
            key = (file_rel, target_symbol)
            if key in existing or key in seen:
                continue
            helper = {
                "symbol_id": f"structural::{file_rel}::{target_symbol}",
                "symbol": target_symbol,
                "framework": framework,
                "file": file_rel,
                "line": int(edge.get("line") or 0),
                "raw_value": None,
                "lineage": "STRUCTURAL_ONLY",
                "rule_name": target_symbol,
                "claim_origin": "code",
                "linked_claim_ids": list(group.get("linked_claim_ids", [])),
                "assigned_doc_claim_ids": list(group.get("linked_claim_ids", [])),
                "primary_claim_id": group.get("primary_claim_id"),
                "seed_symbol": group.get("mechanism_id"),
                "usage_facts": [
                    {
                        "function": edge.get("function") or edge.get("via_function"),
                        "line": int(edge.get("line") or 0),
                        "context": "state_write" if str(edge.get("edge_type") or "") == "state_write" else "state_read",
                    }
                ],
                "call_edges": [],
                "used_in_functions": [edge.get("function") or edge.get("via_function")] if (edge.get("function") or edge.get("via_function")) else [],
                "evidence_type": "runtime_state",
                "semantic_role": "state.runtime",
                "role_confidence": 0.74,
                "symbol_kind": "structural_helper",
            }
            group_helpers.append(helper)
            added.append(helper)
            seen.add(key)
        if group_helpers:
            group["symbols"].extend(group_helpers)
    return added


def assemble_mechanism_graph(group: dict, claims_by_id: dict) -> dict:
    symbols = group.get("symbols", [])
    buckets = _bucket_symbols(symbols)
    mechanism_name = _mechanism_name(group, claims_by_id)
    group["resolved_mechanism_name"] = mechanism_name
    summary = summarize_group(group)
    return {
        "mechanism_id": group["mechanism_id"],
        "mechanism_name": mechanism_name,
        "mechanism_id_source": group.get("mechanism_id_source"),
        "claim_origin": group.get("claim_origin", "code"),
        "framework": group.get("framework", "unknown"),
        "linked_claim_ids": group.get("linked_claim_ids", []),
        "primary_claim_id": group.get("primary_claim_id"),
        "doc_claim": _build_doc_claim_snapshot(group.get("primary_claim_id"), claims_by_id),
        "parameters": [_sym_to_bucket_entry(s) for s in buckets["parameters"]],
        "runtime_states": [_sym_to_bucket_entry(s) for s in buckets["runtime_states"]],
        "structural": [_sym_to_bucket_entry(s) for s in buckets["structural"]],
        "semantic": [_sym_to_bucket_entry(s) for s in buckets["semantic"]],
        "nodes": [_sym_to_bucket_entry(s) for s in symbols],
        "entities": group.get("entities", []),
        "const_chain": group.get("const_chain", {}),
        "graph_basis": group.get("graph_basis", {}),
        "call_graph": group.get("call_graph", []),
        "data_flow": group.get("data_flow", []),
        "typed_edges": group.get("typed_edges", []),
        "process_edges": group.get("process_edges", []),
        "processes": group.get("processes", []),
        "analysis_summary": summary,
        "analysis_flags": flags_for_group(group),
    }


def run_pipeline(
    chain: str,
    relatedness_model: str = "auto",
    artifacts_dir: Path | None = None,
    relation_model: str = "heuristic",
    relation_artifacts_dir: Path | None = None,
    teacher_backend: str = "graphcodebert",
) -> Path:
    paths = Module3Paths(chain)
    print(f"\n{'=' * 60}")
    print(f"  Module 3 - Global Semantic Graph Builder  |  chain: {chain}")
    print(f"{'=' * 60}\n")

    symbols = load_symbols(paths)
    claims = load_claims(paths)
    const_index = load_const_index(paths)
    codebert_preds = load_codebert_predictions(paths)
    relatedness_scorer = RelatednessScorer(mode=relatedness_model, artifacts_dir=artifacts_dir)
    relation_classifier = RelationClassifier(mode=relation_model, artifacts_dir=relation_artifacts_dir)
    teacher = GraphCodeBERTEncoder()
    claims_by_id = {claim["claim_id"]: claim for claim in claims if claim.get("claim_id")}
    repo_dir_candidates = list((paths.chain_dir / "repos").iterdir()) if (paths.chain_dir / "repos").exists() else []
    repo_dir = repo_dir_candidates[0] if repo_dir_candidates else None
    framework = next((str(sym.get("framework")) for sym in symbols if sym.get("framework") and sym.get("framework") != "unknown"), "unknown")

    print("[pipeline] Step 0: Loading Module 2 structural artifacts ...")
    file_graph_rows, symbol_contexts, structural_edges = ensure_structural_artifacts(
        chain=chain,
        chain_dir=paths.chain_dir,
        repo_dir=repo_dir,
        framework=framework,
        symbols=symbols,
    )
    if symbol_contexts:
        symbols = merge_symbol_contexts(symbols, symbol_contexts)
    print(
        f"[pipeline] Structural artifacts: file_graphs={len(file_graph_rows)} "
        f"symbol_contexts={len(symbol_contexts)} structural_edges={len(structural_edges)}"
    )

    feature_store = GraphCodeBERTFeatureStore(paths.feature_store_path)

    print("[pipeline] Step 1: Grouping symbols ...")
    groups = group_symbols(symbols, claims_by_id, relatedness_scorer=relatedness_scorer, feature_store=feature_store)
    attach_file_graphs_to_groups(groups, file_graph_rows)
    attach_structural_edges_to_groups(groups, structural_edges)
    helper_symbols = _structural_helper_symbols(groups, framework)
    if helper_symbols:
        symbols = symbols + helper_symbols
        print(f"[pipeline] Added structural helper symbols: {len(helper_symbols)}")

    print("[pipeline] Step 2: Classifying evidence types ...")
    classify_evidence_types(groups, codebert_preds)

    print("[pipeline] Step 3: Inferring semantic roles ...")
    annotate_semantic_roles(groups)

    print("[pipeline] Step 4a: Tracing const chains ...")
    trace_const_chains(groups, const_index)

    print("[pipeline] Step 4b: Building call graphs ...")
    build_call_graphs(groups)

    print("[pipeline] Step 4c: Tracing data flows ...")
    file_content_cache: dict[str, list[str]] = {}
    for group in groups:
        for sym in group.get("symbols", []):
            file_rel = sym.get("file") or ""
            if file_rel and file_rel not in file_content_cache:
                abs_path = (repo_dir / file_rel) if repo_dir else Path(file_rel)
                try:
                    file_content_cache[file_rel] = abs_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                except OSError:
                    file_content_cache[file_rel] = []
    trace_data_flows(groups, file_content_cache)

    print("[pipeline] Step 4d: Building function entities ...")
    build_function_entities(groups, file_content_cache)

    print("[pipeline] Step 4e: Inferring typed edges ...")
    build_typed_edges(groups)

    print("[pipeline] Step 4f: Building process edges ...")
    build_process_edges(groups, classifier=relation_classifier)

    print("[pipeline] Step 4g: Assembling processes ...")
    build_processes(groups)

    print("[pipeline] Step 5: Canonicalizing symbols ...")
    canonical_symbols, symbol_to_canonical, canonical_index = build_canonical_symbol_records(symbols)

    weak_role_hints = {}
    role_anchor_hints = {}
    for symbol_id, payload in canonical_index.items():
        members = payload["members"]
        role_anchor_hints[symbol_id] = _role_anchor_hint(payload)
        mapped = next(
            (
                _SEMANTIC_ROLE_TO_ROLE.get(str(member.get("semantic_role")))
                for member in members
                if member.get("semantic_role")
            ),
            None,
        )
        weak_role_hints[symbol_id] = mapped or (
            "config_parameter"
            if any(member.get("evidence_type") == "scalar_parameter" for member in members)
            else "runtime_state"
            if any(member.get("evidence_type") == "runtime_state" for member in members)
            else "unknown"
        )

    print("[pipeline] Step 6: Training semantic classifiers ...")
    resolved_teacher_backend = teacher_backend if teacher.status().available else "heuristic"
    role_classifier = None
    pair_classifier = None
    if resolved_teacher_backend == "graphcodebert":
        role_classifier = RoleSemanticClassifier(teacher, file_content_cache)
        role_training_hints = {
            symbol_id: role_anchor_hints.get(symbol_id) or weak_role_hints.get(symbol_id, "unknown")
            for symbol_id in canonical_index
        }
        role_classifier.fit(canonical_index, role_training_hints)
        pair_classifier = PairSemanticClassifier(teacher, file_content_cache)
        pair_classifier.fit(
            groups,
            {
                str(member.get("symbol_id") or member.get("symbol") or ""):
                (
                    _SEMANTIC_ROLE_TO_ROLE.get(str(member.get("semantic_role")))
                    or ("config_parameter" if member.get("evidence_type") == "scalar_parameter" else "runtime_state" if member.get("evidence_type") == "runtime_state" else "unknown")
                )
                for group in groups
                for member in group.get("symbols", [])
            },
        )
        print(f"[pipeline] role_anchor_hints: {sum(1 for value in role_anchor_hints.values() if value)}")
        print(f"[pipeline] role_classifier metrics: {role_classifier.model.metrics}")
        print(f"[pipeline] pair_relation_classifier metrics: {pair_classifier.relation_model.metrics}")
        print(f"[pipeline] pair_operation_classifier metrics: {pair_classifier.operation_model.metrics}")
        print(f"[pipeline] pair_control_classifier metrics: {pair_classifier.control_model.metrics}")

    print("[pipeline] Step 7: Building semantic roles ...")
    role_records, role_by_symbol = build_role_records(
        canonical_index,
        resolved_teacher_backend,
        teacher=teacher,
        classifier=role_classifier,
    )

    print("[pipeline] Step 8: Building relation edges ...")
    # Load and canonicalize proof units
    print("[pipeline] Loading proof units ...")
    canonical_proof_units: list[dict] = []
    try:
        canonical_proof_units = load_and_canonicalize_proof_units(paths.chain_dir, chain, symbol_to_canonical)
        proof_unit_index = index_proof_units_by_symbol(canonical_proof_units)
        print(f"[pipeline] ProofUnits loaded: {len(canonical_proof_units)} ({len(proof_unit_index)} canonical symbols covered)")
    except Exception as exc:
        print(f"[pipeline] WARNING: proof unit loading failed ({exc})")
        proof_unit_index = {}
    try:
        write_jsonl(paths.artifact_path("proof_units"), canonical_proof_units)
    except Exception:
        pass
    relation_records = build_relation_records(
        groups,
        symbol_to_canonical=symbol_to_canonical,
        canonical_index=canonical_index,
        role_by_symbol=role_by_symbol,
        teacher_backend=resolved_teacher_backend,
        teacher=teacher,
        file_content_cache=file_content_cache,
        classifier=pair_classifier,
        proof_unit_index=proof_unit_index,
    )
    name_map = {rec.symbol_id: rec.canonical_name for rec in role_records}
    feature_store.harvest_from_relations(relation_records, name_map)

    explicit_relation_records = [
        edge for edge in relation_records
        if edge.structural_features.get("evidence_kind") == "explicit"
    ]
    relation_hypotheses = [
        edge for edge in relation_records
        if edge.structural_features.get("evidence_kind") != "explicit"
    ]

    # promote high-quality hypotheses for mechanism candidacy
    # bounded_by/compared_with: threshold 0.92 (structural guard patterns)
    # configured_by: 0.91, only config_parameter→runtime_state + explicit/proof evidence
    # writes_to/passed_to: 0.88, structural or proof evidence only
    # group_fallback exception: very-high-sim (≥0.97) bounded_by/compared_with pairs
    #   are promoted even when group_fallback — tightly coupled config parameter groups
    #   (e.g. parachain slot parameters) represent real relationships even without an
    #   explicit structural edge in the parsed code.
    promoted_hypotheses = [
        edge for edge in relation_hypotheses
        if (
            edge.structural_features.get("evidence_kind") not in {"group_fallback", "implicit"}
            and not any("group-level fallback" in str(span.why or "") for span in edge.evidence)
            and (
                (
                    edge.relation in {"bounded_by", "compared_with"}
                    and edge.structural_features.get("graphcodebert_pair_similarity", 0.0) >= 0.92
                )
                or (
                    edge.relation == "configured_by"
                    and edge.structural_features.get("graphcodebert_pair_similarity", 0.0) >= 0.91
                    and role_by_symbol.get(edge.src_symbol, "unknown") == "config_parameter"
                    and role_by_symbol.get(edge.dst_symbol, "unknown") == "runtime_state"
                    and edge.structural_features.get("evidence_kind") not in {"group_fallback", "implicit"}
                )
                or (
                    edge.relation in {"writes_to", "passed_to"}
                    and edge.structural_features.get("graphcodebert_pair_similarity", 0.0) >= 0.88
                    and edge.structural_features.get("evidence_kind") in {"structural_graph", "proof_unit", "structural_projection"}
                )
            )
        )
        or (
            edge.relation in {"bounded_by", "compared_with"}
            and edge.structural_features.get("graphcodebert_pair_similarity", 0.0) >= 0.97
            and edge.structural_features.get("evidence_kind") == "group_fallback"
        )
    ]
    print(f"[pipeline] Promoted {len(promoted_hypotheses)} high-quality hypotheses for mechanism candidacy")
    mechanism_input_records = explicit_relation_records + promoted_hypotheses
    print("[pipeline] Step 9: Building lineage and mechanisms ...")
    lineage_records = build_lineage_records(mechanism_input_records, role_records)
    mechanism_records = build_mechanism_records(
        groups,
        lineage_records,
        mechanism_input_records,
        role_records,
        claims_by_id=claims_by_id,
    )
    review_records = build_review_queue(role_records, relation_records)
    training_records = build_training_examples(explicit_relation_records)
    verification_records = build_verification_ready(groups, mechanism_records, explicit_relation_records, role_records)

    print("[pipeline] Step 10: Writing layered artifacts ...")
    write_jsonl(paths.artifact_path("canonical_symbols"), canonical_symbols)
    write_jsonl(paths.artifact_path("role_labels"), role_records)
    write_jsonl(paths.artifact_path("relation_edges"), explicit_relation_records)
    write_jsonl(paths.artifact_path("relation_hypotheses"), relation_hypotheses)
    write_jsonl(paths.artifact_path("lineage_paths"), lineage_records)
    write_jsonl(paths.artifact_path("mechanism_summary"), mechanism_records)
    write_jsonl(paths.artifact_path("review_queue"), review_records)
    write_jsonl(paths.artifact_path("training_examples"), training_records)
    write_jsonl(paths.artifact_path("verification_ready"), verification_records)

    print("[pipeline] Step 11: Writing compatibility mechanism graph ...")
    records = [assemble_mechanism_graph(group, claims_by_id) for group in groups]
    out_path = paths.artifact_path("mechanism_graphs")
    write_jsonl(out_path, records)

    docs_count = sum(1 for record in records if record["claim_origin"] in ("docs", "both"))
    code_count = sum(1 for record in records if record["claim_origin"] == "code")
    with_params = sum(1 for record in records if record["parameters"])
    with_data_flow = sum(1 for record in records if record["data_flow"])
    with_typed_edges = sum(1 for record in records if record["typed_edges"])
    with_process_edges = sum(1 for record in records if record["process_edges"])
    with_processes = sum(1 for record in records if record["processes"])
    print(f"\n[pipeline] mechanism_graphs.jsonl written: {len(records)} mechanisms")
    print(f"  docs/both: {docs_count}  |  code-only: {code_count}")
    print(f"  with parameters: {with_params}")
    print(f"  with data_flow: {with_data_flow}")
    print(f"  with typed_edges: {with_typed_edges}")
    print(f"  with process_edges: {with_process_edges}")
    print(f"  with processes: {with_processes}")
    print(f"  canonical symbols: {len(canonical_symbols)}")
    print(f"  role labels: {len(role_records)}")
    print(f"  relation edges: {len(explicit_relation_records)}")
    print(f"  relation hypotheses: {len(relation_hypotheses)}")
    print(f"  lineages: {len(lineage_records)}")
    print(f"  mechanism summaries: {len(mechanism_records)}")
    print(f"  review queue: {len(review_records)}")
    print(f"  verification units: {len(verification_records)}")
    print(f"  teacher backend requested: {teacher_backend}")
    print(f"  teacher backend active: {resolved_teacher_backend}")
    print(f"  teacher status: {teacher.status().reason}")
    print(f"  -> {out_path}")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 3 - Global Semantic Graph Builder")
    parser.add_argument("--blockchain-name", required=True, help="Chain name (e.g. polkadot)")
    parser.add_argument("--relatedness-model", choices=["auto", "student", "none"], default="auto")
    parser.add_argument("--student-artifacts-dir", default=None)
    parser.add_argument("--relation-model", choices=["heuristic", "student", "codebert"], default="heuristic")
    parser.add_argument("--relation-artifacts-dir", default=None)
    parser.add_argument("--teacher-backend", choices=["graphcodebert", "heuristic"], default="graphcodebert")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.student_artifacts_dir) if args.student_artifacts_dir else None
    relation_artifacts_dir = Path(args.relation_artifacts_dir) if args.relation_artifacts_dir else None
    run_pipeline(
        args.blockchain_name,
        relatedness_model=args.relatedness_model,
        artifacts_dir=artifacts_dir,
        relation_model=args.relation_model,
        relation_artifacts_dir=relation_artifacts_dir,
        teacher_backend=args.teacher_backend,
    )


if __name__ == "__main__":
    main()
