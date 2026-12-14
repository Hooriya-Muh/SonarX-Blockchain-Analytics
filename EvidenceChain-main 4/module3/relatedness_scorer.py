from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any


def _tokenize(text: str | None) -> set[str]:
    if not text:
        return set()
    tokens: list[str] = []
    current: list[str] = []
    for char in str(text):
        if char.isalnum():
            current.append(char.lower())
        else:
            if current:
                tokens.append("".join(current))
                current = []
    if current:
        tokens.append("".join(current))
    return set(tokens)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _module_key(file_path: str | None) -> str:
    if not file_path:
        return "unknown"
    parts = str(file_path).replace("\\", "/").split("/")
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return parts[0]


def candidate_pair(sym_a: dict[str, Any], sym_b: dict[str, Any]) -> bool:
    if sym_a.get("symbol_id") == sym_b.get("symbol_id"):
        return False
    same_module = _module_key(sym_a.get("file")) == _module_key(sym_b.get("file"))
    token_overlap = _jaccard(_tokenize(sym_a.get("symbol")), _tokenize(sym_b.get("symbol")))
    shared_functions = {
        fact.get("function")
        for fact in sym_a.get("usage_facts", [])
        if fact.get("function")
    } & {
        fact.get("function")
        for fact in sym_b.get("usage_facts", [])
        if fact.get("function")
    }
    shared_doc_ids = set(sym_a.get("assigned_doc_claim_ids", [])) & set(sym_b.get("assigned_doc_claim_ids", []))
    return bool(same_module or token_overlap >= 0.2 or shared_functions or shared_doc_ids)


def pair_features(sym_a: dict[str, Any], sym_b: dict[str, Any]) -> dict[str, Any]:
    tokens_a = _tokenize(sym_a.get("symbol"))
    tokens_b = _tokenize(sym_b.get("symbol"))
    file_tokens_a = _tokenize(sym_a.get("file"))
    file_tokens_b = _tokenize(sym_b.get("file"))
    shared_functions = {
        fact.get("function")
        for fact in sym_a.get("usage_facts", [])
        if fact.get("function")
    } & {
        fact.get("function")
        for fact in sym_b.get("usage_facts", [])
        if fact.get("function")
    }
    shared_doc_ids = set(sym_a.get("assigned_doc_claim_ids", [])) & set(sym_b.get("assigned_doc_claim_ids", []))
    role_a = sym_a.get("semantic_role") or ""
    role_b = sym_b.get("semantic_role") or ""
    return {
        "module_a": _module_key(sym_a.get("file")),
        "module_b": _module_key(sym_b.get("file")),
        "same_module": int(_module_key(sym_a.get("file")) == _module_key(sym_b.get("file"))),
        "same_lineage": int((sym_a.get("lineage") or "") == (sym_b.get("lineage") or "")),
        "same_role_prefix": int(role_a.split(".", 1)[0] == role_b.split(".", 1)[0]),
        "role_a": role_a,
        "role_b": role_b,
        "token_overlap": round(_jaccard(tokens_a, tokens_b), 4),
        "file_token_overlap": round(_jaccard(file_tokens_a, file_tokens_b), 4),
        "shared_functions": len(shared_functions),
        "shared_doc_ids": len(shared_doc_ids),
        "same_framework": int((sym_a.get("framework") or "") == (sym_b.get("framework") or "")),
        "raw_value_pair": int(sym_a.get("raw_value") is not None and sym_b.get("raw_value") is not None),
        "lineage_a": sym_a.get("lineage") or "",
        "lineage_b": sym_b.get("lineage") or "",
        "symbol_a": sym_a.get("symbol") or "",
        "symbol_b": sym_b.get("symbol") or "",
    }


class RelatednessScorer:
    def __init__(self, mode: str = "auto", artifacts_dir: Path | None = None):
        self.mode = mode
        self.model = None
        if mode in {"auto", "student"}:
            self.model = self._load_model(artifacts_dir)
            if mode == "student" and self.model is None:
                raise FileNotFoundError("mechanism_relatedness_model.pkl not found")

    def _load_model(self, artifacts_dir: Path | None):
        candidate_paths: list[Path] = []
        if artifacts_dir:
            normalized_dir = artifacts_dir if artifacts_dir.is_absolute() else (Path.cwd() / artifacts_dir)
            candidate_paths.append(normalized_dir / "mechanism_relatedness_model.pkl")
        root = Path(__file__).resolve().parent / "training" / "artifacts"
        candidate_paths.extend(root.glob("*/mechanism_relatedness_model.pkl"))
        candidate_paths.append(root / "mechanism_relatedness_model.pkl")
        for path in candidate_paths:
            if path.exists():
                with path.open("rb") as handle:
                    return pickle.load(handle)
        return None

    def score_pair(self, sym_a: dict[str, Any], sym_b: dict[str, Any]) -> float:
        features = pair_features(sym_a, sym_b)
        if self.model is not None:
            predictor = self.model["vectorizer_model"]
            return float(predictor.predict_proba([features])[0][1])
        return self._heuristic_score(features)

    @staticmethod
    def _heuristic_score(features: dict[str, Any]) -> float:
        score = 0.0
        score += 0.4 * float(features["token_overlap"])
        score += 0.2 * float(features["file_token_overlap"])
        score += 0.15 * int(features["same_module"])
        score += 0.1 * int(features["same_role_prefix"])
        score += 0.1 * min(1.0, float(features["shared_functions"]))
        score += 0.2 * min(1.0, float(features["shared_doc_ids"]))
        if features["same_lineage"]:
            score += 0.05
        return min(1.0, score)
