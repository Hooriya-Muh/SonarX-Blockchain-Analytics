from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

import json
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def _tokenize(text: str | None) -> list[str]:
    if not text:
        return []
    normalized = str(text).replace("_", " ")
    return [tok.lower() for tok in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", normalized) if tok]


def relation_features(edge: dict[str, Any]) -> dict[str, Any]:
    ops = edge.get("evidence", {}).get("operations", []) or []
    source = edge.get("from") or ""
    target = edge.get("to") or ""
    via_function = edge.get("via_function") or ""
    source_tokens = set(_tokenize(source))
    target_tokens = set(_tokenize(target))
    function_tokens = set(_tokenize(via_function))
    overlap = len(source_tokens & target_tokens)
    features: dict[str, Any] = {
        "source_entity_type": edge.get("from_entity_type") or "",
        "target_entity_type": edge.get("to_entity_type") or "",
        "source_role": edge.get("source_role") or "",
        "target_role": edge.get("target_role") or "",
        "via_function": via_function,
        "file": edge.get("file") or "",
        "heuristic_relation": edge.get("heuristic_relation") or edge.get("relation") or "",
        "op_count": len(ops),
        "token_overlap": overlap,
        "has_const_target": int(edge.get("to_entity_type") == "constant_source"),
        "has_function_context": int(bool(via_function)),
    }
    for op in ops:
        features[f"op::{op}"] = 1
    for token in sorted(function_tokens)[:8]:
        features[f"fn_tok::{token}"] = 1
    for token in sorted(source_tokens)[:6]:
        features[f"src_tok::{token}"] = 1
    for token in sorted(target_tokens)[:6]:
        features[f"tgt_tok::{token}"] = 1
    return features


def relation_input_text(item: dict[str, Any]) -> str:
    ops = item.get("evidence", {}).get("operations", []) if "evidence" in item else [
        key.split("::", 1)[1]
        for key, value in item.items()
        if key.startswith("op::") and value
    ]
    snippet = (
        item.get("snippet")
        or item.get("function_snippet")
        or item.get("target_snippet")
        or item.get("source_snippet")
        or ""
    )
    lines = [
        f"source={item.get('from') or item.get('source') or ''}",
        f"source_type={item.get('from_entity_type') or item.get('source_entity_type') or ''}",
        f"source_role={item.get('source_role') or ''}",
        f"target={item.get('to') or item.get('target') or ''}",
        f"target_type={item.get('to_entity_type') or item.get('target_entity_type') or ''}",
        f"target_role={item.get('target_role') or ''}",
        f"function={item.get('via_function') or ''}",
        f"heuristic_relation={item.get('heuristic_relation') or item.get('relation') or item.get('label') or ''}",
        f"file={item.get('file') or ''}",
        "operations=" + ",".join(sorted(ops)),
    ]
    if snippet:
        lines.append("snippet=" + str(snippet).replace("\r", " ").replace("\n", " "))
    return "\n".join(lines)


class RelationClassifier:
    def __init__(self, mode: str = "heuristic", artifacts_dir: Path | None = None):
        self.mode = mode
        self.model = None
        self.codebert_model = None
        self.codebert_tokenizer = None
        self.label_map: dict[int, str] = {}
        if mode == "student":
            self.model = self._load_model(artifacts_dir)
            if self.model is None:
                raise FileNotFoundError("relation_model.pkl not found")
        elif mode == "codebert":
            bundle = self._load_codebert_model(artifacts_dir)
            if bundle is None:
                raise FileNotFoundError("codebert_relation_model not found")
            self.codebert_tokenizer, self.codebert_model, self.label_map = bundle

    @staticmethod
    def _load_model(artifacts_dir: Path | None):
        candidate_paths: list[Path] = []
        if artifacts_dir:
            normalized_dir = artifacts_dir if artifacts_dir.is_absolute() else (Path.cwd() / artifacts_dir)
            candidate_paths.append(normalized_dir / "relation_model.pkl")
        root = Path(__file__).resolve().parent / "training" / "artifacts"
        candidate_paths.extend(root.glob("*/relation_model.pkl"))
        candidate_paths.append(root / "relation_model.pkl")
        for path in candidate_paths:
            if path.exists():
                with path.open("rb") as handle:
                    return pickle.load(handle)
        return None

    @staticmethod
    def _load_codebert_model(artifacts_dir: Path | None):
        candidate_dirs: list[Path] = []
        if artifacts_dir:
            normalized_dir = artifacts_dir if artifacts_dir.is_absolute() else (Path.cwd() / artifacts_dir)
            candidate_dirs.append(normalized_dir / "codebert_relation_model")
        root = Path(__file__).resolve().parent / "training" / "artifacts"
        candidate_dirs.extend(root.glob("*/codebert_relation_model"))
        candidate_dirs.append(root / "codebert_relation_model")
        for model_dir in candidate_dirs:
            label_map_path = model_dir / "label_map.json"
            if model_dir.exists() and label_map_path.exists():
                tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
                model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model.to(device)
                model.eval()
                label_map = {int(k): v for k, v in json.loads(label_map_path.read_text(encoding="utf-8")).items()}
                return tokenizer, model, label_map
        return None

    def predict(self, edge: dict[str, Any]) -> tuple[str, float]:
        heuristic = edge.get("heuristic_relation") or edge.get("relation") or "consulted_in"
        if self.codebert_model is not None and self.codebert_tokenizer is not None:
            text = relation_input_text(edge)
            device = next(self.codebert_model.parameters()).device
            encoded = self.codebert_tokenizer(
                text,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                logits = self.codebert_model(**encoded).logits
                probs = torch.softmax(logits, dim=-1)[0]
            best_idx = int(torch.argmax(probs).item())
            return self.label_map.get(best_idx, heuristic), float(probs[best_idx].item())
        if self.model is None:
            return heuristic, 1.0
        vectorizer_model = self.model["vectorizer_model"]
        feats = relation_features(edge)
        probs = vectorizer_model.predict_proba([feats])[0]
        classes = list(vectorizer_model.classes_)
        best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
        return str(classes[best_idx]), float(probs[best_idx])
