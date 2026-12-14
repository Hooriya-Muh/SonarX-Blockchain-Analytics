from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class GraphCodeBERTStatus:
    backend: str
    available: bool
    reason: str


class GraphCodeBERTEncoder:
    """
    GraphCodeBERT-ready teacher adapter.

    The loader uses local cached files only so the pipeline can still run when
    network access is restricted.
    """

    def __init__(self, model_name: str = "microsoft/graphcodebert-base"):
        self.model_name = model_name
        self.available = False
        self.reason = "not_initialized"
        self._tokenizer = None
        self._model = None
        self._cache: dict[str, dict[str, Any]] = {}
        try:
            from transformers import AutoModel, AutoTokenizer  # type: ignore

            self._tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self._model = AutoModel.from_pretrained(model_name, local_files_only=True)
            self.available = True
            self.reason = "local_model_available"
        except Exception as exc:
            self.reason = str(exc)

    def status(self) -> GraphCodeBERTStatus:
        return GraphCodeBERTStatus("graphcodebert", self.available, self.reason)

    def encode(self, text: str) -> dict[str, Any]:
        if text in self._cache:
            return self._cache[text]
        if not self.available or self._tokenizer is None or self._model is None:
            result = {
                "backend": "graphcodebert",
                "available": False,
                "embedding_ref": None,
                "reason": self.reason,
            }
            self._cache[text] = result
            return result
        encoded = self._tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model(**encoded)
        pooled_tensor = outputs.last_hidden_state.mean(dim=1)[0].detach().cpu()
        result = {
            "backend": "graphcodebert",
            "available": True,
            "embedding_ref": f"graphcodebert::{abs(hash(text))}",
            "vector_size": int(pooled_tensor.shape[0]),
            "vector": pooled_tensor.tolist(),
        }
        self._cache[text] = result
        return result

    def cosine_similarity(self, left_text: str, right_text: str) -> dict[str, Any]:
        left = self.encode(left_text)
        right = self.encode(right_text)
        if not left.get("available") or not right.get("available"):
            return {
                "backend": "graphcodebert",
                "available": False,
                "score": None,
                "left_embedding_ref": left.get("embedding_ref"),
                "right_embedding_ref": right.get("embedding_ref"),
            }
        left_tensor = torch.tensor(left["vector"], dtype=torch.float32)
        right_tensor = torch.tensor(right["vector"], dtype=torch.float32)
        score = torch.nn.functional.cosine_similarity(
            left_tensor.unsqueeze(0),
            right_tensor.unsqueeze(0),
        ).item()
        return {
            "backend": "graphcodebert",
            "available": True,
            "score": float(score),
            "left_embedding_ref": left.get("embedding_ref"),
            "right_embedding_ref": right.get("embedding_ref"),
        }
