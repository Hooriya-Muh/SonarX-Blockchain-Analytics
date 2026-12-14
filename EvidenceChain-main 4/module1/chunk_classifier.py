# chunk_classifier.py
# Chunk-level DeBERTa classifier. Keeps only chunks predicted as label=1
# (technical blockchain content). Consolidates the old blockchain_document_classifier.py
# and filter_label1.py into a single reusable class.
#
# Model: microsoft/deberta-v3-small (fine-tuned, stored in my_blockchain_classifier/)
# Threshold: loaded from my_blockchain_classifier/best_threshold.txt (default: 0.35)
#
# Numeric boost: chunks containing explicit numeric values get a small score
# boost so parameter-bearing chunks are less likely to be filtered out.

import re
from pathlib import Path
from typing import Optional

import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODULE1_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = MODULE1_DIR / "my_blockchain_classifier" / "stage1_chunk_classifier"

# Numeric boost for chunks — smaller than sentence-level to avoid over-filtering
_CHUNK_NUMERIC_BOOST_MAX = 0.08

_CHUNK_NUMERIC_UNIT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*"
    r"(?:%|percent|DOT|KSM|ETH|ATOM|AVAX|NEAR|SOL|ADA|planck"
    r"|blocks?|eras?|epochs?|slots?|sessions?|days?|hours?|seconds?"
    r"|validators?|nominators?|bps|perbill|permill)",
    re.IGNORECASE,
)
_CHUNK_PLAIN_INT_RE = re.compile(r"\b\d{2,}\b")


def _chunk_numeric_features(text: str) -> tuple[int, int]:
    """
    Count numeric spans for boosting.

    Plain integers exclude numbers already matched with an explicit unit so
    values like "28 eras" or "100 validators" do not get counted twice.
    """
    unit_spans = [match.span() for match in _CHUNK_NUMERIC_UNIT_RE.finditer(text)]

    plain_matches = 0
    for match in _CHUNK_PLAIN_INT_RE.finditer(text):
        start, end = match.span()
        if any(start >= unit_start and end <= unit_end for unit_start, unit_end in unit_spans):
            continue
        plain_matches += 1

    return len(unit_spans), plain_matches


def _chunk_numeric_boost(text: str) -> float:
    unit_matches, plain_matches = _chunk_numeric_features(text)
    boost = unit_matches * 0.04 + plain_matches * 0.01
    return min(_CHUNK_NUMERIC_BOOST_MAX, boost)


class ChunkClassifier:
    def __init__(self, model_dir: Optional[Path] = None):
        model_dir = model_dir or DEFAULT_MODEL_DIR
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")

        print(f"[ChunkClassifier] Loading model from {model_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        # Disable dropout and batch norm for deterministic inference
        self.model.eval()

        # Load the threshold tuned during training; fall back to 0.35 if missing
        thresh_path = model_dir / "best_threshold.txt"
        if thresh_path.exists():
            with open(thresh_path, "r", encoding="utf-8") as f:
                self.threshold = float(f.read().strip())
        else:
            self.threshold = 0.35

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"[ChunkClassifier] threshold={self.threshold}, device={self.device}")

    def classify(self, chunks: list[dict]) -> list[dict]:
        """
        Run chunk-level classification. Returns only chunks predicted as label=1.

        Args:
            chunks: List of dicts with at least a "chunk_text" key.

        Returns:
            Filtered list of chunk dicts. Each dict gets a "chunk_confidence" field
            (probability of label=1) added for downstream traceability.
        """
        results = []
        for chunk in chunks:
            text = chunk.get("chunk_text", "").strip()
            if not text:
                continue

            # Tokenize and move to the same device as the model
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=256
            ).to(self.device)

            # Forward pass — no gradient needed for inference
            with torch.no_grad():
                logits = self.model(**inputs).logits

            # Convert logits to probability for the positive class (label=1)
            prob = float(softmax(logits.cpu().numpy(), axis=1)[0][1])
            # Small numeric boost — chunks with explicit numbers are more likely
            # to contain quantitative parameter information
            numeric_boost = _chunk_numeric_boost(text)
            boosted = min(1.0, prob + numeric_boost)
            label = 1 if boosted >= self.threshold else 0

            if label == 1:
                results.append(
                    self.build_record(
                        chunk,
                        confidence=prob,
                        label=label,
                        score=boosted,
                        numeric_boost=numeric_boost,
                    )
                )

        print(f"[ChunkClassifier] {len(chunks)} chunks -> {len(results)} kept (label=1)")
        return results

    @staticmethod
    def build_record(
        chunk: dict,
        confidence: float,
        label: int = 1,
        score: Optional[float] = None,
        numeric_boost: float = 0.0,
    ) -> dict:
        """
        Normalize a chunk classification record so downstream stages can persist it.
        """
        record = {
            "chunk_text": chunk.get("chunk_text", "").strip(),
            "source_url": chunk.get("source_url", ""),
            "chunk_index": chunk.get("chunk_index", -1),
            "chunk_confidence": float(confidence),
            "chunk_label": int(label),
        }
        if score is not None:
            record["chunk_score"] = float(score)
        if numeric_boost:
            record["chunk_numeric_boost"] = float(numeric_boost)
        return record
