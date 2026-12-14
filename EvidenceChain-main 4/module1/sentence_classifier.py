# sentence_classifier.py
# Sentence-level DeBERTa classifier. Splits each chunk into individual sentences
# and keeps only those predicted as rule sentences (confidence >= threshold).
#
# Model resolution order:
#   1. --model-dir argument (if provided)
#   2. my_blockchain_classifier/stage2_sentence_classifier/ (dedicated sentence model)
#   3. my_blockchain_classifier/ (chunk model as fallback)
#
# Default confidence threshold: 0.80 (higher than chunk-level to reduce noise)
#
# Numeric boost: sentences that contain explicit numeric values (e.g. "28 eras",
# "5%", "100 validators") get a confidence boost of up to NUMERIC_BOOST so that
# numerically-grounded sentences are less likely to fall below the threshold.

import re
from pathlib import Path
from typing import Optional

import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODULE1_DIR = Path(__file__).resolve().parent

# Sub-directory name for a dedicated sentence-level model (optional)
SENTENCE_MODEL_SUBDIR = "stage2_sentence_classifier"
DEFAULT_MODEL_DIR = MODULE1_DIR / "my_blockchain_classifier"
SENTENCE_CONFIDENCE_THRESHOLD = 0.80

# Numeric boost: added to DeBERTa confidence when the sentence contains explicit
# numeric evidence of a protocol parameter value.  Capped to avoid noise.
NUMERIC_BOOST_MAX = 0.15

# Matches a numeric value followed by a blockchain-domain unit or a plain integer
# of ≥2 digits (avoids boosting on year/item counts that are incidental).
_NUMERIC_UNIT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*"
    r"(?:%|percent|DOT|KSM|ETH|ATOM|AVAX|NEAR|SOL|ADA|planck|milli|micro|nano"
    r"|blocks?|eras?|epochs?|slots?|rounds?|sessions?|days?|hours?|minutes?|seconds?"
    r"|validators?|nominators?|delegators?|stakers?|bps|perbill|permill)",
    re.IGNORECASE,
)
# Also boost on standalone integers ≥ 2 digits (e.g. "28", "100", "1000")
_PLAIN_INT_RE = re.compile(r"\b\d{2,}\b")


def _numeric_boost(text: str) -> float:
    """
    Return a confidence boost (0.0 – NUMERIC_BOOST_MAX) for sentences that
    contain explicit numeric parameter values.

    Unit-qualified numbers (e.g. "28 eras", "5%") get full boost per match.
    Plain integers (e.g. "100") get a smaller per-match boost.
    """
    unit_matches = len(_NUMERIC_UNIT_RE.findall(text))
    plain_matches = len(_PLAIN_INT_RE.findall(text))

    # Unit-qualified numbers are stronger evidence than bare integers
    boost = unit_matches * 0.08 + plain_matches * 0.03
    return min(NUMERIC_BOOST_MAX, boost)


def split_sentences(text: str) -> list[str]:
    """
    Split a text block into sentences using punctuation boundaries.
    Sentences shorter than 20 characters are discarded as too noisy.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 20]


class SentenceClassifier:
    def __init__(self, model_dir: Optional[Path] = None):
        # Resolve which model to load — prefer sentence-specific model if it exists
        sentence_model = DEFAULT_MODEL_DIR / SENTENCE_MODEL_SUBDIR
        if model_dir:
            candidate = model_dir
        elif sentence_model.exists():
            candidate = sentence_model
        else:
            # Fall back to the chunk-level classifier weights
            candidate = DEFAULT_MODEL_DIR

        print(f"[SentenceClassifier] Loading model from {candidate}")
        self.tokenizer = AutoTokenizer.from_pretrained(str(candidate), use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(candidate))
        self.model.eval()

        # Load threshold from file; default to 0.80 for sentence-level
        thresh_path = candidate / "best_threshold.txt"
        if thresh_path.exists():
            with open(thresh_path, "r", encoding="utf-8") as f:
                self.threshold = float(f.read().strip())
        else:
            self.threshold = SENTENCE_CONFIDENCE_THRESHOLD

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"[SentenceClassifier] threshold={self.threshold}, device={self.device}")

    def classify(self, chunks: list[dict]) -> list[dict]:
        """
        Split each chunk into sentences and return those that pass the classifier.

        Args:
            chunks: List of chunk dicts (output of ChunkClassifier.classify).

        Returns:
            List of sentence dicts:
            [{"text": str, "source_url": str, "chunk_index": int, "sentence_confidence": float}, ...]
        """
        results = []
        for chunk in chunks:
            text = chunk.get("chunk_text", "").strip()
            sentences = split_sentences(text)

            for sent in sentences:
                inputs = self.tokenizer(
                    sent, return_tensors="pt", truncation=True, max_length=256
                ).to(self.device)

                with torch.no_grad():
                    logits = self.model(**inputs).logits

                # Probability of being a rule sentence (label=1)
                prob = float(softmax(logits.cpu().numpy(), axis=1)[0][1])

                # Apply numeric boost: sentences with concrete numeric values
                # (e.g. "28 eras", "5%", "100 validators") are more likely to
                # carry quantitative parameter information — push them above threshold.
                boosted = min(1.0, prob + _numeric_boost(sent))

                if boosted >= self.threshold:
                    results.append(self.build_record(chunk, sent, boosted, 1))

        print(f"[SentenceClassifier] {len(results)} rule sentences extracted")
        return results

    @staticmethod
    def build_record(chunk: dict, sentence_text: str, confidence: float, label: int = 1) -> dict:
        """
        Normalize a sentence classification record for persistence and mapping.
        """
        return {
            "text": sentence_text.strip(),
            "source_url": chunk.get("source_url", ""),
            "chunk_index": chunk.get("chunk_index", -1),
            "sentence_confidence": float(confidence),
            "sentence_label": int(label),
            "source_chunk_text": chunk.get("chunk_text", "").strip(),
        }
