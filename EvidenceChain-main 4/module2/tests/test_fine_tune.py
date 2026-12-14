"""
DQ-60 — Tests for Cross-Encoder Fine-Tuning pipeline (DQ-85/86/87/88).

Unit tests mock Ollama HTTP calls and CrossEncoder so they run without
a live LLaMA instance or GPU.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from module2.fine_tune import (
    _label_pair_prompt,
    _call_ollama_label,
    generate_pairs,
    evaluate,
)


# ---------------------------------------------------------------------------
# Sample data helpers
# ---------------------------------------------------------------------------

def _rules(n=3):
    return [
        {
            "rule_id": f"rule-{i:03}",
            "rule_name": f"Slash Fraction Rule {i}",
            "evidence_text": f"The slash fraction should be {i * 5}%",
        }
        for i in range(n)
    ]


def _symbols(n=5):
    return [
        {
            "symbol_id": f"sym-{i:03}",
            "name": f"DefaultSlashFraction{i}",
            "context": f"const DefaultSlashFraction{i} = {i * 5}",
            "lineage": "hardcoded",
        }
        for i in range(n)
    ]


def _write_jsonl(path: Path, records: list):
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------------------
# DQ-85 — _label_pair_prompt()
# ---------------------------------------------------------------------------

class TestLabelPairPrompt:
    def test_returns_string(self):
        prompt = _label_pair_prompt("Slash Rule", "5% slash", "DefaultSlashFraction", "const = 5")
        assert isinstance(prompt, str)

    def test_contains_rule_name(self):
        prompt = _label_pair_prompt("Slash Rule", "5% slash", "DefaultSlashFraction", "const = 5")
        assert "Slash Rule" in prompt

    def test_contains_symbol_name(self):
        prompt = _label_pair_prompt("Slash Rule", "5% slash", "DefaultSlashFraction", "const = 5")
        assert "DefaultSlashFraction" in prompt

    def test_ends_with_answer_marker(self):
        prompt = _label_pair_prompt("Slash Rule", "5% slash", "DefaultSlashFraction", "const = 5")
        assert prompt.endswith("Answer:")

    def test_truncates_long_evidence(self):
        long_evidence = "x" * 1000
        prompt = _label_pair_prompt("Rule", long_evidence, "Symbol", "ctx")
        # Evidence is truncated to 300 chars in the prompt
        assert len(prompt) < 2000

    def test_truncates_long_context(self):
        long_ctx = "y" * 1000
        prompt = _label_pair_prompt("Rule", "evidence", "Symbol", long_ctx)
        assert len(prompt) < 2000


# ---------------------------------------------------------------------------
# DQ-85 — _call_ollama_label()
# ---------------------------------------------------------------------------

class TestCallOllamaLabel:
    @patch("requests.post")
    def test_returns_1_for_positive(self, mock_post):
        mock_post.return_value.json.return_value = {"response": "1"}
        mock_post.return_value.raise_for_status = lambda: None
        result = _call_ollama_label("prompt")
        assert result == 1

    @patch("requests.post")
    def test_returns_0_for_negative(self, mock_post):
        mock_post.return_value.json.return_value = {"response": "0"}
        mock_post.return_value.raise_for_status = lambda: None
        result = _call_ollama_label("prompt")
        assert result == 0

    @patch("requests.post")
    def test_returns_0_for_empty_response(self, mock_post):
        mock_post.return_value.json.return_value = {"response": ""}
        mock_post.return_value.raise_for_status = lambda: None
        result = _call_ollama_label("prompt")
        assert result == 0

    @patch("requests.post")
    def test_returns_1_when_response_contains_1(self, mock_post):
        mock_post.return_value.json.return_value = {"response": " 1 "}
        mock_post.return_value.raise_for_status = lambda: None
        result = _call_ollama_label("prompt")
        assert result == 1

    @patch("requests.post")
    def test_posts_to_correct_url(self, mock_post):
        mock_post.return_value.json.return_value = {"response": "0"}
        mock_post.return_value.raise_for_status = lambda: None
        _call_ollama_label("prompt", url="http://custom:11434/api/generate")
        call_url = mock_post.call_args[0][0]
        assert call_url == "http://custom:11434/api/generate"

    @patch("requests.post")
    def test_uses_specified_model(self, mock_post):
        mock_post.return_value.json.return_value = {"response": "0"}
        mock_post.return_value.raise_for_status = lambda: None
        _call_ollama_label("prompt", model="llama3.1:70b")
        payload = mock_post.call_args[1]["json"]
        assert payload["model"] == "llama3.1:70b"


# ---------------------------------------------------------------------------
# DQ-85/86 — generate_pairs()
# ---------------------------------------------------------------------------

class TestGeneratePairs:
    @patch("requests.post")
    def test_output_file_created(self, mock_post):
        mock_post.return_value.json.return_value = {"response": "1"}
        mock_post.return_value.raise_for_status = lambda: None
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path = Path(tmp) / "symbols.jsonl"
            out_path = Path(tmp) / "train_pairs.jsonl"
            _write_jsonl(rules_path, _rules(1))
            _write_jsonl(syms_path, _symbols(3))
            generate_pairs(rules_path, syms_path, out_path)
            assert out_path.exists()

    @patch("requests.post")
    def test_output_records_are_valid_json(self, mock_post):
        mock_post.return_value.json.return_value = {"response": "0"}
        mock_post.return_value.raise_for_status = lambda: None
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path = Path(tmp) / "symbols.jsonl"
            out_path = Path(tmp) / "train_pairs.jsonl"
            _write_jsonl(rules_path, _rules(1))
            _write_jsonl(syms_path, _symbols(3))
            generate_pairs(rules_path, syms_path, out_path)
            for line in out_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    assert "rule_id" in rec
                    assert "symbol_id" in rec
                    assert "query" in rec
                    assert "document" in rec
                    assert "label" in rec

    @patch("requests.post")
    def test_label_is_0_or_1(self, mock_post):
        mock_post.return_value.json.return_value = {"response": "1"}
        mock_post.return_value.raise_for_status = lambda: None
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path = Path(tmp) / "symbols.jsonl"
            out_path = Path(tmp) / "train_pairs.jsonl"
            _write_jsonl(rules_path, _rules(2))
            _write_jsonl(syms_path, _symbols(4))
            generate_pairs(rules_path, syms_path, out_path)
            for line in out_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    assert rec["label"] in (0, 1)

    @patch("requests.post")
    def test_returns_summary_counts(self, mock_post):
        mock_post.return_value.json.return_value = {"response": "1"}
        mock_post.return_value.raise_for_status = lambda: None
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path = Path(tmp) / "symbols.jsonl"
            out_path = Path(tmp) / "train_pairs.jsonl"
            _write_jsonl(rules_path, _rules(1))
            _write_jsonl(syms_path, _symbols(3))
            counts = generate_pairs(rules_path, syms_path, out_path)
            assert "pairs_generated" in counts
            assert "positives" in counts
            assert "negatives" in counts
            assert "errors" in counts

    @patch("requests.post")
    def test_max_rules_limits_processing(self, mock_post):
        mock_post.return_value.json.return_value = {"response": "0"}
        mock_post.return_value.raise_for_status = lambda: None
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path = Path(tmp) / "symbols.jsonl"
            out_path_1 = Path(tmp) / "pairs_all.jsonl"
            out_path_2 = Path(tmp) / "pairs_limited.jsonl"
            _write_jsonl(rules_path, _rules(4))
            _write_jsonl(syms_path, _symbols(3))
            generate_pairs(rules_path, syms_path, out_path_1)
            generate_pairs(rules_path, syms_path, out_path_2, max_rules=1)
            lines_all = [l for l in out_path_1.read_text().splitlines() if l.strip()]
            lines_limited = [l for l in out_path_2.read_text().splitlines() if l.strip()]
            assert len(lines_limited) < len(lines_all)

    @patch("requests.post")
    def test_ollama_error_counted_not_raised(self, mock_post):
        mock_post.side_effect = Exception("connection refused")
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path = Path(tmp) / "symbols.jsonl"
            out_path = Path(tmp) / "train_pairs.jsonl"
            # Use rules/symbols where all are candidates (name overlap)
            rules = [{"rule_id": "r-000", "rule_name": "slash fraction",
                      "evidence_text": "slash fraction penalty"}]
            symbols = [{"symbol_id": "s-000", "name": "slash_fraction",
                        "context": "const slash_fraction = 5"}]
            _write_jsonl(rules_path, rules)
            _write_jsonl(syms_path, symbols)
            counts = generate_pairs(rules_path, syms_path, out_path)
            assert counts["errors"] >= 1

    @patch("requests.post")
    def test_negatives_get_label_0_without_llama_call(self, mock_post):
        """Forced negatives (random sample) should not call Ollama."""
        mock_post.return_value.json.return_value = {"response": "1"}
        mock_post.return_value.raise_for_status = lambda: None
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path = Path(tmp) / "symbols.jsonl"
            out_path = Path(tmp) / "train_pairs.jsonl"
            # Rule name "xyz" won't match any symbol name, so all go to negatives
            rules = [{"rule_id": "r-000", "rule_name": "xyz",
                      "evidence_text": "xyz threshold"}]
            _write_jsonl(rules_path, rules)
            _write_jsonl(syms_path, _symbols(3))
            generate_pairs(rules_path, syms_path, out_path)
            for line in out_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    assert rec["label"] == 0
            # No Ollama calls needed for forced negatives
            mock_post.assert_not_called()


# ---------------------------------------------------------------------------
# DQ-88 — evaluate()
# ---------------------------------------------------------------------------

class TestEvaluate:
    def _make_ground_truth(self, path: Path, pairs: list):
        with path.open("w") as f:
            for p in pairs:
                f.write(json.dumps(p) + "\n")

    @patch("sentence_transformers.CrossEncoder")
    def test_returns_metrics_dict(self, MockCE):
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.9, 0.1, 0.8, 0.2]
        MockCE.return_value = mock_model
        with tempfile.TemporaryDirectory() as tmp:
            gt_path = Path(tmp) / "ground_truth.jsonl"
            self._make_ground_truth(gt_path, [
                {"query": "q1", "document": "d1", "label": 1},
                {"query": "q2", "document": "d2", "label": 0},
                {"query": "q3", "document": "d3", "label": 1},
                {"query": "q4", "document": "d4", "label": 0},
            ])
            metrics = evaluate(Path(tmp) / "model", gt_path)
            for key in ("accuracy", "precision", "recall", "f1", "total"):
                assert key in metrics

    @patch("sentence_transformers.CrossEncoder")
    def test_total_matches_ground_truth_size(self, MockCE):
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.9, 0.1, 0.8]
        MockCE.return_value = mock_model
        with tempfile.TemporaryDirectory() as tmp:
            gt_path = Path(tmp) / "ground_truth.jsonl"
            self._make_ground_truth(gt_path, [
                {"query": "q1", "document": "d1", "label": 1},
                {"query": "q2", "document": "d2", "label": 0},
                {"query": "q3", "document": "d3", "label": 1},
            ])
            metrics = evaluate(Path(tmp) / "model", gt_path)
            assert metrics["total"] == 3

    @patch("sentence_transformers.CrossEncoder")
    def test_perfect_predictions_give_f1_1(self, MockCE):
        mock_model = MagicMock()
        # All predictions correct: 0.9 → 1, 0.1 → 0
        mock_model.predict.return_value = [0.9, 0.1, 0.9, 0.1]
        MockCE.return_value = mock_model
        with tempfile.TemporaryDirectory() as tmp:
            gt_path = Path(tmp) / "ground_truth.jsonl"
            self._make_ground_truth(gt_path, [
                {"query": "q1", "document": "d1", "label": 1},
                {"query": "q2", "document": "d2", "label": 0},
                {"query": "q3", "document": "d3", "label": 1},
                {"query": "q4", "document": "d4", "label": 0},
            ])
            metrics = evaluate(Path(tmp) / "model", gt_path)
            assert metrics["f1"] == pytest.approx(1.0)
            assert metrics["accuracy"] == pytest.approx(1.0)

    @patch("sentence_transformers.CrossEncoder")
    def test_all_wrong_predictions(self, MockCE):
        mock_model = MagicMock()
        # All wrong: predict 1 for negatives, 0 for positives
        mock_model.predict.return_value = [0.1, 0.9, 0.1, 0.9]
        MockCE.return_value = mock_model
        with tempfile.TemporaryDirectory() as tmp:
            gt_path = Path(tmp) / "ground_truth.jsonl"
            self._make_ground_truth(gt_path, [
                {"query": "q1", "document": "d1", "label": 1},
                {"query": "q2", "document": "d2", "label": 0},
                {"query": "q3", "document": "d3", "label": 1},
                {"query": "q4", "document": "d4", "label": 0},
            ])
            metrics = evaluate(Path(tmp) / "model", gt_path)
            assert metrics["accuracy"] == pytest.approx(0.0)

    @patch("sentence_transformers.CrossEncoder")
    def test_metrics_are_floats_between_0_and_1(self, MockCE):
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.7, 0.3, 0.8, 0.2]
        MockCE.return_value = mock_model
        with tempfile.TemporaryDirectory() as tmp:
            gt_path = Path(tmp) / "ground_truth.jsonl"
            self._make_ground_truth(gt_path, [
                {"query": "q1", "document": "d1", "label": 1},
                {"query": "q2", "document": "d2", "label": 0},
                {"query": "q3", "document": "d3", "label": 1},
                {"query": "q4", "document": "d4", "label": 0},
            ])
            metrics = evaluate(Path(tmp) / "model", gt_path)
            for key in ("accuracy", "precision", "recall", "f1"):
                assert 0.0 <= metrics[key] <= 1.0

    @patch("sentence_transformers.CrossEncoder")
    def test_raises_on_empty_ground_truth(self, MockCE):
        MockCE.return_value = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            gt_path = Path(tmp) / "ground_truth.jsonl"
            gt_path.write_text("")
            with pytest.raises(ValueError, match="ground-truth"):
                evaluate(Path(tmp) / "model", gt_path)

    @patch("sentence_transformers.CrossEncoder")
    def test_skips_malformed_json_lines(self, MockCE):
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.9, 0.1]
        MockCE.return_value = mock_model
        with tempfile.TemporaryDirectory() as tmp:
            gt_path = Path(tmp) / "ground_truth.jsonl"
            with gt_path.open("w") as f:
                f.write("{bad json\n")
                f.write(json.dumps({"query": "q1", "document": "d1", "label": 1}) + "\n")
                f.write(json.dumps({"query": "q2", "document": "d2", "label": 0}) + "\n")
            metrics = evaluate(Path(tmp) / "model", gt_path)
            assert metrics["total"] == 2
