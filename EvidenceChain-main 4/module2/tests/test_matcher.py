"""
DQ-89/90 — Tests for semantic matching and re-ranking (DQ-61).

Unit tests mock the CrossEncoder so they run without GPU/model download.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from module2.matcher import select_top_k, run, DEFAULT_TOP_K


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

def _rules(n=3):
    return [
        {"rule_id": f"rule-{i:03}", "rule_name": f"Rule {i}",
         "evidence_text": f"Evidence text {i}", "rule_type": "slashing", "unit": "%"}
        for i in range(n)
    ]


def _symbols(n=5):
    return [
        {"symbol_id": f"sym-{i:03}", "name": f"DefaultParam{i}",
         "file": f"x/module/params.go", "line": i + 1,
         "raw_value": str(i * 10), "lineage": "hardcoded",
         "language": "go", "chain": "cosmos", "context": f"const DefaultParam{i} = {i * 10}"}
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# select_top_k()
# ---------------------------------------------------------------------------

class TestSelectTopK:
    def test_returns_list(self):
        scored = [("rule-000", "sym-000", 0.9), ("rule-000", "sym-001", 0.5)]
        syms = {s["symbol_id"]: s for s in _symbols()}
        rules = {r["rule_id"]: r for r in _rules()}
        result = select_top_k(scored, syms, rules, top_k=1)
        assert isinstance(result, list)

    def test_top_k_limits_matches(self):
        rules_data = _rules(1)
        syms_data = _symbols(5)
        scored = [(rules_data[0]["rule_id"], s["symbol_id"], float(i))
                  for i, s in enumerate(syms_data)]
        syms_by_id = {s["symbol_id"]: s for s in syms_data}
        rules_by_id = {r["rule_id"]: r for r in rules_data}
        result = select_top_k(scored, syms_by_id, rules_by_id, top_k=2)
        assert len(result[0]["matches"]) == 2

    def test_matches_sorted_by_score_desc(self):
        rules_data = _rules(1)
        syms_data = _symbols(3)
        scored = [
            (rules_data[0]["rule_id"], syms_data[0]["symbol_id"], 0.3),
            (rules_data[0]["rule_id"], syms_data[1]["symbol_id"], 0.9),
            (rules_data[0]["rule_id"], syms_data[2]["symbol_id"], 0.6),
        ]
        syms_by_id = {s["symbol_id"]: s for s in syms_data}
        rules_by_id = {r["rule_id"]: r for r in rules_data}
        result = select_top_k(scored, syms_by_id, rules_by_id, top_k=3)
        scores = [m["score"] for m in result[0]["matches"]]
        assert scores == sorted(scores, reverse=True)

    def test_rank_starts_at_one(self):
        rules_data = _rules(1)
        syms_data = _symbols(2)
        scored = [(rules_data[0]["rule_id"], s["symbol_id"], 0.5) for s in syms_data]
        syms_by_id = {s["symbol_id"]: s for s in syms_data}
        rules_by_id = {r["rule_id"]: r for r in rules_data}
        result = select_top_k(scored, syms_by_id, rules_by_id, top_k=2)
        ranks = [m["rank"] for m in result[0]["matches"]]
        assert ranks[0] == 1

    def test_match_contains_required_fields(self):
        rules_data = _rules(1)
        syms_data = _symbols(1)
        scored = [(rules_data[0]["rule_id"], syms_data[0]["symbol_id"], 0.8)]
        syms_by_id = {s["symbol_id"]: s for s in syms_data}
        rules_by_id = {r["rule_id"]: r for r in rules_data}
        result = select_top_k(scored, syms_by_id, rules_by_id, top_k=1)
        match = result[0]["matches"][0]
        for field in ("rank", "symbol_id", "name", "file", "line",
                      "raw_value", "lineage", "score", "context"):
            assert field in match

    def test_score_is_rounded(self):
        rules_data = _rules(1)
        syms_data = _symbols(1)
        scored = [(rules_data[0]["rule_id"], syms_data[0]["symbol_id"], 0.123456789)]
        syms_by_id = {s["symbol_id"]: s for s in syms_data}
        rules_by_id = {r["rule_id"]: r for r in rules_data}
        result = select_top_k(scored, syms_by_id, rules_by_id)
        score = result[0]["matches"][0]["score"]
        assert len(str(score).split(".")[-1]) <= 6

    def test_one_record_per_rule(self):
        rules_data = _rules(3)
        syms_data = _symbols(2)
        scored = [
            (r["rule_id"], s["symbol_id"], 0.5)
            for r in rules_data for s in syms_data
        ]
        syms_by_id = {s["symbol_id"]: s for s in syms_data}
        rules_by_id = {r["rule_id"]: r for r in rules_data}
        result = select_top_k(scored, syms_by_id, rules_by_id)
        assert len(result) == 3


# ---------------------------------------------------------------------------
# run() — file I/O with mocked CrossEncoder
# ---------------------------------------------------------------------------

def _write_jsonl(path: Path, records: list):
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


class TestRun:
    def _mock_cross_encoder(self, scores):
        mock_model = MagicMock()
        mock_model.predict.return_value = scores
        return mock_model

    @patch("sentence_transformers.CrossEncoder")
    def test_output_file_created(self, MockCE):
        MockCE.return_value = self._mock_cross_encoder([0.9, 0.5, 0.3, 0.8, 0.2, 0.4])
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path  = Path(tmp) / "symbols.jsonl"
            out_path   = Path(tmp) / "matches.jsonl"
            _write_jsonl(rules_path, _rules(2))
            _write_jsonl(syms_path, _symbols(3))
            run(rules_path, syms_path, out_path)
            assert out_path.exists()

    @patch("sentence_transformers.CrossEncoder")
    def test_output_has_one_record_per_rule(self, MockCE):
        n_rules, n_syms = 3, 4
        MockCE.return_value = self._mock_cross_encoder(
            [0.5] * (n_rules * n_syms)
        )
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path  = Path(tmp) / "symbols.jsonl"
            out_path   = Path(tmp) / "matches.jsonl"
            _write_jsonl(rules_path, _rules(n_rules))
            _write_jsonl(syms_path, _symbols(n_syms))
            run(rules_path, syms_path, out_path, top_k=2)
            lines = [l for l in out_path.read_text().splitlines() if l.strip()]
            assert len(lines) == n_rules

    @patch("sentence_transformers.CrossEncoder")
    def test_output_records_contain_matches_key(self, MockCE):
        MockCE.return_value = self._mock_cross_encoder([0.7, 0.3])
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path  = Path(tmp) / "symbols.jsonl"
            out_path   = Path(tmp) / "matches.jsonl"
            _write_jsonl(rules_path, _rules(1))
            _write_jsonl(syms_path, _symbols(2))
            run(rules_path, syms_path, out_path, top_k=1)
            rec = json.loads(out_path.read_text().strip())
            assert "matches" in rec
            assert len(rec["matches"]) == 1

    @patch("sentence_transformers.CrossEncoder")
    def test_raises_on_empty_rules(self, MockCE):
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path  = Path(tmp) / "symbols.jsonl"
            out_path   = Path(tmp) / "matches.jsonl"
            rules_path.write_text("")
            _write_jsonl(syms_path, _symbols(2))
            with pytest.raises(ValueError, match="rules"):
                run(rules_path, syms_path, out_path)

    @patch("sentence_transformers.CrossEncoder")
    def test_raises_on_empty_symbols(self, MockCE):
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path  = Path(tmp) / "symbols.jsonl"
            out_path   = Path(tmp) / "matches.jsonl"
            _write_jsonl(rules_path, _rules(1))
            syms_path.write_text("")
            with pytest.raises(ValueError, match="symbols"):
                run(rules_path, syms_path, out_path)

    @patch("sentence_transformers.CrossEncoder")
    def test_summary_counts_correct(self, MockCE):
        n_rules, n_syms = 2, 3
        MockCE.return_value = self._mock_cross_encoder([0.5] * (n_rules * n_syms))
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "rules.jsonl"
            syms_path  = Path(tmp) / "symbols.jsonl"
            out_path   = Path(tmp) / "matches.jsonl"
            _write_jsonl(rules_path, _rules(n_rules))
            _write_jsonl(syms_path, _symbols(n_syms))
            counts = run(rules_path, syms_path, out_path)
            assert counts["rules"] == n_rules
            assert counts["symbols"] == n_syms
            assert counts["matches_written"] == n_rules
