"""
DQ-84 — Integration tests for Tree-sitter symbol extraction.

Tests Go and Rust extraction against inline source snippets modelled after
real PoS chain code (Cosmos SDK x/staking and x/slashing patterns).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from module2.symbol_extractor import extract_file, run


# ---------------------------------------------------------------------------
# Fixtures — inline source snippets
# ---------------------------------------------------------------------------

COSMOS_SLASHING_GO = """\
package slashing

import "time"

const (
\tDefaultSignedBlocksWindow      int64         = 100
\tDefaultDowntimeJailDuration    time.Duration = 60 * 10 * time.Second
)

var (
\tDefaultSlashFractionDoubleSign = sdk.NewDecWithPrec(5, 2)
\tDefaultSlashFractionDowntime   = sdk.NewDecWithPrec(1, 4)
\tDefaultMinSignedPerWindow       = sdk.NewDecWithPrec(5, 1)
)
"""

POLKADOT_STAKING_RUST = """\
use frame_support::parameter_types;

parameter_types! {
\tpub const BondingDuration: EraIndex = 28;
\tpub const SlashDeferDuration: EraIndex = 27;
\tpub const MaxNominatorRewardedPerValidator: u32 = 256;
}

pub const MAX_UNLOCKING_CHUNKS: u32 = 32;
"""

COSMOS_PATTERNS = [
    {"id": "go_default_const", "node_type": "const_declaration",
     "name_regex": "^Default[A-Z]", "lineage": "hardcoded"},
    {"id": "go_default_var", "node_type": "var_declaration",
     "name_regex": "^Default[A-Z]", "lineage": "hardcoded"},
]

POLKADOT_PATTERNS = [
    {"id": "rust_parameter_types", "node_type": "macro_invocation",
     "name_regex": "^parameter_types$", "lineage": "hardcoded"},
    {"id": "rust_const_uppercase", "node_type": "const_item",
     "name_regex": "^[A-Z][A-Z0-9_]+$", "lineage": "hardcoded"},
]


# ---------------------------------------------------------------------------
# DQ-82 / DQ-83 — Go symbol extraction
# ---------------------------------------------------------------------------

class TestGoExtraction:
    def _run(self, source=COSMOS_SLASHING_GO):
        return extract_file(source, "x/slashing/types/params.go",
                            "go", "cosmos", COSMOS_PATTERNS)

    def test_returns_list(self):
        assert isinstance(self._run(), list)

    def test_finds_const_symbols(self):
        symbols = self._run()
        names = [s["name"] for s in symbols]
        assert "DefaultSignedBlocksWindow" in names

    def test_finds_var_symbols(self):
        symbols = self._run()
        names = [s["name"] for s in symbols]
        assert "DefaultSlashFractionDoubleSign" in names

    def test_symbol_has_required_fields(self):
        symbols = self._run()
        assert symbols, "Expected at least one symbol"
        for sym in symbols:
            for field in ("symbol_id", "name", "file", "line", "raw_value",
                          "lineage", "language", "chain", "context"):
                assert field in sym, f"Missing field: {field}"

    def test_line_numbers_are_positive(self):
        for sym in self._run():
            assert sym["line"] >= 1

    def test_language_is_go(self):
        for sym in self._run():
            assert sym["language"] == "go"

    def test_lineage_is_hardcoded(self):
        for sym in self._run():
            assert sym["lineage"] == "hardcoded"

    def test_non_default_names_excluded(self):
        source = "package x\nconst InternalValue = 42\n"
        symbols = extract_file(source, "x.go", "go", "cosmos", COSMOS_PATTERNS)
        names = [s["name"] for s in symbols]
        assert "InternalValue" not in names

    def test_raw_value_not_empty_for_simple_const(self):
        symbols = self._run()
        sw = next((s for s in symbols if s["name"] == "DefaultSignedBlocksWindow"), None)
        assert sw is not None
        assert sw["raw_value"] != ""

    def test_symbol_id_is_16_hex_chars(self):
        for sym in self._run():
            assert len(sym["symbol_id"]) == 16
            assert all(c in "0123456789abcdef" for c in sym["symbol_id"])

    def test_duplicate_names_get_unique_ids(self):
        symbols = self._run()
        ids = [s["symbol_id"] for s in symbols]
        assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# Rust symbol extraction
# ---------------------------------------------------------------------------

class TestRustExtraction:
    def _run(self, source=POLKADOT_STAKING_RUST):
        return extract_file(source, "runtime/src/lib.rs",
                            "rust", "polkadot", POLKADOT_PATTERNS)

    def test_returns_list(self):
        assert isinstance(self._run(), list)

    def test_finds_parameter_types_symbols(self):
        symbols = self._run()
        names = [s["name"] for s in symbols]
        assert "BondingDuration" in names

    def test_finds_const_item(self):
        symbols = self._run()
        names = [s["name"] for s in symbols]
        assert "MAX_UNLOCKING_CHUNKS" in names

    def test_symbol_has_required_fields(self):
        symbols = self._run()
        assert symbols
        for sym in symbols:
            for field in ("symbol_id", "name", "file", "line", "raw_value",
                          "lineage", "language", "chain", "context"):
                assert field in sym

    def test_language_is_rust(self):
        for sym in self._run():
            assert sym["language"] == "rust"

    def test_raw_value_for_bonding_duration(self):
        symbols = self._run()
        bd = next((s for s in symbols if s["name"] == "BondingDuration"), None)
        assert bd is not None
        assert "28" in bd["raw_value"]


# ---------------------------------------------------------------------------
# DQ-84 — Integration test: run() with temp files
# ---------------------------------------------------------------------------

class TestRunIntegration:
    def _make_index(self, tmp: str, relpath: str, ext: str) -> Path:
        index_path = Path(tmp) / "index.jsonl"
        entry = {"relpath": relpath, "ext": ext, "bytes": 500, "sha256": "abc", "preview": ""}
        index_path.write_text(json.dumps(entry) + "\n")
        return index_path

    def _make_registry(self, tmp: str) -> Path:
        reg_path = Path(tmp) / "pattern_registry.json"
        reg = {
            "cosmos": {
                "language": "go",
                "patterns": COSMOS_PATTERNS,
            }
        }
        reg_path.write_text(json.dumps(reg))
        return reg_path

    def test_run_produces_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Write a Go source file
            src_path = Path(tmp) / "params.go"
            src_path.write_text(COSMOS_SLASHING_GO)

            index_path = self._make_index(tmp, "params.go", ".go")
            reg_path   = self._make_registry(tmp)
            out_path   = Path(tmp) / "symbols.jsonl"

            run(index_path, reg_path, Path(tmp), out_path, chain="cosmos")
            assert out_path.exists()

    def test_run_output_contains_symbols(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_path = Path(tmp) / "params.go"
            src_path.write_text(COSMOS_SLASHING_GO)

            index_path = self._make_index(tmp, "params.go", ".go")
            reg_path   = self._make_registry(tmp)
            out_path   = Path(tmp) / "symbols.jsonl"

            counts = run(index_path, reg_path, Path(tmp), out_path, chain="cosmos")
            assert counts["symbols_found"] > 0

    def test_run_output_records_are_valid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_path = Path(tmp) / "params.go"
            src_path.write_text(COSMOS_SLASHING_GO)

            index_path = self._make_index(tmp, "params.go", ".go")
            reg_path   = self._make_registry(tmp)
            out_path   = Path(tmp) / "symbols.jsonl"

            run(index_path, reg_path, Path(tmp), out_path, chain="cosmos")
            for line in out_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    assert "symbol_id" in rec

    def test_run_skips_wrong_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_path = Path(tmp) / "params.rs"
            src_path.write_text(POLKADOT_STAKING_RUST)

            # Index points to a .rs file but chain is cosmos (go)
            index_path = self._make_index(tmp, "params.rs", ".rs")
            reg_path   = self._make_registry(tmp)
            out_path   = Path(tmp) / "symbols.jsonl"

            counts = run(index_path, reg_path, Path(tmp), out_path, chain="cosmos")
            assert counts["files_processed"] == 0

    def test_run_raises_for_unknown_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_path = Path(tmp) / "index.jsonl"
            index_path.write_text("")
            reg_path = self._make_registry(tmp)
            out_path = Path(tmp) / "symbols.jsonl"

            with pytest.raises(ValueError, match="Chain"):
                run(index_path, reg_path, Path(tmp), out_path, chain="unknown_chain")
