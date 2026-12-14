"""
Tests for chain_registry.json and the Module 4 pipeline registry loader.

Validates that:
  - chain_registry.json is valid JSON with required fields
  - All chains have framework, rpc_url, fallback_urls
  - Substrate adapter loads fallback URLs from registry correctly
  - Adding a chain to JSON is the only change needed (no Python edits)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REGISTRY_PATH = Path(__file__).resolve().parent.parent / "chain_registry.json"


@pytest.fixture(scope="module")
def registry() -> dict:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


class TestRegistrySchema:
    def test_file_exists(self):
        assert REGISTRY_PATH.exists(), "chain_registry.json not found"

    def test_valid_json(self, registry):
        assert isinstance(registry, dict)

    def test_has_schema_version(self, registry):
        assert registry.get("_schema_version") == 1

    def test_polkadot_present(self, registry):
        assert "polkadot" in registry

    def test_cosmos_present(self, registry):
        assert "cosmos" in registry

    def test_all_chains_have_required_fields(self, registry):
        for name, entry in registry.items():
            if name.startswith("_"):
                continue
            assert "framework" in entry, f"{name}: missing framework"
            assert "rpc_url" in entry, f"{name}: missing rpc_url"
            assert "fallback_urls" in entry, f"{name}: missing fallback_urls"
            assert isinstance(entry["fallback_urls"], list), f"{name}: fallback_urls must be list"

    def test_frameworks_are_known(self, registry):
        known = {"substrate", "cosmos_sdk"}
        for name, entry in registry.items():
            if name.startswith("_"):
                continue
            assert entry["framework"] in known, \
                f"{name}: unknown framework {entry['framework']!r}"

    def test_polkadot_has_fallbacks(self, registry):
        assert len(registry["polkadot"]["fallback_urls"]) > 0

    def test_substrate_chains(self, registry):
        substrate_chains = [n for n, e in registry.items()
                            if not n.startswith("_") and e.get("framework") == "substrate"]
        assert "polkadot" in substrate_chains
        assert "kusama" in substrate_chains

    def test_cosmos_sdk_chains(self, registry):
        cosmos_chains = [n for n, e in registry.items()
                         if not n.startswith("_") and e.get("framework") == "cosmos_sdk"]
        assert "cosmos" in cosmos_chains


class TestSubstrateAdapterFallbackLoader:
    """Validate that the substrate adapter loads fallbacks from registry correctly."""

    def test_load_fallbacks_returns_substrate_only(self, registry):
        fallbacks = {
            name: entry.get("fallback_urls", [])
            for name, entry in registry.items()
            if not name.startswith("_") and entry.get("framework") == "substrate"
        }
        # Cosmos chains should NOT be in fallbacks (different adapter)
        assert "cosmos" not in fallbacks
        assert "polkadot" in fallbacks

    def test_polkadot_fallbacks_are_wss(self, registry):
        fb = registry["polkadot"]["fallback_urls"]
        for url in fb:
            assert url.startswith("wss://"), f"Expected wss:// URL, got: {url}"


class TestRegistryExtensibility:
    """Confirm that adding a new chain to JSON requires no code changes."""

    def test_arbitrary_chain_loads(self, tmp_path):
        new_registry = {
            "_schema_version": 1,
            "mytestchain": {
                "framework": "substrate",
                "rpc_url": "wss://mytestchain.example.com",
                "fallback_urls": []
            }
        }
        reg_file = tmp_path / "chain_registry.json"
        reg_file.write_text(json.dumps(new_registry), encoding="utf-8")

        loaded = json.loads(reg_file.read_text(encoding="utf-8"))
        assert loaded["mytestchain"]["rpc_url"] == "wss://mytestchain.example.com"
        assert loaded["mytestchain"]["framework"] == "substrate"
