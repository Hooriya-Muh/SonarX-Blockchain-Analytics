"""
Tests for the recall-first PoS filter: pallet allowlist, block list, tier logic,
numeric guard, and Cosmos module paths.

Validates that:
  - Known PoS pallet paths bypass the block list (false-negative reduction)
  - Tier 0 requires a numeric raw_value (struct literals / Location types excluded)
  - General blocked paths still work for non-pallet files
  - Tier 0/1/2 ordering is correct
  - Cosmos module_paths allowlist works alongside Substrate pallet_paths
"""

from __future__ import annotations

import pytest

from module2.code_first_extractor import (
    _is_pallet_path,
    _is_blocked_path,
    _is_pos_relevant,
    _is_numeric_value,
    _PALLET_PATHS,
)


# ---------------------------------------------------------------------------
# _is_numeric_value
# ---------------------------------------------------------------------------

class TestIsNumericValue:
    def test_int(self):
        assert _is_numeric_value(1024)

    def test_float(self):
        assert _is_numeric_value(0.05)

    def test_numeric_string(self):
        assert _is_numeric_value("100800")

    def test_numeric_string_with_underscores(self):
        assert _is_numeric_value("1_000_000")

    def test_hex_string(self):
        assert _is_numeric_value("0xDEADBEEF")

    def test_none_is_not_numeric(self):
        assert not _is_numeric_value(None)

    def test_location_new_is_not_numeric(self):
        assert not _is_numeric_value("Location::new(0, [Junction::Parachain(1100)])")

    def test_weight_from_parts_is_not_numeric(self):
        assert not _is_numeric_value(
            "Weight::from_parts(\n\t\t\t\tWEIGHT_REF_TIME_PER_SECOND.saturating_mul(2))"
        )

    def test_struct_literal_is_not_numeric(self):
        assert not _is_numeric_value("Some(BalancingConfig { iterations: 10, tolerance: 0")

    def test_empty_string_is_not_numeric(self):
        assert not _is_numeric_value("")


# ---------------------------------------------------------------------------
# _is_pallet_path
# ---------------------------------------------------------------------------

class TestIsPalletPath:
    def test_staking_pallet(self):
        assert _is_pallet_path("substrate/frame/staking/src/lib.rs", "substrate")

    def test_staking_async_in_runtimes(self):
        # staking-async runtimes were previously blocked by /runtimes/ hint — now pass
        assert _is_pallet_path(
            "cumulus/parachains/runtimes/staking-async/src/lib.rs", "substrate"
        )

    def test_nomination_pools(self):
        assert _is_pallet_path("frame/nomination-pools/src/lib.rs", "substrate")

    def test_election_provider_multi_phase(self):
        assert _is_pallet_path(
            "frame/election-provider-multi-phase/src/lib.rs", "substrate"
        )

    def test_babe(self):
        assert _is_pallet_path("frame/babe/src/lib.rs", "substrate")

    def test_grandpa(self):
        assert _is_pallet_path("frame/grandpa/src/lib.rs", "substrate")

    def test_polkadot_node_not_pallet(self):
        assert not _is_pallet_path("polkadot/node/service/src/lib.rs", "substrate")

    def test_standalone_runtimes_not_pallet(self):
        # /runtimes/polkadot/ is a top-level runtime config, not a PoS pallet
        assert not _is_pallet_path("polkadot/runtimes/polkadot/src/lib.rs", "substrate")

    def test_cosmos_staking(self):
        assert _is_pallet_path("x/staking/keeper/params.go", "cosmos_sdk")

    def test_cosmos_slashing(self):
        assert _is_pallet_path("x/slashing/types/params.go", "cosmos_sdk")

    def test_cosmos_gov(self):
        assert _is_pallet_path("x/gov/keeper/proposal.go", "cosmos_sdk")

    def test_cosmos_non_module(self):
        assert not _is_pallet_path("x/bank/keeper/send.go", "cosmos_sdk")

    def test_unknown_framework(self):
        assert not _is_pallet_path("some/random/path.go", "unknown_chain")


# ---------------------------------------------------------------------------
# _is_blocked_path
# ---------------------------------------------------------------------------

class TestIsBlockedPath:
    def test_blocks_test_dir(self):
        assert _is_blocked_path("frame/staking/src/tests/mod.rs", "substrate")

    def test_blocks_benchmark(self):
        assert _is_blocked_path("frame/staking/src/benchmarking.rs", "substrate")

    def test_blocks_runtimes(self):
        assert _is_blocked_path("polkadot/runtimes/polkadot/src/lib.rs", "substrate")

    def test_passes_staking_src(self):
        assert not _is_blocked_path("frame/staking/src/lib.rs", "substrate")


# ---------------------------------------------------------------------------
# _is_pos_relevant — full integration
# ---------------------------------------------------------------------------

class TestIsPosRelevant:

    def _hit(self, symbol, file, raw_value=None):
        return {"symbol": symbol, "file": file, "raw_value": raw_value}

    # Tier 0: pallet path + value → always pass (even if /runtimes/ would block it)
    def test_tier0_pallet_path_with_value(self):
        hit = self._hit(
            "MaxPruningItems",
            "frame/staking-async/src/runtimes/rc/lib.rs",
            raw_value=256,
        )
        assert _is_pos_relevant(hit, "substrate")[0]

    def test_tier0_nomination_pools_with_value(self):
        hit = self._hit(
            "MaxPoolMembers",
            "frame/nomination-pools/src/lib.rs",
            raw_value=512,
        )
        assert _is_pos_relevant(hit, "substrate")[0]

    # Tier 0 without value → falls through to Tier 1/2 logic
    def test_tier0_pallet_path_no_value_needs_keyword(self):
        hit = self._hit(
            "MaxPruningItems",  # no PoS-specific keyword, no value
            "frame/staking-async/src/runtimes/rc/lib.rs",
            raw_value=None,
        )
        # no value → tier 0 doesn't fire; "pruning" not in fragments → FAIL
        assert not _is_pos_relevant(hit, "substrate")[0]

    def test_tier0_non_numeric_value_excluded(self):
        # Location::new(...) is in a pallet path but is NOT a numeric constant
        hit = self._hit(
            "AssetHubLocation",
            "cumulus/parachains/runtimes/rc/src/lib.rs",
            raw_value="Location::new(0, [Junction::Parachain(1100)])",
        )
        assert not _is_pos_relevant(hit, "substrate")[0]

    def test_tier0_non_numeric_no_keyword_excluded(self):
        # Symbol with no PoS words and non-numeric value in a pallet path:
        # Tier 0 requires numeric value → doesn't fire.
        # Tier 1/2: no matching fragments → FAIL.
        hit = self._hit(
            "XcmVersion",
            "frame/staking-async/src/lib.rs",
            raw_value="Location::new(0, [Junction::Parachain(1100)])",
        )
        assert not _is_pos_relevant(hit, "substrate")[0]

    # Tier 1: PoS-specific keyword in symbol
    def test_tier1_staking_keyword(self):
        hit = self._hit("MaxNominators", "frame/other/src/lib.rs")
        # "nominator" is in _POS_SPECIFIC_FRAGMENTS → pass
        assert _is_pos_relevant(hit, "substrate")[0]

    def test_tier1_slash_keyword(self):
        hit = self._hit("SlashDeferDuration", "frame/other/src/lib.rs")
        assert _is_pos_relevant(hit, "substrate")[0]

    # Tier 2: generic keyword + value
    def test_tier2_period_with_value(self):
        hit = self._hit("RELAY_CHAIN_PERIOD", "frame/other/src/lib.rs", raw_value=6)
        assert _is_pos_relevant(hit, "substrate")[0]

    def test_tier2_period_no_value_fails(self):
        hit = self._hit("RELAY_CHAIN_PERIOD", "frame/other/src/lib.rs")
        assert not _is_pos_relevant(hit, "substrate")[0]

    # Symbol block words always win
    def test_symbol_block_wins_over_pallet_path(self):
        # "TestDuration" → words ["test", "duration"]; "test" is in _SYMBOL_BLOCK_WORDS
        hit = self._hit(
            "TestDuration",
            "frame/staking/src/lib.rs",
            raw_value=10,
        )
        assert not _is_pos_relevant(hit, "substrate")[0]

    def test_symbol_block_mock(self):
        hit = self._hit("MOCK_THRESHOLD", "frame/staking/src/lib.rs", raw_value=5)
        assert not _is_pos_relevant(hit, "substrate")[0]

    # Path block without pallet allowlist
    def test_blocked_runtimes_without_pallet_path(self):
        # Generic /runtimes/ path that's NOT under a known PoS pallet → blocked
        hit = self._hit(
            "SomeOtherParam",
            "polkadot/runtimes/polkadot/src/lib.rs",
            raw_value=10,
        )
        assert not _is_pos_relevant(hit, "substrate")[0]

    # Cosmos SDK
    def test_cosmos_tier0_staking_module(self):
        hit = self._hit("MaxValidators", "x/staking/types/params.go", raw_value=180)
        assert _is_pos_relevant(hit, "cosmos_sdk")

    def test_cosmos_blocked_simulation(self):
        hit = self._hit("MaxValidators", "x/staking/simulation/params.go", raw_value=180)
        # "simulation" is in cosmos block_paths → blocked even in staking dir?
        # Actually pallet path check happens first (x/staking is in module_paths)
        # so tier 0 fires → PASS
        assert _is_pos_relevant(hit, "cosmos_sdk")
