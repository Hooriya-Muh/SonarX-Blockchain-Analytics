"""
Tests for framework-generic FP filters in mechanism_layer.py — Epoch 2.

Uses minimal mock objects — no pipeline infrastructure needed.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mechanism_layer import (
    _tokenize_identifier,
    _sg1_carveout_score,
    _is_substrate_lifecycle_colocation,
    _is_substrate_timing_config_indirect,
    _is_cosmos_param_key,
    _is_cosmos_structural_fn_only,
    _is_cosmos_cli_flag,
    _is_cosmos_lifecycle_colocation,
    _is_low_confidence_ambiguous,
    _all_evidence_generated,
    _is_framework_fp,
    _dominant_framework,
    _SUBSTRATE_STRUCTURAL_NAMES,
    _COSMOS_STRUCTURAL_NAMES,
    _SUBSTRATE_LIFECYCLE_HOOKS,
    _KNOWN_CONDITIONAL_PAIRS,
)


# ---------------------------------------------------------------------------
# Minimal mock helpers
# ---------------------------------------------------------------------------

class _MockSpan:
    def __init__(self, *, file="src/staking/mod.rs", start_line=10, end_line=10):
        self.file = file
        self.start_line = start_line
        self.end_line = end_line


class _MockOperation:
    def __init__(self, expression_kind=""):
        self.expression_kind = expression_kind
        self.type = "read"
        self.operator = None


class _MockCandidate:
    def __init__(self, label, score):
        self.label = label
        self.score = score


class _MockRelation:
    def __init__(
        self,
        *,
        fn="",
        evidence_source=None,
        relation="bounded_by",
        scope_path=None,
        file="src/staking/mod.rs",
        evidence=None,
        sim=0.0,
        inside_if=False,
        expression_kind="",
        final_confidence=0.6,
        relation_candidates=None,
    ):
        self.scope_context = {
            "function": fn,
            "scope_path": scope_path or ([fn] if fn else []),
            "file": file,
        }
        self.structural_features = {
            "evidence_source": evidence_source,
            "graphcodebert_pair_similarity": sim,
            "evidence_kind": "structural",
        }
        self.relation = relation
        self.evidence = evidence if evidence is not None else [_MockSpan(file=file)]
        self.control_context = {"inside_if": inside_if}
        self.operation = _MockOperation(expression_kind=expression_kind)
        self.final_confidence = final_confidence
        self.relation_candidates = relation_candidates or []
        self.path_type = "normal"
        self.needs_review = False


# ---------------------------------------------------------------------------
# _tokenize_identifier — Epoch 2 fixed tokenizer
# ---------------------------------------------------------------------------

class TestTokenizeIdentifier:

    def test_pascal_case(self):
        assert _tokenize_identifier("EpochDuration") == frozenset({"epoch", "duration"})

    def test_screaming_snake(self):
        tokens = _tokenize_identifier("EPOCH_DURATION")
        assert "epoch" in tokens
        assert "duration" in tokens

    def test_camel_case(self):
        tokens = _tokenize_identifier("maxValidators")
        assert "max" in tokens
        assert "validators" in tokens

    def test_mixed_acronym(self):
        tokens = _tokenize_identifier("HTTPSClient")
        assert "https" in tokens
        assert "client" in tokens

    def test_snake_case(self):
        tokens = _tokenize_identifier("bond_duration")
        assert "bond" in tokens
        assert "duration" in tokens

    def test_single_word(self):
        tokens = _tokenize_identifier("Duration")
        assert "duration" in tokens

    def test_digits_skipped(self):
        # Numbers < 2 chars are excluded from frozenset
        tokens = _tokenize_identifier("MaxValidators3")
        assert "max" in tokens
        assert "validators" in tokens

    def test_config_token_found_in_nextepochconfig(self):
        tokens = _tokenize_identifier("NextEpochConfig")
        assert "config" in tokens
        assert "epoch" in tokens


# ---------------------------------------------------------------------------
# SG-1: Substrate lifecycle hook co-location
# ---------------------------------------------------------------------------

class TestSubstrateLifecycleColocation:

    def test_blocked_on_initialize_structural(self):
        rel = _MockRelation(fn="on_initialize", evidence_source="structural_graph")
        assert _is_substrate_lifecycle_colocation(rel) is True

    def test_blocked_new_era_no_source(self):
        rel = _MockRelation(fn="new_era", evidence_source=None)
        assert _is_substrate_lifecycle_colocation(rel) is True

    def test_blocked_start_session(self):
        rel = _MockRelation(fn="start_session", evidence_source=None)
        assert _is_substrate_lifecycle_colocation(rel) is True

    def test_proof_unit_passes_through(self):
        # proof_unit alone gives 0.35 carveout score — below threshold 0.45
        # but with a wider evidence span it should pass
        rel = _MockRelation(
            fn="on_initialize",
            evidence_source="proof_unit",
            evidence=[_MockSpan(start_line=10, end_line=16)],  # 6-line span → 0.20*min(6/5,1)=0.20
        )
        # 0.35 (proof_unit) + 0.20 (span) = 0.55 ≥ 0.45 → TP, not filtered
        assert _is_substrate_lifecycle_colocation(rel) is False

    def test_proof_unit_alone_blocked(self):
        # proof_unit (0.35) with 0-line span (0.0) = 0.35 < 0.45 — still filtered
        rel = _MockRelation(
            fn="on_initialize",
            evidence_source="proof_unit",
            evidence=[_MockSpan(start_line=10, end_line=10)],
        )
        assert _is_substrate_lifecycle_colocation(rel) is True

    def test_non_hook_passes_through(self):
        rel = _MockRelation(fn="slash_validator", evidence_source="structural_graph")
        assert _is_substrate_lifecycle_colocation(rel) is False

    def test_empty_function_passes_through(self):
        rel = _MockRelation(fn="", evidence_source=None)
        assert _is_substrate_lifecycle_colocation(rel) is False

    def test_partial_hook_name_match(self):
        rel = _MockRelation(fn="on_initialize_extra", evidence_source=None)
        assert _is_substrate_lifecycle_colocation(rel) is True

    def test_epoch_2_hook_build(self):
        rel = _MockRelation(fn="build", evidence_source=None)
        assert _is_substrate_lifecycle_colocation(rel) is True

    def test_epoch_2_hook_rotate_session(self):
        rel = _MockRelation(fn="rotate_session", evidence_source=None)
        assert _is_substrate_lifecycle_colocation(rel) is True

    def test_high_prior_relation_with_strong_sim_passes(self):
        rel = _MockRelation(
            fn="on_initialize",
            evidence_source=None,
            relation="derived_from",
            sim=0.75,
        )
        # derived_from ∈ _HIGH_PRIOR_RELATIONS and sim 0.75 ≥ 0.72 → not filtered
        assert _is_substrate_lifecycle_colocation(rel) is False


# ---------------------------------------------------------------------------
# _sg1_carveout_score
# ---------------------------------------------------------------------------

class TestSg1CarveoutScore:

    def test_zero_score_on_defaults(self):
        rel = _MockRelation()
        # no proof_unit, sim=0, 0-line span, no op, no inside_if
        assert _sg1_carveout_score(rel) == 0.0

    def test_proof_unit_adds_35(self):
        rel = _MockRelation(evidence_source="proof_unit", evidence=[_MockSpan(start_line=5, end_line=5)])
        score = _sg1_carveout_score(rel)
        assert abs(score - 0.35) < 1e-9

    def test_sim_adds_proportionally(self):
        rel = _MockRelation(sim=0.85, evidence=[_MockSpan(start_line=5, end_line=5)])
        score = _sg1_carveout_score(rel)
        # 0.25 * min(0.85/0.85, 1.0) = 0.25
        assert abs(score - 0.25) < 1e-9

    def test_wide_span_adds_score(self):
        rel = _MockRelation(evidence=[_MockSpan(start_line=1, end_line=6)])  # 5-line span
        score = _sg1_carveout_score(rel)
        # 0.20 * min(5/5, 1.0) = 0.20
        assert abs(score - 0.20) < 1e-9

    def test_binary_comparison_adds_10(self):
        rel = _MockRelation(expression_kind="binary_comparison", evidence=[_MockSpan(start_line=5, end_line=5)])
        assert abs(_sg1_carveout_score(rel) - 0.10) < 1e-9

    def test_inside_if_adds_10(self):
        rel = _MockRelation(inside_if=True, evidence=[_MockSpan(start_line=5, end_line=5)])
        assert abs(_sg1_carveout_score(rel) - 0.10) < 1e-9

    def test_full_combination_exceeds_threshold(self):
        rel = _MockRelation(
            evidence_source="proof_unit",
            sim=0.85,
            inside_if=True,
            evidence=[_MockSpan(start_line=1, end_line=6)],
        )
        # 0.35 + 0.25 + 0.20 + 0.10 = 0.90 ≥ 0.45
        assert _sg1_carveout_score(rel) >= 0.45


# ---------------------------------------------------------------------------
# SG-2: Substrate timing-param → config indirect
# ---------------------------------------------------------------------------

class TestSubstrateTimingConfigIndirect:

    def test_epoch_duration_to_config(self):
        rel = _MockRelation(relation="bounded_by")
        assert _is_substrate_timing_config_indirect("EpochDuration", "EpochConfig", rel) is True

    def test_screaming_snake_epoch_duration(self):
        # Fixed tokenizer: EPOCH_DURATION should now work correctly
        rel = _MockRelation(relation="bounded_by")
        assert _is_substrate_timing_config_indirect("EPOCH_DURATION", "EpochConfig", rel) is True

    def test_epoch_length_to_next_config(self):
        rel = _MockRelation(relation="configured_by")
        assert _is_substrate_timing_config_indirect("EpochLength", "NextEpochConfig", rel) is True

    def test_session_period_to_params(self):
        rel = _MockRelation(relation="derived_from")
        assert _is_substrate_timing_config_indirect("SessionPeriod", "SessionParams", rel) is True

    def test_bonding_duration_slash_defer_kept(self):
        rel = _MockRelation(relation="bounded_by")
        assert _is_substrate_timing_config_indirect("BondingDuration", "SlashDeferDuration", rel) is False

    def test_writes_to_not_filtered(self):
        rel = _MockRelation(relation="writes_to")
        assert _is_substrate_timing_config_indirect("EpochDuration", "EpochConfig", rel) is False

    def test_non_timing_src_passes(self):
        rel = _MockRelation(relation="bounded_by")
        assert _is_substrate_timing_config_indirect("MaxValidators", "EpochConfig", rel) is False

    def test_non_config_dst_passes(self):
        rel = _MockRelation(relation="bounded_by")
        assert _is_substrate_timing_config_indirect("EpochDuration", "ActiveEra", rel) is False


# ---------------------------------------------------------------------------
# CG-1: Cosmos SDK param-store key identifier
# ---------------------------------------------------------------------------

class TestCosmosParamKey:

    def test_key_unbonding_time(self):
        assert _is_cosmos_param_key("KeyUnbondingTime") is True

    def test_key_max_validators(self):
        assert _is_cosmos_param_key("KeyMaxValidators") is True

    def test_key_inflation_rate(self):
        assert _is_cosmos_param_key("KeyInflationRateChange") is True

    def test_actual_param_not_filtered(self):
        assert _is_cosmos_param_key("MaxValidators") is False
        assert _is_cosmos_param_key("UnbondingTime") is False
        assert _is_cosmos_param_key("DefaultMaxValidators") is False

    def test_lowercase_key_not_filtered(self):
        assert _is_cosmos_param_key("key") is False
        assert _is_cosmos_param_key("keys") is False

    def test_short_name_not_filtered(self):
        assert _is_cosmos_param_key("Key") is False   # len == 3, not > 3


# ---------------------------------------------------------------------------
# CG-2: Cosmos SDK structural registration function
# ---------------------------------------------------------------------------

class TestCosmosStructuralFn:

    def test_default_params(self):
        rel = _MockRelation(fn="DefaultParams")
        assert _is_cosmos_structural_fn_only(rel) is True

    def test_param_set_pairs(self):
        rel = _MockRelation(fn="ParamSetPairs")
        assert _is_cosmos_structural_fn_only(rel) is True

    def test_new_param_set_pair(self):
        rel = _MockRelation(fn="NewParamSetPair")
        assert _is_cosmos_structural_fn_only(rel) is True

    def test_epoch_2_init_genesis(self):
        rel = _MockRelation(fn="InitGenesis")
        assert _is_cosmos_structural_fn_only(rel) is True

    def test_epoch_2_validate_params(self):
        rel = _MockRelation(fn="ValidateParams")
        assert _is_cosmos_structural_fn_only(rel) is True

    def test_epoch_2_get_params(self):
        rel = _MockRelation(fn="GetParams")
        assert _is_cosmos_structural_fn_only(rel) is True

    def test_business_logic_passes(self):
        rel = _MockRelation(fn="BeginBlocker")
        assert _is_cosmos_structural_fn_only(rel) is False

    def test_empty_function_passes(self):
        rel = _MockRelation(fn="")
        assert _is_cosmos_structural_fn_only(rel) is False


# ---------------------------------------------------------------------------
# CG-3: Cosmos SDK CLI flag constant
# ---------------------------------------------------------------------------

class TestCosmosCliFlag:

    def test_flag_unbonding_time(self):
        assert _is_cosmos_cli_flag("FlagUnbondingTime") is True

    def test_flag_max_validators(self):
        assert _is_cosmos_cli_flag("FlagMaxValidators") is True

    def test_param_not_filtered(self):
        assert _is_cosmos_cli_flag("MaxValidators") is False
        assert _is_cosmos_cli_flag("UnbondingTime") is False

    def test_flag_lowercase_not_filtered(self):
        assert _is_cosmos_cli_flag("flag") is False

    def test_short_flag_not_filtered(self):
        assert _is_cosmos_cli_flag("Flag") is False   # len == 4, not > 4


# ---------------------------------------------------------------------------
# CG-4: Cosmos SDK lifecycle function co-location (Epoch 2)
# ---------------------------------------------------------------------------

class TestCosmosLifecycleColocation:

    def test_endblocker_non_staking_blocked(self):
        rel = _MockRelation(fn="EndBlocker", evidence_source=None, file="x/mint/keeper.go")
        assert _is_cosmos_lifecycle_colocation(rel, "x/mint/keeper.go") is True

    def test_endblocker_staking_with_proof_unit_passes(self):
        rel = _MockRelation(fn="EndBlocker", evidence_source="proof_unit", file="x/staking/abci.go")
        assert _is_cosmos_lifecycle_colocation(rel, "x/staking/abci.go") is False

    def test_endblocker_staking_with_strong_sim_passes(self):
        rel = _MockRelation(fn="EndBlocker", sim=0.70, file="x/staking/abci.go")
        assert _is_cosmos_lifecycle_colocation(rel, "x/staking/abci.go") is False

    def test_endblocker_staking_without_evidence_blocked(self):
        rel = _MockRelation(fn="EndBlocker", evidence_source=None, sim=0.30, file="x/staking/abci.go")
        assert _is_cosmos_lifecycle_colocation(rel, "x/staking/abci.go") is True

    def test_beginblocker_blocked(self):
        rel = _MockRelation(fn="BeginBlocker", evidence_source=None, file="x/distribution/abci.go")
        assert _is_cosmos_lifecycle_colocation(rel, "x/distribution/abci.go") is True

    def test_non_lifecycle_fn_passes(self):
        rel = _MockRelation(fn="SetMaxValidators", file="x/staking/keeper.go")
        assert _is_cosmos_lifecycle_colocation(rel, "x/staking/keeper.go") is False


# ---------------------------------------------------------------------------
# _is_low_confidence_ambiguous (Tier 3)
# ---------------------------------------------------------------------------

class TestLowConfidenceAmbiguous:

    def test_blocked_when_low_conf_and_narrow_margin(self):
        rel = _MockRelation(
            final_confidence=0.30,
            relation_candidates=[_MockCandidate("a", 0.40), _MockCandidate("b", 0.35)],
        )
        # margin = 0.40 - 0.35 = 0.05 < 0.15 → blocked
        assert _is_low_confidence_ambiguous(rel) is True

    def test_passes_when_conf_above_threshold(self):
        rel = _MockRelation(
            final_confidence=0.70,
            relation_candidates=[_MockCandidate("a", 0.70), _MockCandidate("b", 0.65)],
        )
        assert _is_low_confidence_ambiguous(rel) is False

    def test_passes_when_margin_wide(self):
        rel = _MockRelation(
            final_confidence=0.30,
            relation_candidates=[_MockCandidate("a", 0.60), _MockCandidate("b", 0.35)],
        )
        # margin = 0.25 ≥ 0.15 → not ambiguous
        assert _is_low_confidence_ambiguous(rel) is False

    def test_passes_when_single_candidate(self):
        rel = _MockRelation(
            final_confidence=0.30,
            relation_candidates=[_MockCandidate("a", 0.40)],
        )
        assert _is_low_confidence_ambiguous(rel) is False

    def test_passes_when_no_candidates(self):
        rel = _MockRelation(final_confidence=0.30, relation_candidates=[])
        assert _is_low_confidence_ambiguous(rel) is False


# ---------------------------------------------------------------------------
# _all_evidence_generated — protobuf file detection
# ---------------------------------------------------------------------------

class TestAllEvidenceGenerated:

    def test_pb_go_blocked(self):
        rel = _MockRelation(evidence=[_MockSpan(file="types/tx.pb.go")])
        assert _all_evidence_generated(rel) is True

    def test_pb_gw_go_blocked(self):
        rel = _MockRelation(evidence=[_MockSpan(file="types/tx.pb.gw.go")])
        assert _all_evidence_generated(rel) is True

    def test_pb2_py_blocked(self):
        rel = _MockRelation(evidence=[_MockSpan(file="proto/tx_pb2.py")])
        assert _all_evidence_generated(rel) is True

    def test_gen_go_blocked(self):
        rel = _MockRelation(evidence=[_MockSpan(file="types/codec.gen.go")])
        assert _all_evidence_generated(rel) is True

    def test_normal_go_passes(self):
        rel = _MockRelation(evidence=[_MockSpan(file="keeper/keeper.go")])
        assert _all_evidence_generated(rel) is False

    def test_mixed_evidence_passes(self):
        # One handwritten span → allow through
        rel = _MockRelation(evidence=[
            _MockSpan(file="types/tx.pb.go"),
            _MockSpan(file="keeper/keeper.go"),
        ])
        assert _all_evidence_generated(rel) is False

    def test_empty_evidence_passes(self):
        rel = _MockRelation(evidence=[])
        assert _all_evidence_generated(rel) is False


# ---------------------------------------------------------------------------
# _is_framework_fp: dispatcher integration — Epoch 2 (returns tuple)
# ---------------------------------------------------------------------------

class TestFrameworkFpDispatcher:

    # Substrate structural names → caught regardless of framework
    def test_substrate_structural_names_always_blocked(self):
        rel = _MockRelation()
        for name in _SUBSTRATE_STRUCTURAL_NAMES:
            is_fp, reason = _is_framework_fp(name, "SomeThing", rel, "substrate")
            assert is_fp is True
            assert reason == "T1:substrate_structural_type"
            is_fp2, _ = _is_framework_fp(name, "SomeThing", rel, "unknown")
            assert is_fp2 is True

    # Cosmos structural names → only for cosmos_sdk
    def test_cosmos_structural_names_blocked_for_cosmos(self):
        rel = _MockRelation()
        for name in _COSMOS_STRUCTURAL_NAMES:
            is_fp, reason = _is_framework_fp(name, "MaxValidators", rel, "cosmos_sdk")
            assert is_fp is True
            assert reason == "T1:cosmos_structural_type"

    def test_cosmos_structural_names_pass_for_substrate(self):
        rel = _MockRelation()
        is_fp, reason = _is_framework_fp("Dec", "MaxValidators", rel, "substrate")
        assert is_fp is False
        assert reason is None

    # SG-1 through dispatcher
    def test_sg1_blocked_for_substrate(self):
        rel = _MockRelation(fn="on_initialize", evidence_source=None)
        is_fp, reason = _is_framework_fp("StorageA", "StorageB", rel, "substrate")
        assert is_fp is True
        assert reason == "SG-1:lifecycle_colocation"

    def test_sg1_not_applied_for_cosmos(self):
        rel = _MockRelation(fn="on_initialize", evidence_source=None)
        is_fp, reason = _is_framework_fp("StorageA", "StorageB", rel, "cosmos_sdk")
        assert is_fp is False

    # CG-1 through dispatcher
    def test_cg1_blocked_for_cosmos(self):
        rel = _MockRelation()
        is_fp, reason = _is_framework_fp("KeyMaxValidators", "MaxValidators", rel, "cosmos_sdk")
        assert is_fp is True
        assert reason == "CG-1:param_store_key"

    def test_cg1_not_applied_for_substrate(self):
        rel = _MockRelation()
        is_fp, reason = _is_framework_fp("KeyMaxValidators", "MaxValidators", rel, "substrate")
        assert is_fp is False

    # CG-3 through dispatcher
    def test_cg3_blocked_for_cosmos(self):
        rel = _MockRelation()
        is_fp, reason = _is_framework_fp("FlagUnbondingTime", "UnbondingTime", rel, "cosmos_sdk")
        assert is_fp is True
        assert reason == "CG-3:cli_flag"

    # Protobuf filter — Tier 1, framework-agnostic
    def test_protobuf_blocked_all_frameworks(self):
        rel = _MockRelation(evidence=[_MockSpan(file="types/tx.pb.go")])
        for fw in ("substrate", "cosmos_sdk", "unknown"):
            is_fp, reason = _is_framework_fp("ParamA", "ParamB", rel, fw)
            assert is_fp is True
            assert reason == "T1:protobuf_generated_file"

    # High-confidence override lifts Tier-2 rules
    def test_high_confidence_overrides_sg1(self):
        rel = _MockRelation(
            fn="on_initialize",
            evidence_source=None,
            final_confidence=0.90,
        )
        is_fp, reason = _is_framework_fp("StorageA", "StorageB", rel, "substrate")
        assert is_fp is False
        assert reason is None

    # Real relationships must pass
    def test_real_slash_param_passes_substrate(self):
        rel = _MockRelation(fn="slash_validator", evidence_source="proof_unit", relation="bounded_by")
        is_fp, reason = _is_framework_fp("SlashFraction", "TotalSlashed", rel, "substrate")
        assert is_fp is False
        assert reason is None

    def test_real_cosmos_governance_param_passes(self):
        rel = _MockRelation(fn="EndBlocker", relation="writes_to", sim=0.80,
                            file="x/staking/abci.go")
        is_fp, reason = _is_framework_fp("MaxValidators", "BondedValidators", rel, "cosmos_sdk")
        assert is_fp is False

    # Tier 3 through dispatcher
    def test_tier3_low_confidence_blocked(self):
        rel = _MockRelation(
            final_confidence=0.25,
            relation_candidates=[_MockCandidate("a", 0.35), _MockCandidate("b", 0.30)],
        )
        is_fp, reason = _is_framework_fp("ParamA", "ParamB", rel, "unknown")
        assert is_fp is True
        assert reason == "T3:low_confidence_ambiguous"


# ---------------------------------------------------------------------------
# _dominant_framework helper
# ---------------------------------------------------------------------------

class TestDominantFramework:

    def test_substrate_wins(self):
        groups = [{"framework": "substrate"}, {"framework": "substrate"}, {"framework": "unknown"}]
        assert _dominant_framework(groups) == "substrate"

    def test_cosmos_wins(self):
        groups = [{"framework": "cosmos_sdk"}, {"framework": "cosmos_sdk"}, {"framework": "unknown"}]
        assert _dominant_framework(groups) == "cosmos_sdk"

    def test_all_unknown(self):
        groups = [{"framework": "unknown"}, {"framework": "unknown"}]
        assert _dominant_framework(groups) == "unknown"

    def test_empty(self):
        assert _dominant_framework([]) == "unknown"

    def test_mixed_majority(self):
        groups = [
            {"framework": "substrate"},
            {"framework": "cosmos_sdk"},
            {"framework": "cosmos_sdk"},
        ]
        assert _dominant_framework(groups) == "cosmos_sdk"


# ---------------------------------------------------------------------------
# _KNOWN_CONDITIONAL_PAIRS — not suppressed, only flagged
# ---------------------------------------------------------------------------

class TestKnownConditionalPairs:

    def test_next_epoch_config_epoch_index_in_set(self):
        pair = frozenset({"NextEpochConfig", "EpochIndex"})
        assert pair in _KNOWN_CONDITIONAL_PAIRS

    def test_order_independent(self):
        pair = frozenset({"EpochIndex", "NextEpochConfig"})
        assert pair in _KNOWN_CONDITIONAL_PAIRS

    def test_unrelated_pair_not_in_set(self):
        pair = frozenset({"MaxValidators", "ActiveEra"})
        # MaxValidators/ActiveEra is in _POLKADOT_SPECIFIC_PAIRS, not conditional
        assert pair not in _KNOWN_CONDITIONAL_PAIRS


# ---------------------------------------------------------------------------
# _UNIT_MAP generic token normalization (path_a_extractor)
# ---------------------------------------------------------------------------

class TestUnitNormGeneric:

    def test_norm_unit(self):
        sys.path.insert(0, str(Path(__file__).parent.parent.parent / "module2"))
        from path_a_extractor import _norm_unit

        # Micro-denom (Cosmos SDK)
        assert _norm_unit("uatom") == "token"
        assert _norm_unit("uosmo") == "token"
        assert _norm_unit("uevmos") == "token"
        assert _norm_unit("uinj") == "token"

        # Bare ticker
        assert _norm_unit("atom") == "token"
        assert _norm_unit("osmo") == "token"
        assert _norm_unit("dot") == "token"
        assert _norm_unit("ksm") == "token"

        # Existing mappings still work
        assert _norm_unit("blocks") == "blocks"
        assert _norm_unit("seconds") == "seconds"
        assert _norm_unit("%") == "%"
        assert _norm_unit("permill") == "permill"

        # Non-token falls back
        assert _norm_unit("unknown_unit_xyz") == "other"
        assert _norm_unit(None) == "other"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
