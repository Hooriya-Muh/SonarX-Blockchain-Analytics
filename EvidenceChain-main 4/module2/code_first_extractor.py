"""
Module 2 — Code-First Extractor (Phase 1: Recall)

Converts unmatched AST hits into CODE_ONLY candidates using name/value-based
filtering. These are PoS parameters that exist in source code but were not
referenced in any documentation rule.

Called from path_a_extractor.py after the doc-driven matching loop.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_HEX_RE = re.compile(r"^0[xX][0-9a-fA-F_]+$")
_RESOLVABLE_VALUE_RE = re.compile(
    r"^(?:Perbill|Permill|Percent)::from_(?:percent|parts|perthousand)\s*\([\d_]+\)"
    r"|^Const(?:U8|U16|U32|U64|U128)<\{?[\d_]+\}?>"
    r"|^prod_or_fast!\s*\(\s*[\d_]+"
    r"|^[\d][\d_]*\s*\*\s*(?:MINUTES|HOURS|DAYS|WEEKS)$"
)


def _is_numeric_value(raw_value) -> bool:
    """Return True iff raw_value represents a numeric constant (int, float, hex,
    or a known resolvable expression: Perbill/Permill, ConstU*, prod_or_fast!, N*DAYS).

    Filters out struct literals, Location::new(...), Weight::from_parts(...),
    and other non-numeric expressions that happen to live in pallet directories.
    """
    if raw_value is None:
        return False
    if isinstance(raw_value, (int, float)):
        return True
    s = str(raw_value).strip()
    try:
        float(s.replace("_", ""))
        return True
    except (ValueError, TypeError):
        pass
    if _HEX_RE.match(s.replace("_", "")):
        return True
    if _RESOLVABLE_VALUE_RE.match(s):
        return True
    return False


# ---------------------------------------------------------------------------
# Filter config — loaded once at import time from filter_config.json
# ---------------------------------------------------------------------------

_FILTER_CONFIG_PATH = Path(__file__).parent / "filter_config.json"
try:
    _FILTER_CONFIG: dict = json.loads(_FILTER_CONFIG_PATH.read_text(encoding="utf-8"))
except Exception:
    _FILTER_CONFIG = {}


def _build_pallet_paths() -> dict[str, frozenset]:
    """Build per-framework pallet/module allowlist from filter_config.json."""
    result: dict[str, frozenset] = {}
    for fw, cfg in _FILTER_CONFIG.items():
        if fw.startswith("_"):
            continue
        paths = cfg.get("pallet_paths") or cfg.get("module_paths") or []
        result[fw] = frozenset(p.lower() for p in paths)
    return result


def _build_asset_block_paths() -> dict[str, frozenset]:
    """Build per-framework asset/liquidity-pool path blocklist."""
    result: dict[str, frozenset] = {}
    for fw, cfg in _FILTER_CONFIG.items():
        if fw.startswith("_"):
            continue
        paths = cfg.get("asset_block_paths") or []
        result[fw] = frozenset(p.lower() for p in paths)
    return result


_PALLET_PATHS: dict[str, frozenset] = _build_pallet_paths()
_ASSET_BLOCK_PATHS: dict[str, frozenset] = _build_asset_block_paths()


# ---------------------------------------------------------------------------
# Fragment sets — two-tier PoS relevance scoring
# ---------------------------------------------------------------------------

# Words uniquely associated with PoS protocol mechanics.
# A symbol is immediately relevant if ANY word starts with one of these.
_POS_SPECIFIC_FRAGMENTS = frozenset({
    "stake", "staking", "bond", "unbond", "nominator", "nomination",
    "validator", "slash", "reward", "era", "epoch", "commission",
    "delegation", "inflation", "issuance", "election", "session",
    "babe", "grandpa", "beefy",
    # Extended PoS pallets identified as missing (election engine, pools, bags-list)
    "phragmen", "phragmms", "bags", "pool", "unstake",
    "offence", "offense", "equivocation", "chilling",
    "payout", "imbalance", "exposure", "elected",
    "parachain", "paras", "scheduler", "coretime",
    # Governance / Treasury / Coretime (Cycle 5 additions)
    "treasury", "referend", "govern", "broker",
    "enact", "voting", "deposit", "spend",
    "slot", "millisec",
    "burn",   # Treasury burn ratio
})

# Words that indicate a parameter concept but need a numeric value to qualify.
# Alone they're too generic (e.g. "duration" could mean anything).
_POS_GENERIC_FRAGMENTS = frozenset({
    "duration", "period", "delay", "limit", "fee", "rate",
    "threshold", "minimum", "maximum", "count", "weight",
})

# If ANY word in the symbol name exactly equals one of these,
# the symbol is non-PoS even if it has a value and a good path.
_SYMBOL_BLOCK_WORDS = frozenset({
    "log", "target", "version", "migration", "benchmark",
    "test", "mock", "dummy", "prefix", "hash",
    "author", "call", "stack", "bloom", "evm", "wasm",
    "account",   # crypto account ID, not a PoS parameter
    "pallet",    # pallet marker constants, not numeric params
})

# File path substrings that disqualify a hit (framework-specific).
# Paths are normalised to forward-slashes before matching.
_BLOCK_PATH_HINTS: dict[str, frozenset] = {
    "substrate": frozenset([
        "benchmark", "benchmarking", "weights",
        "mock", "test", "tests", "fixtures",
        "bridges",       # bridge relay code
        "/primitives/",  # low-level crypto, not pallet parameters
        "/node/",        # client node code (polkadot/node/)
        "/client/",      # substrate client libraries
        "/rpc",          # RPC interfaces
        "/runtimes/",    # reference runtime configs (not pallet definitions)
        "/docs/",        # documentation/tutorial files
        # Note: cumulus removed — nomination-pools and staking-async live there on Westend
    ]),
    "cosmos_sdk": frozenset([
        "simulation",
        "cli",
        "legacy",
        "testutil",
        "_test",
    ]),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _symbol_words(symbol: str) -> list[str]:
    """
    Split UPPER_SNAKE_CASE and PascalCase into lowercase words.

    Examples
    --------
    "MaxNominations"      → ["max", "nominations"]
    "BONDING_DURATION"    → ["bonding", "duration"]
    "ACCOUNT"             → ["account"]          # "count" ≠ substring any more
    "BeefySetIdSessionEntries" → ["beefy", "set", "id", "session", "entries"]
    """
    # Insert _ before an uppercase letter that follows a lowercase letter or digit
    s = re.sub(r"([a-z\d])([A-Z])", r"\1_\2", symbol)
    # Insert _ between a run of uppercase letters and a following uppercase+lowercase
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    return [w.lower() for w in re.split(r"[_\-]+", s) if w]


def _is_blocked_path(file_path: str, framework: str) -> bool:
    hints = _BLOCK_PATH_HINTS.get(framework, frozenset())
    normalised = file_path.replace("\\", "/").lower()
    return any(hint in normalised for hint in hints)


def _is_asset_pool_path(file_path: str, framework: str) -> bool:
    """Return True if file_path is under a non-PoS asset/liquidity-pool module."""
    asset_paths = _ASSET_BLOCK_PATHS.get(framework, frozenset())
    normalised = file_path.replace("\\", "/").lower()
    return any(p in normalised for p in asset_paths)


def _is_pallet_path(file_path: str, framework: str) -> bool:
    """Return True if file_path is under a known PoS pallet/module directory."""
    pallet_paths = _PALLET_PATHS.get(framework, frozenset())
    normalised = file_path.replace("\\", "/").lower()
    return any(p in normalised for p in pallet_paths)


def _is_pos_relevant(hit: dict, framework: str) -> tuple[bool, str]:
    """
    Three-tier PoS relevance check — optimised for high recall (false negative < false positive).

    Returns (relevant: bool, reason: str) where reason is a short audit label.

    Tier 0 — pallet allowlist (highest priority after symbol block):
      File is in a known PoS pallet directory AND hit has a numeric raw_value → PASS.

    Tier 1 (strict, no value required): symbol contains a PoS-specific word → PASS

    Tier 2 (loose, requires numeric value): symbol contains a PoS-generic word
      AND the hit already has a numeric raw_value extracted.

    Block conditions (checked before tiers):
      - Symbol word matches _SYMBOL_BLOCK_WORDS       (always applied first)
      - File path under non-PoS asset/liquidity pools (applied before pallet allowlist)
      - File path matches _BLOCK_PATH_HINTS            (applied after pallet allowlist)
    """
    symbol = hit.get("symbol", "")
    words = _symbol_words(symbol)
    word_set = frozenset(words)

    # Symbol block words are never overridden
    if word_set & _SYMBOL_BLOCK_WORDS:
        return False, "blocked_symbol_word"

    has_value = hit.get("raw_value") is not None
    fp = hit.get("file", "")
    is_asset_pool = _is_asset_pool_path(fp, framework)

    # Tier 0: pallet allowlist supersedes path block (recall-first policy)
    # Asset/liquidity-pool paths are excluded from Tier 0 to reduce non-PoS pool FPs.
    if not is_asset_pool and _is_pallet_path(fp, framework) and _is_numeric_value(hit.get("raw_value")):
        return True, "tier0_pallet_numeric"

    # Block list on file path (applied after pallet allowlist)
    if _is_blocked_path(fp, framework):
        return False, "blocked_path"

    # Tier 1: PoS-specific word (prefix match covers plurals, gerunds)
    # Still runs for asset-pool files so PoS keywords (session, slash, etc.) pass.
    if any(w.startswith(frag) for w in words for frag in _POS_SPECIFIC_FRAGMENTS):
        # Suppress generic "pool" keyword matches from non-PoS pool modules
        if is_asset_pool and word_set <= {"pool", "cost", "fee", "reward", "staker"}:
            return False, "blocked_asset_pool_generic"
        return True, "tier1_pos_specific"

    # Tier 2: PoS-generic word + numeric value already extracted
    if has_value and any(w.startswith(frag) for w in words for frag in _POS_GENERIC_FRAGMENTS):
        if is_asset_pool:
            return False, "blocked_asset_pool_generic"
        return True, "tier2_generic_numeric"

    return False, "no_match"


def _synthetic_rule_id(symbol_name: str) -> str:
    """
    Generate a normalized rule_id for code-only parameters.
    Uses lower_snake_case without a CODE_ONLY prefix so symbols.jsonl stays clean.
    """
    safe = re.sub(r"[^\w]", "_", symbol_name.strip()).lower()[:80]
    # Collapse multiple underscores
    safe = re.sub(r"_+", "_", safe).strip("_")
    return safe if safe else "unknown_symbol"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_code_first(
    all_hits: list[dict],
    matched_symbols: list[dict],
    repo_dir: Path,
    framework: str,
) -> list[dict]:
    """
    Scan all_hits for PoS-relevant constants that were NOT matched to any
    doc-driven rule, and return them as CODE_ONLY symbol records.

    Parameters
    ----------
    all_hits       : Full AST hit list from path_a_extractor (all source files)
    matched_symbols: Symbols already matched to mechanisms.jsonl rules
    repo_dir       : Absolute path to the cloned repository root
    framework      : "substrate" or "cosmos_sdk"

    Returns
    -------
    List of CODE_ONLY symbol dicts with the same schema as symbols.jsonl,
    plus extra fields: discovery_source, needs_extraction.
    """
    def _norm(p: str) -> str:
        """Normalise path separators for cross-platform dedup."""
        return p.replace("\\", "/").lower()

    # Level 1a dedup: skip hits at exact (file, line) of a matched symbol
    matched_file_lines: set[tuple[str, int]] = {
        (_norm(s.get("file", "")), s.get("line", -1))
        for s in matched_symbols
    }
    # Level 1b dedup: skip hits with same (file, symbol) as a matched symbol —
    # catches cases where the same constant appears at slightly different line
    # numbers across two scan passes (e.g. storage item vs const definition).
    matched_file_symbols: set[tuple[str, str]] = {
        (_norm(s.get("file", "")), s.get("symbol", ""))
        for s in matched_symbols
        if s.get("symbol") and s.get("symbol") != "NOT_FOUND"
    }

    # Level 2 dedup: symbol identity = (file_path, symbol_name)
    seen: set[tuple[str, str]] = set()
    code_only: list[dict] = []

    for hit in all_hits:
        raw_file = hit.get("file", "")
        # Normalise to repo-relative path
        try:
            file_rel = str(Path(raw_file).relative_to(repo_dir))
        except ValueError:
            file_rel = raw_file

        norm_file = _norm(file_rel)
        line_no = hit.get("line", -1)
        symbol = hit.get("symbol") or hit.get("raw_line", "")

        if not symbol:
            continue

        # Skip hits already covered by a doc-driven symbol (line-based)
        if (norm_file, line_no) in matched_file_lines:
            continue

        # Skip hits where same (file, symbol) already appears in doc-driven
        if (norm_file, symbol) in matched_file_symbols:
            continue

        # Symbol identity dedup
        identity = (file_rel, symbol)
        if identity in seen:
            continue

        # PoS relevance filter (word-boundary, three-tier)
        relevant, reason = _is_pos_relevant(hit, framework)
        if not relevant:
            continue

        seen.add(identity)
        code_only.append({
            # Core symbol fields (symbols.jsonl schema)
            "symbol_id":          f"{file_rel}::{symbol}",
            "rule_id":            _synthetic_rule_id(symbol),
            "param_name":         symbol,
            # M5 schema required fields — defaults for undocumented params
            "rule_name":          symbol,
            "rule_type":          "other",
            "unit":               "other",
            "doc_value":          None,
            # Code location
            "symbol":             symbol,
            "framework":          framework,
            "file":               file_rel,
            "line":               line_no,
            # Value fields (may be None — Module 3 Layer 1/2 will fill)
            "raw_value":          hit.get("raw_value"),
            "lineage":            hit.get("lineage"),
            # Metadata
            "confidence":         0.7,
            "label_source":       "code_first",
            "training_candidate": True,
            "needs_extraction":   hit.get("needs_extraction", False),
            "claim_origin":       "code",
            "mechanism_origin_hint": "code",
            "candidate_source":   "code_first",
            # Audit trail
            "discovery_source":   "code_first",
            "filter_reason":      reason,
            # Usage data defaults — enriched by path_a_extractor or docs_enricher
            "used_in_functions":  [],
            "usage_facts":        [{"function": None, "context": "definition_only", "line": line_no}],
            "call_edges":         [],
            # Claim linkage defaults
            "linked_claims":      [],
            "linked_claim_ids":   [],
            "primary_claim_id":   None,
            "seed_symbol":        None,
            "graph_hops":         None,
        })

    return code_only
