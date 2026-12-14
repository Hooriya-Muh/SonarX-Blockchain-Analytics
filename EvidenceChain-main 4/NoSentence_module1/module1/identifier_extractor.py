# identifier_extractor.py
# Extracts code identifiers and numeric values from document chunks using regex.
# These identifiers are passed to LLaMA alongside the chunk text so it can
# populate related_code_hint accurately — without guessing.
#
# Patterns are blockchain-agnostic: PascalCase, SCREAMING_SNAKE, backtick code,
# numeric values with units, and Substrate/Cosmos type names appear in technical
# documentation across all PoS chains.

import re
from typing import NamedTuple


class ChunkIdentifiers(NamedTuple):
    """Identifiers extracted from a single chunk."""
    pascal_case: list[str]       # BondingDuration, MaxNominators
    screaming_snake: list[str]   # MAX_VALIDATORS, EPOCH_DURATION
    backtick_code: list[str]     # `slash_fraction`, `sessions_per_era`
    numeric_values: list[str]    # "28 days", "0.05", "1000 DOT", "6 seconds"
    type_hints: list[str]        # Perbill, Permill, BlockNumber, EraIndex
    api_paths: list[str]         # /staking/params, /slashing/parameters


# --- Compiled patterns ---

# PascalCase: 2+ words each starting with uppercase (e.g. BondingDuration)
# Excludes common English words and short acronyms
_PASCAL_RE = re.compile(r'\b([A-Z][a-z]+(?:[A-Z][a-z0-9]+)+)\b')

# SCREAMING_SNAKE_CASE: all caps with underscores, 3+ chars (e.g. MAX_VALIDATORS)
_SCREAMING_RE = re.compile(r'\b([A-Z][A-Z0-9_]{2,})\b')

# Backtick-wrapped code: `some_identifier` or `SomeIdentifier`
_BACKTICK_RE = re.compile(r'`([A-Za-z_][A-Za-z0-9_.:]+)`')

# Numeric values with optional units:
#   "28 days", "0.1%", "1000 DOT", "6 seconds", "10 eras", "100 blocks"
_NUMERIC_RE = re.compile(
    r'\b(\d[\d,_.]*(?:\.\d+)?)\s*'
    r'(%|'
    r'(?:days?|hours?|minutes?|seconds?|blocks?|slots?|epochs?|eras?|sessions?|'
    r'DOT|KSM|ATOM|SOL|NEAR|ETH|ADA|AVAX|tokens?|coins?|planck|lamports?|gwei|wei|'
    r'validators?|nominators?|collators?)\b)?',
    re.IGNORECASE
)

# Substrate / Cosmos type hints that appear in documentation
_TYPE_HINTS = frozenset({
    'Perbill', 'Permill', 'Percent', 'PerThing', 'FixedU128', 'FixedI128',
    'BlockNumber', 'EraIndex', 'SessionIndex', 'Balance', 'Moment',
    'AccountId', 'Hash', 'Weight', 'DispatchClass',
    'sdk.Dec', 'sdk.Int', 'sdk.Coin', 'math.LegacyDec',
    'time.Duration', 'uint64', 'uint32', 'int64', 'int32',
})
_TYPE_RE = re.compile(
    r'\b(' + '|'.join(re.escape(t) for t in sorted(_TYPE_HINTS, key=len, reverse=True)) + r')\b'
)

# API / RPC paths: /staking/params, /cosmos/staking/v1beta1/params
_API_RE = re.compile(r'(/[a-z][a-z0-9_/]*(?:params|parameters|validators|delegators|slashing)[a-z0-9_/]*)')

# Common English PascalCase words to exclude (not code identifiers)
_PASCAL_EXCLUDE = frozenset({
    'The', 'This', 'That', 'These', 'Those', 'Some', 'Any', 'Each', 'Every',
    'Proof', 'Stake', 'ProofOfStake', 'Unlike', 'However', 'Therefore',
    'Figure', 'Table', 'Section', 'Chapter', 'Appendix', 'Note', 'Warning',
    'Please', 'Also', 'See', 'For', 'More', 'Information', 'About',
    'Before', 'After', 'During', 'Between', 'Within', 'Without',
})

# Common SCREAMING_SNAKE that are not code constants
_SCREAMING_EXCLUDE = frozenset({
    'URL', 'API', 'HTTP', 'HTTPS', 'JSON', 'RPC', 'TCP', 'UDP', 'DNS',
    'HTML', 'CSS', 'PDF', 'SHA', 'RSA', 'AES', 'TLS', 'SSL',
    'TODO', 'FIXME', 'NOTE', 'HACK', 'WARNING', 'DEPRECATED',
    'AND', 'NOT', 'THE', 'FOR', 'NOR',
})


def extract_identifiers(chunk_text: str) -> ChunkIdentifiers:
    """
    Extract code identifiers and numeric values from a document chunk.

    Args:
        chunk_text: Raw text of a single document chunk.

    Returns:
        ChunkIdentifiers namedtuple with deduplicated lists.
    """
    # PascalCase
    pascal = []
    for m in _PASCAL_RE.finditer(chunk_text):
        word = m.group(1)
        if word not in _PASCAL_EXCLUDE and len(word) > 4:
            pascal.append(word)

    # SCREAMING_SNAKE
    screaming = []
    for m in _SCREAMING_RE.finditer(chunk_text):
        word = m.group(1)
        if word not in _SCREAMING_EXCLUDE and len(word) > 3:
            screaming.append(word)

    # Backtick code
    backtick = [m.group(1) for m in _BACKTICK_RE.finditer(chunk_text)]

    # Numeric values with units
    numeric = []
    for m in _NUMERIC_RE.finditer(chunk_text):
        num = m.group(1)
        unit = m.group(2) or ""
        combined = f"{num} {unit}".strip() if unit else num
        if combined and num != "0":  # skip bare zeros
            numeric.append(combined)

    # Type hints
    types = list(dict.fromkeys(m.group(1) for m in _TYPE_RE.finditer(chunk_text)))

    # API paths
    apis = list(dict.fromkeys(m.group(1) for m in _API_RE.finditer(chunk_text)))

    # Deduplicate while preserving order
    return ChunkIdentifiers(
        pascal_case=list(dict.fromkeys(pascal)),
        screaming_snake=list(dict.fromkeys(screaming)),
        backtick_code=list(dict.fromkeys(backtick)),
        numeric_values=list(dict.fromkeys(numeric)),
        type_hints=types,
        api_paths=apis,
    )


def format_identifiers_for_prompt(ids: ChunkIdentifiers) -> str:
    """
    Format extracted identifiers as a structured string to inject into the
    LLaMA prompt alongside the chunk text.

    Returns empty string if no identifiers were found.
    """
    parts = []

    all_code = list(dict.fromkeys(ids.backtick_code + ids.pascal_case + ids.screaming_snake))
    if all_code:
        parts.append(f"Code identifiers found: {', '.join(all_code[:30])}")

    if ids.numeric_values:
        parts.append(f"Numeric values found: {', '.join(ids.numeric_values[:20])}")

    if ids.type_hints:
        parts.append(f"Type hints found: {', '.join(ids.type_hints[:10])}")

    if ids.api_paths:
        parts.append(f"API paths found: {', '.join(ids.api_paths[:5])}")

    return "\n".join(parts)
