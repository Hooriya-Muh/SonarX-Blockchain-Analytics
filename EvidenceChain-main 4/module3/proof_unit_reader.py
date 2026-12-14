"""
Module 3 — ProofUnit Reader

Loads proof units produced by Module 2's proof_unit_builder and canonicalizes
their symbol IDs using Module 3's canonical symbol registry. This bridges the
code-first ProofUnit layer into Module 3's relation builder.
"""

from __future__ import annotations

import json
from pathlib import Path


def load_and_canonicalize_proof_units(
    chain_dir: Path,
    chain: str,
    symbol_to_canonical: dict[str, str],
) -> list[dict]:
    """Load proof units and add canonical_sym_id to each symbol entry.

    Parameters
    ----------
    chain_dir:
        Root workspace directory for this chain (e.g. workspace/polkadot).
    chain:
        Chain name (e.g. "polkadot").
    symbol_to_canonical:
        Mapping from raw symbol_id → canonical_symbol_id, as returned by
        build_canonical_symbol_records in Module 3's canonical_registry.

    Returns
    -------
    List of proof unit dicts with each symbol entry augmented by a
    ``canonical_sym_id`` field. Returns [] if the proof units file does
    not exist.
    """
    in_path = chain_dir / "docs" / f"{chain}_proof_units.jsonl"
    if not in_path.exists():
        return []

    proof_units: list[dict] = []
    with in_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            pu = json.loads(line)
            # Augment each symbol entry with its canonical ID
            augmented_symbols: list[dict] = []
            for sym in pu.get("symbols", []):
                sym = dict(sym)  # shallow copy — do not mutate original
                raw_id = str(sym.get("symbol_id") or "")
                sym["canonical_sym_id"] = symbol_to_canonical.get(raw_id, "")
                augmented_symbols.append(sym)
            pu = dict(pu)
            pu["symbols"] = augmented_symbols
            proof_units.append(pu)

    return proof_units


def index_proof_units_by_symbol(
    canonical_proof_units: list[dict],
) -> dict[str, list[dict]]:
    """Build an index from canonical_sym_id → list of proof units.

    Parameters
    ----------
    canonical_proof_units:
        Proof units as returned by load_and_canonicalize_proof_units.

    Returns
    -------
    Dict mapping each canonical_sym_id to the list of proof units that
    reference it. Proof units with no resolved canonical IDs are omitted.
    """
    index: dict[str, list[dict]] = {}
    for pu in canonical_proof_units:
        for sym in pu.get("symbols", []):
            can_id = str(sym.get("canonical_sym_id") or "")
            if not can_id:
                continue
            index.setdefault(can_id, [])
            # Avoid duplicates (same pu may appear via multiple symbols)
            if pu not in index[can_id]:
                index[can_id].append(pu)
    return index
