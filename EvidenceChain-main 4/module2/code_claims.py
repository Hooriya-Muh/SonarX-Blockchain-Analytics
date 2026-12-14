from __future__ import annotations

from pathlib import Path

from claims_bridge import synthesize_code_claims, write_jsonl


def build_code_claims(symbols: list[dict], blockchain_name: str) -> list[dict]:
    """Synthesize code-origin claims from code inventory symbols."""
    return synthesize_code_claims(symbols, blockchain_name=blockchain_name)


def save_code_claims(path: Path, claims: list[dict]) -> None:
    """Persist synthesized code claims to JSONL."""
    write_jsonl(path, claims)
