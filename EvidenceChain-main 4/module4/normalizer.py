"""
Module 4 — Normalizer

Converts raw_value strings from extractions.jsonl into a canonical
code_value with an explicit unit, using rules defined in unit_registry.json.

Conversion priority (first match wins):
  1. raw_value is None             → code_value=None, scale_log=None
  2. symbol name keyword match     → apply scale rule (ms→s, Perbill→%, etc.)
  3. raw_value pattern match       → hex→decimal, tuple→ratio
  4. no match                      → code_value=raw_value, scale_log=None

doc_value is passed through unchanged — it was set by Module 3 and is not
modified here.
"""

import json
import re
from pathlib import Path

REGISTRY_PATH = Path(__file__).resolve().parent / "unit_registry.json"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_rules(path: Path = REGISTRY_PATH) -> list[dict]:
    """Load conversion rules from unit_registry.json."""
    return json.loads(path.read_text(encoding="utf-8"))["rules"]


def normalize_record(rec: dict, rules: list[dict]) -> dict:
    """
    Apply unit conversion to a single extractions record.

    Returns a new dict (original is not mutated) with two fields added:
      code_value  — converted value string, or raw_value if no rule matched,
                    or None if raw_value is None
      scale_log   — human-readable conversion description, or None
    """
    result = dict(rec)
    raw = rec.get("raw_value")
    symbol: str = rec.get("symbol") or ""

    if raw is None:
        result["code_value"] = None
        result["scale_log"] = None
        return result

    raw_str = str(raw).strip()
    symbol_upper = symbol.upper()

    # --- Priority 2: symbol name keyword match ---
    for rule in rules:
        keywords: list[str] = rule.get("symbol_contains", [])
        if any(kw.upper() in symbol_upper for kw in keywords):
            code_value, scale_log = _apply_rule(raw_str, rule)
            result["code_value"] = code_value
            result["scale_log"] = scale_log
            return result

    # --- Priority 3: raw_value pattern match ---
    for rule in rules:
        pattern: str | None = rule.get("value_pattern")
        if pattern and re.fullmatch(pattern, raw_str):
            code_value, scale_log = _apply_rule(raw_str, rule)
            result["code_value"] = code_value
            result["scale_log"] = scale_log
            return result

    # --- Priority 4: no match — try numeric parse, else None ---
    # Module 5 requires code_value to be float|None. Plain integer/float literals
    # from code (e.g. "1000", "1_000_000", "3.14") are converted to float here.
    # Non-numeric expressions ("Permill::from_parts(5)", "512 blocks") → None
    # so Module 5 treats them as missing rather than failing schema validation.
    numeric = _try_numeric(raw_str)
    result["code_value"] = numeric  # float or None
    result["scale_log"] = None
    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _apply_rule(raw_str: str, rule: dict) -> tuple[float | int | str | None, str | None]:
    """
    Apply a single conversion rule to raw_str.

    Returns (code_value, scale_log) where code_value is:
      - float  for scale conversions (ms→s, Perbill→%, etc.)
      - int    for hex→decimal conversions
      - None   for tuple/ratio (not numerically comparable)
      - raw_str on conversion error so the record is still usable downstream
    """
    log: str | None = rule.get("log")
    scale: float | None = rule.get("scale")
    canonical_unit: str = rule.get("canonical_unit", "")

    # Numeric scale conversion (ms→s, Perbill→%, etc.)
    if scale is not None:
        try:
            numeric = float(raw_str.replace("_", ""))  # Rust allows 1_000
            converted = numeric * scale
            return converted, log or f"{raw_str} × {scale} → {converted:.6g} {canonical_unit}".strip()
        except ValueError:
            return None, None

    # Hex → decimal
    if canonical_unit == "decimal":
        try:
            return int(raw_str, 16), log
        except ValueError:
            return None, None

    # Tuple → ratio: not numerically comparable — skip
    if canonical_unit == "ratio":
        return None, None

    return None, None


def _try_numeric(raw_str: str) -> float | None:
    """
    Try to parse raw_str as a plain numeric literal.
    Handles Rust/Go underscore separators (1_000 → 1000).
    Returns float on success, None otherwise.
    """
    try:
        return float(raw_str.replace("_", ""))
    except ValueError:
        return None
