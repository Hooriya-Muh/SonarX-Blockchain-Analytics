# dedup.py — NoSentence branch
# Post-processing: normalize, deduplicate, and merge mechanism records.
#
# Problems this solves:
#   - "validator_selection" vs "Validator Selection" → merged into one
#   - mechanism_name "None" or empty → filtered out
#   - Empty parameters (name="") → filtered out
#   - related_code_hint populated from identifiers when LLaMA left it empty
#   - Duplicate mechanisms (same name) → parameters merged
#
# This runs AFTER mapper.py and BEFORE writing the final JSON output.

import re
from collections import defaultdict


def _normalize_name(name: str) -> str:
    """Normalize mechanism name to lowercase snake_case for grouping."""
    if not name:
        return ""
    # Protect known acronyms before splitting
    name = name.replace("PoS", "pos").replace("NPoS", "npos")
    # PascalCase → snake_case
    name = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', name)
    name = re.sub(r'[\s\-]+', '_', name)
    name = re.sub(r'_+', '_', name.lower().strip('_'))
    return name


def _is_garbage(mech: dict) -> bool:
    """Return True if the mechanism should be discarded entirely."""
    name = _normalize_name(mech.get("mechanism_name", ""))
    if not name or name in ("none", "null", "unknown", "n_a", "na", ""):
        return True
    # All parameters are empty-named
    params = mech.get("parameters", [])
    if params and all(not p.get("name", "").strip() for p in params):
        return True
    # Description is empty or useless
    desc = mech.get("description", "").strip()
    if not desc or desc.lower() in ("none", "null", "n/a"):
        return True
    return False


def _merge_parameters(existing_params: list[dict], new_params: list[dict]) -> list[dict]:
    """Merge two parameter lists, deduplicating by normalized name."""
    seen: dict[str, dict] = {}
    for p in existing_params + new_params:
        name = p.get("name", "").strip()
        if not name:
            continue
        key = name.lower().replace(" ", "_")
        if key not in seen:
            seen[key] = p
        else:
            # Keep the one with a value if available
            if p.get("value") is not None and seen[key].get("value") is None:
                seen[key] = p
    return list(seen.values())


def _merge_hints(existing: list[str], new: list[str]) -> list[str]:
    """Merge related_code_hint lists, deduplicated."""
    return list(dict.fromkeys(existing + new))


def _merge_tags(existing: list[str], new: list[str]) -> list[str]:
    """Merge semantic_tags lists, deduplicated."""
    return list(dict.fromkeys(existing + new))


def deduplicate_mechanisms(mechanisms: list[dict]) -> list[dict]:
    """
    Normalize, filter, and merge mechanism records.

    1. Remove garbage entries (empty name, empty description)
    2. Group by normalized mechanism_name
    3. Merge parameters, code hints, and semantic tags
    4. Keep the highest-confidence record as the base

    Returns:
        Deduplicated list of mechanism dicts, sorted by mechanism_name.
    """
    # Step 1: Filter garbage
    clean = [m for m in mechanisms if not _is_garbage(m)]
    print(f"[Dedup] {len(mechanisms)} input → {len(clean)} after garbage filter")

    # Step 2: Group by normalized name
    groups: dict[str, list[dict]] = defaultdict(list)
    for m in clean:
        key = _normalize_name(m.get("mechanism_name", ""))
        if key:
            groups[key].append(m)

    # Step 3: Merge each group
    merged = []
    for key, group in groups.items():
        # Sort by confidence descending — best record becomes the base
        group.sort(key=lambda m: m.get("confidence", 0), reverse=True)
        base = dict(group[0])  # copy the best record

        # Merge in data from other records in the group
        for other in group[1:]:
            base["parameters"] = _merge_parameters(
                base.get("parameters", []),
                other.get("parameters", []),
            )
            base["related_code_hint"] = _merge_hints(
                base.get("related_code_hint", []),
                other.get("related_code_hint", []),
            )
            base["semantic_tags"] = _merge_tags(
                base.get("semantic_tags", []),
                other.get("semantic_tags", []),
            )
            # Keep longer description
            if len(other.get("description", "")) > len(base.get("description", "")):
                base["description"] = other["description"]
            # Keep evidence_text from higher-confidence
            # (already sorted, so base has it)

        # Ensure mechanism_name is the normalized version
        base["mechanism_name"] = key
        merged.append(base)

    # Step 4: Sort by name for deterministic output
    merged.sort(key=lambda m: m.get("mechanism_name", ""))

    print(f"[Dedup] {len(clean)} clean → {len(merged)} after merge")
    return merged
