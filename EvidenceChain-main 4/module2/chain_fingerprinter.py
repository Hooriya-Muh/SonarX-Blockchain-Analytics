"""
chain_fingerprinter.py — Framework Detection

Reads go.mod / Cargo.toml / README.md from a cloned repository to determine
which blockchain framework it uses. Result is cached in framework_registry.json
so repeated runs do not re-scan the repository.

Supported frameworks:
    cosmos_sdk  — go.mod contains "cosmos/cosmos-sdk"
    substrate   — Cargo.toml contains "substrate" or "polkadot"
    unknown     — no recognised framework detected (falls back to Path B)
"""

import json
from pathlib import Path


# Files inspected for framework signals, in priority order
_SIGNAL_FILES = ["go.mod", "Cargo.toml", "README.md"]


def _read_safe(path: Path) -> str:
    """Return file contents or empty string if the file does not exist."""
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _detect_framework(repo_dir: Path) -> str:
    """
    Scan the repository root for framework signals.
    Returns one of: 'cosmos_sdk', 'substrate', 'unknown'.
    """
    go_mod = _read_safe(repo_dir / "go.mod")
    if "cosmos/cosmos-sdk" in go_mod:
        return "cosmos_sdk"

    cargo_toml = _read_safe(repo_dir / "Cargo.toml")
    if "substrate" in cargo_toml or "polkadot" in cargo_toml:
        return "substrate"

    # Fallback: scan README for strong framework keywords
    readme = _read_safe(repo_dir / "README.md")
    readme_lower = readme.lower()
    if "cosmos sdk" in readme_lower or "cosmwasm" in readme_lower:
        return "cosmos_sdk"
    if "substrate" in readme_lower and "pallet" in readme_lower:
        return "substrate"

    return "unknown"


def fingerprint(
    repo_dir: Path,
    chain: str,
    chain_dir: Path,
    module2_dir: Path,
) -> tuple[str, Path]:
    """
    Determine the framework for a cloned repository.

    Checks the per-chain registry cache first; runs detection if not cached.
    Writes the result back to the registry.

    Args:
        repo_dir:    Path to the cloned repository root.
        chain:       Blockchain name (e.g. "polkadot").
        chain_dir:   workspace/{chain}/ directory.
        module2_dir: module2/ directory (not used here, kept for symmetry).

    Returns:
        (framework_name, registry_path)
    """
    registry_path = chain_dir / "framework_registry.json"

    # Load existing registry (or start fresh)
    registry: dict = {}
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

    repo_key = repo_dir.name  # e.g. "paritytech__polkadot-sdk"

    if repo_key in registry:
        framework = registry[repo_key]["framework"]
        print(f"[fingerprinter] Cache hit — {repo_key}: {framework}")
        return framework, registry_path

    # Run fresh detection
    framework = _detect_framework(repo_dir)

    registry[repo_key] = {
        "chain": chain,
        "framework": framework,
        "repo_dir": str(repo_dir),
    }
    registry_path.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[fingerprinter] Detected — {repo_key}: {framework} (cached)")
    return framework, registry_path
