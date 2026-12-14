"""
Module 2 — Code Indexing Pipeline
Entry point: given a GitHub repo URL and blockchain name, produces symbols.jsonl

Usage:
    python module2/pipeline.py \
        --github-url https://github.com/paritytech/polkadot-sdk \
        --blockchain-name polkadot

Input:  workspace/{chain}/docs/{chain}_claims.jsonl when available
        fallback -> workspace/{chain}/docs/{chain}_mechanisms.jsonl
Output: workspace/{chain}/docs/{chain}_symbols.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Resolve project root and add module2/ to sys.path for sibling imports
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
MODULE2_DIR = ROOT / "module2"
WORKSPACE = ROOT / "workspace"

if str(MODULE2_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE2_DIR))

from repo_cloner import clone_repo  # returns (repo_dir, index_path)
from chain_fingerprinter import fingerprint
from path_a_extractor import extract_path_a
from path_b_extractor import extract_path_b
from symbol_merger import merge_symbols
from claims_bridge import synthesize_code_claims, write_jsonl
from const_index_builder import build_const_index, save_const_index
from docs_enricher import enrich_with_claims
from code_inventory import extract_code_inventory, save_code_inventory
from code_claims import build_code_claims, save_code_claims
from doc_code_linker import link_doc_claims_to_code, save_jsonl
from structural_cache import build_structural_artifacts, save_structural_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 2 — Code Indexing")
    parser.add_argument(
        "--github-url",
        required=True,
        help="GitHub repository URL (e.g. https://github.com/paritytech/polkadot-sdk)",
    )
    parser.add_argument(
        "--blockchain-name",
        required=True,
        help="Blockchain name used as workspace namespace (e.g. polkadot)",
    )
    parser.add_argument(
        "--no-clone",
        action="store_true",
        help="Skip cloning if repo already exists in workspace",
    )
    parser.add_argument(
        "--code-first",
        action="store_true",
        help="Build code inventory first, then optionally attach Module 1 doc claims",
    )
    return parser.parse_args()


def load_rules(chain_dir: Path, chain: str) -> list[dict]:
    """Load claims.jsonl when present, else fall back to mechanisms.jsonl."""
    claims_path = chain_dir / "docs" / f"{chain}_claims.jsonl"
    mechanisms_path = chain_dir / "docs" / f"{chain}_mechanisms.jsonl"
    input_path = claims_path if claims_path.exists() else mechanisms_path
    if not input_path.exists():
        print(f"[ERROR] no claims or mechanisms file found under {chain_dir / 'docs'}")
        print("        Run Module 1 first to generate it.")
        sys.exit(1)

    records = []
    with input_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"[pipeline] Loaded {len(records)} rule seeds from {input_path}")
    if records and "claim_id" not in records[0]:
        from module1.claims import build_claims_from_mechanisms
        records = build_claims_from_mechanisms(records, blockchain_name=chain)
        print(f"[pipeline] Bridged mechanisms -> {len(records)} canonical claims")
    return records


def _param_name_for_rule(rule: dict) -> str:
    params = rule.get("parameters") or [{}]
    if len(params) == 1:
        return params[0].get("name", "")
    return ""


def _unmatched_rules(rules: list[dict], symbols: list[dict]) -> list[dict]:
    matched = {
        (sym.get("rule_id", ""), sym.get("param_name", ""))
        for sym in symbols
        if sym.get("symbol") not in (None, "", "NOT_FOUND")
        and sym.get("claim_origin", "docs") != "code"
    }
    return [
        rule for rule in rules
        if (rule.get("rule_id", rule.get("mechanism_name", "unknown")), _param_name_for_rule(rule)) not in matched
    ]


def ensure_dirs(chain_dir: Path) -> None:
    """Create per-chain workspace subdirectories."""
    for sub in ("docs", "cache", "repos", "indices"):
        (chain_dir / sub).mkdir(parents=True, exist_ok=True)


def run_pipeline(github_url: str, chain: str, skip_clone: bool, code_first: bool) -> None:
    # ------------------------------------------------------------------
    # 1. Prepare workspace directories
    # ------------------------------------------------------------------
    chain_dir = WORKSPACE / chain
    ensure_dirs(chain_dir)
    print(f"\n{'='*60}")
    print(f"  Module 2 — Code Indexing  |  chain: {chain}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # 2. Clone GitHub repository + build file index
    # ------------------------------------------------------------------
    repo_dir, index_path = clone_repo(
        github_url=github_url,
        repos_dir=chain_dir / "repos",
        indices_dir=chain_dir / "indices",
        skip_if_exists=skip_clone,
    )

    # ------------------------------------------------------------------
    # 3. Fingerprint framework (cosmos_sdk / substrate / unknown)
    # ------------------------------------------------------------------
    framework, registry_path = fingerprint(
        repo_dir=repo_dir,
        chain=chain,
        chain_dir=chain_dir,
        module2_dir=MODULE2_DIR,
    )
    print(f"[pipeline] Framework detected: {framework}")

    if code_first:
        run_code_first_pipeline(
            chain=chain,
            chain_dir=chain_dir,
            repo_dir=repo_dir,
            index_path=index_path,
            framework=framework,
        )
        return

    # ------------------------------------------------------------------
    # 4. Load mechanisms (Module 1 output)
    # ------------------------------------------------------------------
    rules = load_rules(chain_dir, chain)

    # ------------------------------------------------------------------
    # 5. Extract symbols — Path A or Path B
    # ------------------------------------------------------------------
    symbols_a: list[dict] = []
    symbols_b: list[dict] = []
    all_const_hits: list[dict] = []

    if framework in ("cosmos_sdk", "substrate"):
        # Path A: deterministic pattern registry + Tree-sitter
        print("[pipeline] Taking Path A — Pattern Registry + Tree-sitter")
        symbols_a, all_const_hits = extract_path_a(
            mechanisms=rules,
            repo_dir=repo_dir,
            framework=framework,
            module2_dir=MODULE2_DIR,
        )
        rescue_rules = _unmatched_rules(rules, symbols_a)
        if rescue_rules:
            print(f"[pipeline] Path B rescue on {len(rescue_rules)} unmatched rule seeds")
            symbols_b = extract_path_b(
                mechanisms=rescue_rules,
                repo_dir=repo_dir,
                index_path=index_path,
                chain=chain,
                chain_dir=chain_dir,
                framework=framework,
            )
    else:
        # Path B: Grep + CodeBERT semantic matching
        print("[pipeline] Taking Path B — Grep + CodeBERT")
        symbols_b = extract_path_b(
            mechanisms=rules,
            repo_dir=repo_dir,
            index_path=index_path,
            chain=chain,
            chain_dir=chain_dir,
            framework=framework,
        )

    # ------------------------------------------------------------------
    # 6. Build const_index from all raw AST hits
    # ------------------------------------------------------------------
    # Tag hits with framework so const_index_builder can record it
    for hit in all_const_hits:
        hit.setdefault("framework", framework)
    const_index = build_const_index(all_const_hits)
    save_const_index(const_index, chain_dir)

    # ------------------------------------------------------------------
    # 7. Merge, deduplicate symbols
    # ------------------------------------------------------------------
    output_path = chain_dir / "docs" / f"{chain}_symbols.jsonl"
    total = merge_symbols(
        symbols_a=symbols_a,
        symbols_b=symbols_b,
        output_path=output_path,
    )
    merged_symbols: list[dict] = []
    with output_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                merged_symbols.append(json.loads(line))

    # ------------------------------------------------------------------
    # 8. Docs enricher — score-based claim linking
    # ------------------------------------------------------------------
    print(f"[pipeline] Running docs_enricher on {len(merged_symbols)} symbols ...")
    enriched_symbols = enrich_with_claims(merged_symbols, rules)
    output_path_enriched = chain_dir / "docs" / f"{chain}_symbols.jsonl"
    output_path_enriched.parent.mkdir(parents=True, exist_ok=True)
    with output_path_enriched.open("w", encoding="utf-8") as fh:
        for sym in enriched_symbols:
            fh.write(json.dumps(sym, ensure_ascii=False) + "\n")
    linked = sum(1 for s in enriched_symbols if s.get("primary_claim_id"))
    print(f"[pipeline] Enriched: {linked}/{len(enriched_symbols)} symbols linked to a primary claim")

    if framework in {"cosmos_sdk", "substrate"}:
        try:
            file_graphs, symbol_contexts, structural_edges = build_structural_artifacts(
                symbols=enriched_symbols,
                repo_dir=repo_dir,
                framework=framework,
            )
            save_structural_artifacts(chain_dir, chain, file_graphs, symbol_contexts, structural_edges)
            print(
                f"[pipeline] Structural cache: file_graphs={len(file_graphs)} "
                f"symbol_contexts={len(symbol_contexts)} structural_edges={len(structural_edges)}"
            )
            try:
                from proof_unit_builder import build_proof_units, save_proof_units
                proof_units = build_proof_units(structural_edges)
                pu_path = save_proof_units(proof_units, chain_dir, chain)
                print(f"[pipeline] ProofUnits: {len(proof_units)} -> {pu_path}")
            except Exception as exc:
                print(f"[pipeline] WARNING: proof unit build failed ({exc})")
        except Exception as exc:
            print(f"[pipeline] WARNING: structural cache build failed ({exc})")

    # ------------------------------------------------------------------
    # 9. Synthesize code-origin claims + unified claims file
    # ------------------------------------------------------------------
    code_claims = synthesize_code_claims(enriched_symbols, blockchain_name=chain)
    code_claims_path = chain_dir / "docs" / f"{chain}_code_claims.jsonl"
    all_claims_path = chain_dir / "docs" / f"{chain}_all_claims.jsonl"
    write_jsonl(code_claims_path, code_claims)
    write_jsonl(all_claims_path, [*rules, *code_claims])

    print(f"\n[pipeline] Done. {total} symbols written to {output_path}")
    print(f"[pipeline] Code-origin claims: {len(code_claims)} -> {code_claims_path}")
    print(f"[pipeline] Unified claims: {len(rules) + len(code_claims)} -> {all_claims_path}")


def run_code_first_pipeline(
    chain: str,
    chain_dir: Path,
    repo_dir: Path,
    index_path: Path,
    framework: str,
) -> None:
    print("[pipeline] Taking code-first path")

    inventory_path = chain_dir / "docs" / f"{chain}_code_inventory.jsonl"
    symbols_path = chain_dir / "docs" / f"{chain}_symbols.jsonl"
    code_claims_path = chain_dir / "docs" / f"{chain}_code_claims.jsonl"
    linked_claims_path = chain_dir / "docs" / f"{chain}_linked_claims.jsonl"
    docs_only_claims_path = chain_dir / "docs" / f"{chain}_docs_only_claims.jsonl"
    code_only_claims_path = chain_dir / "docs" / f"{chain}_code_only_claims.jsonl"
    all_claims_path = chain_dir / "docs" / f"{chain}_all_claims.jsonl"

    if framework in {"cosmos_sdk", "substrate"}:
        inventory, all_hits = extract_code_inventory(
            repo_dir=repo_dir,
            framework=framework,
            module2_dir=MODULE2_DIR,
        )
    else:
        inventory = extract_path_b(
            mechanisms=[],
            repo_dir=repo_dir,
            index_path=index_path,
            chain=chain,
            chain_dir=chain_dir,
            framework=framework,
        )
        all_hits = []

    for hit in all_hits:
        hit.setdefault("framework", framework)
    const_index = build_const_index(all_hits)
    save_const_index(const_index, chain_dir)

    save_code_inventory(inventory_path, inventory)
    save_code_inventory(symbols_path, inventory)

    code_claims = build_code_claims(inventory, blockchain_name=chain)
    save_code_claims(code_claims_path, code_claims)
    save_code_claims(code_only_claims_path, code_claims)

    docs_path = chain_dir / "docs" / f"{chain}_claims.jsonl"
    linked_doc_claims: list[dict] = []
    docs_only_claims: list[dict] = []
    linked_inventory = inventory
    doc_claims: list[dict] = []

    if docs_path.exists():
        doc_claims = load_rules(chain_dir, chain)
        linked_inventory, linked_doc_claims, docs_only_claims = link_doc_claims_to_code(
            code_symbols=inventory,
            doc_claims=doc_claims,
        )
        save_code_inventory(symbols_path, linked_inventory)
        save_jsonl(linked_claims_path, linked_doc_claims)
        save_jsonl(docs_only_claims_path, docs_only_claims)
    else:
        print("[pipeline] No Module 1 claims found; skipping doc-code linking")

    if framework in {"cosmos_sdk", "substrate"}:
        try:
            structural_source = linked_inventory if linked_inventory else inventory
            file_graphs, symbol_contexts, structural_edges = build_structural_artifacts(
                symbols=structural_source,
                repo_dir=repo_dir,
                framework=framework,
            )
            save_structural_artifacts(chain_dir, chain, file_graphs, symbol_contexts, structural_edges)
            print(
                f"[pipeline] Structural cache: file_graphs={len(file_graphs)} "
                f"symbol_contexts={len(symbol_contexts)} structural_edges={len(structural_edges)}"
            )
            try:
                from proof_unit_builder import build_proof_units, save_proof_units
                proof_units = build_proof_units(structural_edges)
                pu_path = save_proof_units(proof_units, chain_dir, chain)
                print(f"[pipeline] ProofUnits: {len(proof_units)} -> {pu_path}")
            except Exception as exc:
                print(f"[pipeline] WARNING: proof unit build failed ({exc})")
        except Exception as exc:
            print(f"[pipeline] WARNING: structural cache build failed ({exc})")

    save_jsonl(all_claims_path, [*linked_doc_claims, *docs_only_claims, *code_claims])

    print(f"\n[pipeline] Code inventory: {len(inventory)} -> {inventory_path}")
    print(f"[pipeline] Code claims: {len(code_claims)} -> {code_claims_path}")
    if doc_claims:
        print(f"[pipeline] Linked doc claims: {len(linked_doc_claims)} -> {linked_claims_path}")
        print(f"[pipeline] Docs-only claims: {len(docs_only_claims)} -> {docs_only_claims_path}")
    print(f"[pipeline] Unified claims: {len(linked_doc_claims) + len(docs_only_claims) + len(code_claims)} -> {all_claims_path}")


def main() -> None:
    args = parse_args()
    run_pipeline(
        github_url=args.github_url,
        chain=args.blockchain_name,
        skip_clone=args.no_clone,
        code_first=args.code_first,
    )


if __name__ == "__main__":
    main()
