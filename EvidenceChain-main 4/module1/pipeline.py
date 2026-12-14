# pipeline.py - Module 1 single entry point
#
# Blockchain-agnostic pipeline: accepts any PoS blockchain documentation URL,
# BFS-crawls related pages, runs DeBERTa filtering, then LLaMA extraction,
# and saves results under workspace/{blockchain_name}/.
#
# Workspace layout created per run:
#   workspace/{chain_name}/
#     docs/    <- classification outputs + mechanisms outputs
#     cache/   <- raw chunk cache + mapping cache
#     repos/   <- Module 2: cloned source code repositories
#     indices/ <- Module 2: file index JSONL per repo
#
# =============================================================================
# HOW TO RUN
# =============================================================================
#
# Prerequisites:
#   1. Start Ollama on Google Colab (open ollama_connect.ipynb, run the cell,
#      copy the OLLAMA_URL from the output).
#   2. Optionally, have local Ollama running for automatic fallback:
#        ollama serve   (default: http://localhost:11434)
#
# Basic usage:
#   python -m module1.pipeline \
#       --url              https://wiki.polkadot.network/docs/learn-staking \
#       --ollama-url       https://xxxx-xxxx.trycloudflare.com \
#       --blockchain-name  polkadot
#
# All flags:
#   --url              (required) Seed URL — BFS crawl starts here.
#   --ollama-url       (required) Primary Ollama URL (Colab tunnel or local).
#                      "/api/generate" is appended automatically if missing.
#   --blockchain-name  (required) Chain name used as workspace subdir and file
#                      prefix (e.g. polkadot, cosmos, near).
#   --local-ollama-url (optional) Fallback Ollama URL tried automatically if
#                      the primary URL fails mid-run (Colab disconnects, etc.).
#                      Default: http://localhost:11434/api/generate
#   --model-dir        (optional) Path to the DeBERTa classifier directory.
#                      Default: module1/my_blockchain_classifier/
#   --max-pages N      (optional) Hard cap on how many pages BFS will visit.
#                      Default: 30.  Increase for large doc sites; decrease for
#                      quick test runs (--max-pages 5 is good for smoke tests).
#   --max-depth N      (optional) BFS depth limit from the seed URL.
#                      Default: 3.  depth=1 → seed page only.
#                      depth=2 → seed + direct links.
#                      depth=3 → one more hop (recommended for most wikis).
#                      Going beyond 3 usually picks up unrelated pages.
#   --no-cache         (optional) Re-crawl from scratch, ignoring all cached
#                      chunks and prior classification results.
#
# Examples:
#   # Standard run (Colab GPU, 30 pages, depth 3)
#   python -m module1.pipeline \
#       --url https://wiki.polkadot.network/docs/learn-staking \
#       --ollama-url https://xxxx-xxxx.trycloudflare.com \
#       --blockchain-name polkadot
#
#   # Quick smoke test (5 pages, depth 2, local Ollama only)
#   python -m module1.pipeline \
#       --url https://wiki.polkadot.network/docs/learn-staking \
#       --ollama-url http://localhost:11434 \
#       --blockchain-name polkadot_test \
#       --max-pages 5 --max-depth 2
#
#   # Full crawl with Colab + local fallback, no cache
#   python -m module1.pipeline \
#       --url https://wiki.polkadot.network/docs/learn-staking \
#       --ollama-url https://xxxx-xxxx.trycloudflare.com \
#       --local-ollama-url http://localhost:11434 \
#       --blockchain-name polkadot \
#       --max-pages 60 --max-depth 4 --no-cache
#
# Output files (workspace/{blockchain_name}/docs/):
#   {name}_chunk_classification.jsonl   <- DeBERTa chunk filter results
#   {name}_sentence_classification.jsonl <- DeBERTa sentence filter results
#   {name}_mechanisms.jsonl             <- one mechanism per line (streaming)
#   {name}_mechanisms.json              <- final array (rebuilt at end)
#   {name}_claims.jsonl                 <- Module 2 input
# =============================================================================

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = PROJECT_ROOT / "workspace"


def get_chain_dirs(blockchain_name: str) -> dict[str, Path]:
    """
    Return all workspace subdirectory paths for a given chain.
    Creates the directories on first access.
    """
    chain_dir = WORKSPACE_DIR / blockchain_name
    dirs = {
        "root": chain_dir,
        "docs": chain_dir / "docs",
        "cache": chain_dir / "cache",
        "repos": chain_dir / "repos",
        "indices": chain_dir / "indices",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def _read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    if not path.exists():
        return records

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def _reset_pipeline_outputs(paths: list[Path]) -> None:
    for path in paths:
        if path.exists():
            path.unlink()


def _load_or_create_chunk_classification(
    chunks: list[dict],
    output_path: Path,
    model_dir: Path,
    use_cache: bool,
) -> list[dict]:
    from module1.chunk_classifier import ChunkClassifier

    if use_cache and output_path.exists():
        print(f"[Step 2] Reusing chunk classification from {output_path}")
        return _read_jsonl(output_path)

    stage1_dir = model_dir / "stage1_chunk_classifier"
    chunk_clf = ChunkClassifier(model_dir=stage1_dir if stage1_dir.exists() else model_dir)
    filtered_chunks = chunk_clf.classify(chunks)

    if not filtered_chunks:
        print("[Step 2] No chunks passed the classifier. Falling back to all raw chunks.")
        filtered_chunks = [
            ChunkClassifier.build_record(chunk, confidence=0.0, label=1) for chunk in chunks
        ]

    _write_jsonl(output_path, filtered_chunks)
    print(f"[Step 2] Saved {len(filtered_chunks)} chunk classifications -> {output_path}")
    return filtered_chunks


def _load_or_create_sentence_classification(
    chunks: list[dict],
    output_path: Path,
    model_dir: Path,
    use_cache: bool,
) -> list[dict]:
    from module1.sentence_classifier import SentenceClassifier, split_sentences

    if use_cache and output_path.exists():
        print(f"[Step 3] Reusing sentence classification from {output_path}")
        return _read_jsonl(output_path)

    stage2_dir = model_dir / "stage2_sentence_classifier"
    sent_clf = SentenceClassifier(model_dir=stage2_dir if stage2_dir.exists() else model_dir)
    rule_sentences = sent_clf.classify(chunks)

    if not rule_sentences:
        print("[Step 3] No rule sentences found. Falling back to regex sentence splitting.")
        fallback_sentences: list[dict] = []
        for chunk in chunks:
            for sentence in split_sentences(chunk.get("chunk_text", "")):
                fallback_sentences.append(
                    SentenceClassifier.build_record(
                        chunk,
                        sentence_text=sentence,
                        confidence=float(chunk.get("chunk_confidence", 0.0)),
                        label=1,
                    )
                )
        rule_sentences = fallback_sentences

    _write_jsonl(output_path, rule_sentences)
    print(f"[Step 3] Saved {len(rule_sentences)} sentence classifications -> {output_path}")
    return rule_sentences


def run_pipeline(
    url: str,
    ollama_url: str,
    blockchain_name: str,
    model_dir: Path,
    use_cache: bool,
    max_pages: int = 30,
    max_depth: int = 3,
    local_ollama_url: str = "http://localhost:11434/api/generate",
) -> Path:
    from module1.fetcher import fetch_and_chunk
    from module1.mapper import map_sentences_from_file

    dirs = get_chain_dirs(blockchain_name)

    chunk_output_path = dirs["docs"] / f"{blockchain_name}_chunk_classification.jsonl"
    sentence_output_path = dirs["docs"] / f"{blockchain_name}_sentence_classification.jsonl"
    mechanisms_jsonl_path = dirs["docs"] / f"{blockchain_name}_mechanisms.jsonl"
    mechanisms_json_path = dirs["docs"] / f"{blockchain_name}_mechanisms.json"
    claims_jsonl_path = dirs["docs"] / f"{blockchain_name}_claims.jsonl"
    mapping_cache_path = dirs["cache"] / f"{blockchain_name}_mapping_cache.jsonl"

    print(f"\n{'=' * 60}")
    print(f"  Module 1 Pipeline: {blockchain_name}")
    print(f"  URL: {url}")
    print(f"  Ollama: {ollama_url}")
    print(f"  BFS: max_pages={max_pages}, max_depth={max_depth}")
    print(f"  Cache: {'enabled' if use_cache else 'disabled'}")
    print(f"  Workspace: {dirs['root']}")
    print(f"{'=' * 60}\n")

    if not use_cache:
        _reset_pipeline_outputs(
            [
                chunk_output_path,
                sentence_output_path,
                mechanisms_jsonl_path,
                mechanisms_json_path,
                claims_jsonl_path,
                mapping_cache_path,
            ]
        )

    print("[Step 1] BFS crawl + chunk extraction (fetcher.py)")
    fetch_cache_dir = dirs["cache"] if use_cache else None
    chunks = fetch_and_chunk(
        url=url,
        blockchain_name=blockchain_name,
        cache_dir=fetch_cache_dir,
        max_pages=max_pages,
        max_depth=max_depth,
    )

    if not chunks:
        print("[Step 1] No chunks extracted. Check the URL or try --no-cache.")
        return mechanisms_json_path

    print(f"[Step 1] {len(chunks)} raw chunks collected\n")

    print("[Step 2] Chunk classification (DeBERTa chunk classifier)")
    filtered_chunks = _load_or_create_chunk_classification(
        chunks=chunks,
        output_path=chunk_output_path,
        model_dir=model_dir,
        use_cache=use_cache,
    )

    if not filtered_chunks:
        print("[Step 2] No usable chunks found after fallback. Exiting.")
        return mechanisms_json_path

    print(f"[Step 2] {len(filtered_chunks)} chunks ready for sentence classification\n")

    print("[Step 3] Sentence classification (DeBERTa sentence classifier)")
    rule_sentences = _load_or_create_sentence_classification(
        chunks=filtered_chunks,
        output_path=sentence_output_path,
        model_dir=model_dir,
        use_cache=use_cache,
    )

    if not rule_sentences:
        print("[Step 3] No usable sentences found even after fallback. Exiting.")
        return mechanisms_json_path

    print(f"[Step 3] {len(rule_sentences)} rule sentences ready for mapping\n")

    print(f"[Step 4] LLaMA mapping from {sentence_output_path}")
    ollama_urls = [ollama_url, local_ollama_url] if local_ollama_url != ollama_url else [ollama_url]
    mechanisms = map_sentences_from_file(
        input_path=sentence_output_path,
        ollama_urls=ollama_urls,
        output_path=mechanisms_jsonl_path,
        cache_path=mapping_cache_path,
        blockchain_name=blockchain_name,
        final_output_path=mechanisms_json_path,
    )

    print(f"[Step 5] Claim synthesis -> {claims_jsonl_path}")
    from module1.claims import build_claims_from_mechanisms, write_claims_jsonl

    claims = build_claims_from_mechanisms(mechanisms, blockchain_name=blockchain_name)
    write_claims_jsonl(claims_jsonl_path, claims)

    print(f"\n{'=' * 60}")
    print(f"  [Done] {len(mechanisms)} mechanisms available")
    print(f"  Claims      -> {claims_jsonl_path}")
    print(f"  Chunks      -> {chunk_output_path}")
    print(f"  Sentences   -> {sentence_output_path}")
    print(f"  Cache       -> {mapping_cache_path}")
    print(f"  JSONL       -> {mechanisms_jsonl_path}")
    print(f"  JSON        -> {mechanisms_json_path}")
    print(f"{'=' * 60}\n")
    return mechanisms_json_path


def main():
    parser = argparse.ArgumentParser(description="Module 1: URL -> mechanisms JSON")
    parser.add_argument(
        "--url",
        required=True,
        help="Seed URL for BFS crawl (e.g. https://wiki.polkadot.network/docs/learn-staking)",
    )
    parser.add_argument(
        "--ollama-url",
        required=True,
        help="Ollama API URL (e.g. https://xxxx.trycloudflare.com or http://localhost:11434/api/generate)",
    )
    parser.add_argument(
        "--blockchain-name",
        required=True,
        help="Chain name - sets workspace subdir and file prefix (e.g. polkadot, cosmos)",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Path to DeBERTa model directory (default: module1/my_blockchain_classifier/)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable document caching - always re-crawl from URL",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=30,
        help="Maximum number of pages to BFS-crawl from the seed URL (default: 30)",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=3,
        help="Maximum BFS depth from the seed URL (default: 3)",
    )
    parser.add_argument(
        "--local-ollama-url",
        default="http://localhost:11434/api/generate",
        help="Local Ollama fallback URL used if the primary Ollama URL fails (default: http://localhost:11434/api/generate)",
    )
    args = parser.parse_args()

    ollama_url = args.ollama_url
    if not ollama_url.endswith("/api/generate"):
        ollama_url = ollama_url.rstrip("/") + "/api/generate"

    local_ollama_url = args.local_ollama_url
    if not local_ollama_url.endswith("/api/generate"):
        local_ollama_url = local_ollama_url.rstrip("/") + "/api/generate"

    module1_dir = Path(__file__).resolve().parent
    model_dir = Path(args.model_dir) if args.model_dir else module1_dir / "my_blockchain_classifier"

    run_pipeline(
        url=args.url,
        ollama_url=ollama_url,
        blockchain_name=args.blockchain_name,
        model_dir=model_dir,
        use_cache=not args.no_cache,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
        local_ollama_url=local_ollama_url,
    )


if __name__ == "__main__":
    main()
