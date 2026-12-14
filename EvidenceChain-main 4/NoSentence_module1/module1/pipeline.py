# pipeline.py — NoSentence branch
#
# Module 1 single entry point.
#
# Key changes from main branch:
#   - Sentence classifier REMOVED — chunks go directly to LLaMA
#   - Identifier extractor added — regex-based code identifier/value extraction
#   - LLaMA receives full chunks + extracted identifiers (not individual sentences)
#   - Dedup/merge post-processing normalizes and merges mechanism records
#
# Pipeline:
#   URL → fetcher.py (Docling)
#       → chunk_classifier.py (DeBERTa, threshold=0.35)
#       → mapper.py (LLaMA 3.1:8b, chunk-level + identifiers)
#       → dedup.py (normalize + merge + filter)
#       → workspace/{blockchain_name}/docs/{blockchain_name}_mechanisms.json
#
# Usage:
#   python module1/pipeline.py \
#     --url "<any blockchain doc URL>" \
#     --ollama-url "https://xxxx.trycloudflare.com" \
#     --blockchain-name "<chain_name>"

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = PROJECT_ROOT / "workspace"


def get_chain_dirs(blockchain_name: str) -> dict[str, Path]:
    """Return all workspace subdirectory paths for a given chain."""
    chain_dir = WORKSPACE_DIR / blockchain_name
    dirs = {
        "root":    chain_dir,
        "docs":    chain_dir / "docs",
        "cache":   chain_dir / "cache",
        "repos":   chain_dir / "repos",
        "indices": chain_dir / "indices",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def run_pipeline(
    url: str,
    ollama_url: str,
    blockchain_name: str,
    model_dir: Path,
    use_cache: bool,
) -> Path:
    from module1.fetcher import fetch_and_chunk
    from module1.chunk_classifier import ChunkClassifier
    from module1.mapper import map_chunks
    from module1.dedup import deduplicate_mechanisms

    dirs = get_chain_dirs(blockchain_name)
    output_path = dirs["docs"] / f"{blockchain_name}_mechanisms.json"
    output_jsonl = dirs["docs"] / f"{blockchain_name}_mechanisms.jsonl"

    print(f"\n{'='*60}")
    print(f"  Module 1 Pipeline (NoSentence): {blockchain_name}")
    print(f"  URL: {url}")
    print(f"  Ollama: {ollama_url}")
    print(f"  Workspace: {dirs['root']}")
    print(f"{'='*60}\n")

    # Step 1: Fetch document from URL and split into chunks via Docling
    print("[Step 1] Fetching document and splitting into chunks")
    cache_dir = dirs["cache"] if use_cache else None
    chunks = fetch_and_chunk(url, blockchain_name, cache_dir=cache_dir)

    # Step 2: Chunk-level DeBERTa filtering — keep only technical chunks
    print("\n[Step 2] Chunk classification (DeBERTa)")
    stage1_dir = model_dir / "stage1_chunk_classifier"
    chunk_clf = ChunkClassifier(model_dir=stage1_dir if stage1_dir.exists() else model_dir)
    filtered_chunks = chunk_clf.classify(chunks)

    if not filtered_chunks:
        print("No chunks passed the classifier. Exiting.")
        return output_path

    # Step 3: LLaMA extraction — map each chunk to mechanism JSON objects
    # Each chunk can produce MULTIPLE mechanisms
    # Identifier extractor runs inside mapper.map_chunk() per chunk
    print(f"\n[Step 3] LLaMA chunk-level extraction ({len(filtered_chunks)} chunks)")
    raw_mechanisms = map_chunks(
        chunks=filtered_chunks,
        ollama_url=ollama_url,
        output_path=output_jsonl,
        blockchain_name=blockchain_name,
    )

    if not raw_mechanisms:
        print("No mechanisms extracted. Exiting.")
        return output_path

    # Step 4: Dedup + merge — normalize names, merge duplicates, filter garbage
    print(f"\n[Step 4] Deduplication and merge")
    mechanisms = deduplicate_mechanisms(raw_mechanisms)

    # Step 5: Write final JSON array
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(mechanisms, f, ensure_ascii=False, indent=2)

    print(f"\n[Done] {len(mechanisms)} mechanisms saved (from {len(raw_mechanisms)} raw):")
    print(f"  JSON  -> {output_path}")
    print(f"  JSONL -> {output_jsonl} (raw, pre-dedup)")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Module 1: URL -> mechanisms JSON (NoSentence)")
    parser.add_argument("--url", required=True, help="Blockchain documentation URL")
    parser.add_argument(
        "--ollama-url", required=True,
        help="Ollama API URL (e.g. https://xxxx.trycloudflare.com)",
    )
    parser.add_argument("--blockchain-name", required=True, help="Chain name")
    parser.add_argument("--model-dir", default=None, help="Path to DeBERTa model directory")
    parser.add_argument("--no-cache", action="store_true", help="Disable document caching")
    args = parser.parse_args()

    ollama_url = args.ollama_url
    if not ollama_url.endswith("/api/generate"):
        ollama_url = ollama_url.rstrip("/") + "/api/generate"

    module1_dir = Path(__file__).resolve().parent
    model_dir = Path(args.model_dir) if args.model_dir else module1_dir / "my_blockchain_classifier"

    run_pipeline(
        url=args.url,
        ollama_url=ollama_url,
        blockchain_name=args.blockchain_name,
        model_dir=model_dir,
        use_cache=not args.no_cache,
    )


if __name__ == "__main__":
    main()
