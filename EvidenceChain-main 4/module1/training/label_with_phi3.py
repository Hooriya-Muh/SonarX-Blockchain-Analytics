# label_with_phi3.py
# Auto-labels raw document chunks using phi3:mini via Ollama.
# Outputs two files under training_data/module1_training/:
#   {blockchain}_labeled_docs.jsonl   — all chunks with label 0 or 1
#   {blockchain}_filtered_chunks.jsonl — label=1 chunks only (ready for DeBERTa training)
#
# Restart-safe: if the labeled output file already exists, previously processed
# lines are counted and skipped automatically.
#
# Usage:
#   python module1/training/label_with_phi3.py \
#     --input <raw_chunks.jsonl> \
#     --ollama-url "https://xxxx.trycloudflare.com" \
#     --blockchain-name "polkadot"

import argparse
import json
import re
import time
from pathlib import Path

import requests

# Output directory is always training_data/module1_training/ at the project root
TRAINING_DATA_DIR = Path(__file__).resolve().parents[2] / "training_data" / "module1_training"


def label_chunks(input_path: Path, ollama_url: str, blockchain_name: str) -> None:
    TRAINING_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Output paths follow the {blockchain_name}_ naming convention
    labeled_path = TRAINING_DATA_DIR / f"{blockchain_name}_labeled_docs.jsonl"
    filtered_path = TRAINING_DATA_DIR / f"{blockchain_name}_filtered_chunks.jsonl"

    # Count already-completed lines to resume from where we left off
    processed_count = 0
    if labeled_path.exists():
        with open(labeled_path, "r", encoding="utf-8") as f:
            processed_count = sum(1 for _ in f)

    with open(input_path, "r", encoding="utf-8") as f:
        all_lines = f.readlines()

    total = len(all_lines)
    print(f"[{blockchain_name}] Labeling: {total} total, {processed_count} already done")

    # Open both output files in append mode to support restarts
    with open(labeled_path, "a", encoding="utf-8") as f_labeled, \
         open(filtered_path, "a", encoding="utf-8") as f_filtered:

        for idx, line in enumerate(all_lines):
            # Skip lines already processed in a previous run
            if idx < processed_count:
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[{idx+1}] JSON parse error: {e}")
                continue

            chunk_text = data.get("chunk_text", "")

            # Assign label=0 immediately for empty chunks — no LLM call needed
            if not chunk_text.strip():
                data["label"] = 0
                f_labeled.write(json.dumps(data, ensure_ascii=False) + "\n")
                f_labeled.flush()
                print(f"[{idx+1}/{total}] Empty chunk -> Label: 0")
                continue

            # Truncate to 1200 chars to keep phi3:mini fast and stable
            prompt = f"""Classify the text as technical implementation (1) or general description (0).

1 = Describes how the system works internally.
Examples: algorithms, runtime behavior, staking/slashing, consensus, hashing, address mapping, storage, modules/pallets, APIs, contract deployment.

0 = High-level explanation or ecosystem description.

Example:
Text: Validators are selected using a Proof-of-Stake election algorithm.
Answer: 1

Text:
{chunk_text[:1200]}

Answer:""".strip()

            payload = {
                "model": "phi3:mini",
                "prompt": prompt,
                "stream": False,
                # Single-token output — temperature=0 for deterministic classification
                "options": {"num_predict": 1, "temperature": 0, "top_k": 1, "top_p": 1},
            }

            try:
                start = time.time()
                resp = requests.post(ollama_url, json=payload, timeout=600)
                resp.raise_for_status()

                raw = (resp.json().get("response") or "").strip()
                # Extract the first 0 or 1 from the response (defensive parsing)
                m = re.search(r"[01]", raw)
                label = int(m.group(0)) if m else 0
                data["label"] = label

                # Always write to labeled_docs
                f_labeled.write(json.dumps(data, ensure_ascii=False) + "\n")
                f_labeled.flush()

                # Write label=1 chunks to filtered_chunks as well
                if label == 1:
                    f_filtered.write(json.dumps(data, ensure_ascii=False) + "\n")
                    f_filtered.flush()

                elapsed = time.time() - start
                snippet = chunk_text.replace("\n", " ")[:70]
                print(f"[{idx+1}/{total}] Label: {label} | {elapsed:.2f}s | {snippet}...")

            except requests.exceptions.Timeout:
                print(f"[{idx+1}] Timeout — retrying in 2s")
                time.sleep(2)
            except Exception as e:
                print(f"[{idx+1}] Error: {e}")
                time.sleep(2)

    print(f"\n[Done] labeled  -> {labeled_path}")
    print(f"       filtered -> {filtered_path}")


def main():
    parser = argparse.ArgumentParser(description="Auto-label doc chunks with phi3:mini")
    parser.add_argument("--input", required=True, help="Path to raw chunks JSONL file")
    parser.add_argument("--ollama-url", required=True, help="Ollama API URL (Colab tunnel or localhost)")
    parser.add_argument("--blockchain-name", required=True, help="Blockchain name (e.g. polkadot)")
    args = parser.parse_args()

    label_chunks(
        input_path=Path(args.input),
        ollama_url=args.ollama_url,
        blockchain_name=args.blockchain_name,
    )


if __name__ == "__main__":
    main()
