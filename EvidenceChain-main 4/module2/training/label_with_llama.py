"""
label_with_llama.py — LLaMA 3.1:8b Candidate Labeler

Reads {chain}_candidates.jsonl produced by path_b_extractor.py and sends each
(rule_description, code_snippet) pair to LLaMA 3.1:8b for binary labeling.

Output: training_data/module2_training/{chain}_labeled_candidates.jsonl

Usage:
    python module2/training/label_with_llama.py \
        --candidates workspace/avalanche/indices/avalanche_candidates.jsonl \
        --ollama-url https://xxxx.trycloudflare.com \
        --blockchain-name avalanche
"""

import argparse
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent.parent
PROMPT_PATH = ROOT / "module2" / "prompts" / "label_candidate.txt"
TRAINING_DIR = ROOT / "training_data" / "module2_training"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLaMA labeler for Module 2 candidates")
    parser.add_argument("--candidates", required=True,
                        help="Path to {chain}_candidates.jsonl from path_b_extractor")
    parser.add_argument("--ollama-url", required=True,
                        help="Cloudflare tunnel URL from ollama_connect.ipynb")
    parser.add_argument("--blockchain-name", required=True,
                        help="Blockchain name prefix for output file")
    return parser.parse_args()


def normalize_url(url: str) -> str:
    """Ensure URL ends with /api/generate."""
    url = url.rstrip("/")
    if not url.endswith("/api/generate"):
        url += "/api/generate"
    return url


def load_prompt_template() -> str:
    if not PROMPT_PATH.exists():
        print(f"[ERROR] Prompt template not found: {PROMPT_PATH}")
        sys.exit(1)
    return PROMPT_PATH.read_text(encoding="utf-8")


def build_prompt(template: str, candidate: dict) -> str:
    """Fill the prompt template with candidate fields."""
    mech = candidate.get("rule_description", "")
    params = ", ".join(candidate.get("parameters", []))
    hints = ", ".join(candidate.get("related_code_hint", []))

    return template.format(
        rule_id=candidate.get("rule_id", ""),
        rule_description=mech,
        parameter_names=params,
        related_code_hints=hints,
        file=candidate.get("file", ""),
        line=candidate.get("line", ""),
        code_snippet=candidate.get("code_snippet", ""),
    )


def call_llama(prompt: str, ollama_url: str) -> dict | None:
    """Send prompt to LLaMA via Ollama API. Returns parsed JSON or None on failure."""
    try:
        response = requests.post(
            ollama_url,
            json={
                "model": "llama3.1:8b",
                "prompt": prompt,
                "stream": False,
                "format": "json",
            },
            timeout=300,
        )
        response.raise_for_status()
        raw = response.json().get("response", "")
        return json.loads(raw)
    except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
        print(f"[WARNING] LLaMA call failed: {e}")
        return None


def main() -> None:
    args = parse_args()
    ollama_url = normalize_url(args.ollama_url)
    chain = args.blockchain_name

    candidates_path = Path(args.candidates)
    if not candidates_path.exists():
        print(f"[ERROR] Candidates file not found: {candidates_path}")
        sys.exit(1)

    candidates = []
    with candidates_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    print(f"[label] Loaded {len(candidates)} candidates from {candidates_path}")

    template = load_prompt_template()
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    output_path = TRAINING_DIR / f"{chain}_labeled_candidates.jsonl"

    # Resume support — skip already-labeled candidates
    labeled_keys: set[tuple] = set()
    if output_path.exists():
        with output_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    labeled_keys.add((rec["rule_id"], rec["file"], rec["line"]))
        print(f"[label] Resuming — {len(labeled_keys)} already labeled")

    written = 0
    with output_path.open("a", encoding="utf-8") as out:
        for i, candidate in enumerate(candidates):
            key = (candidate.get("rule_id"), candidate.get("file"), candidate.get("line"))
            if key in labeled_keys:
                continue

            prompt = build_prompt(template, candidate)
            print(f"[label] [{i+1}/{len(candidates)}] {candidate.get('rule_id')} "
                  f"— {candidate.get('file', '')[:60]}")

            result = call_llama(prompt, ollama_url)

            if result is None:
                # Save as NEEDS_REVIEW so we can retry later
                label = -1
                confidence = 0.0
                reason = "llama_call_failed"
            else:
                label = int(result.get("label", -1))
                confidence = float(result.get("confidence", 0.0))
                reason = result.get("reason", "")

            record = {
                **candidate,
                "llama_label": label,
                "llama_confidence": confidence,
                "llama_reason": reason,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            written += 1

            # Brief pause to avoid hammering the tunnel
            time.sleep(0.2)

    print(f"\n[label] Done. {written} new records written to {output_path}")


if __name__ == "__main__":
    main()
