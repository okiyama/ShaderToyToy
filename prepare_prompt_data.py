#!/usr/bin/env python3
"""Generate prompt training pairs via Gemini Flash for fine-tuning.

Produces two types of training data:
  A) Enrichment pairs: simple prompt → rich prompt
  B) Random generation: "Generate a creative shader prompt." → novel prompt

Sources:
  - TECHNIQUE_CATEGORIES from curate_training.py (~170 prompts)
  - High-vibes approved prompts from training/batches/*/batch.json
  - Gemini Flash generates degraded versions (for enrichment) and novel prompts

Usage:
  python prepare_prompt_data.py                    # Generate all prompt training data
  python prepare_prompt_data.py --dry-run          # Show what would be generated
  python prepare_prompt_data.py --enrich-only      # Only enrichment pairs
  python prepare_prompt_data.py --random-only      # Only random generation examples
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv()

PROJECT_DIR = Path(__file__).parent
TRAINING_DIR = PROJECT_DIR / "training"
BATCHES_DIR = TRAINING_DIR / "batches"
DATA_DIR = TRAINING_DIR / "data"
PROMPT_SYSTEM_PROMPT_PATH = PROJECT_DIR / "prompt_system_prompt.txt"


def get_client():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_PAID_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not set.")
        sys.exit(1)
    return genai.Client(api_key=api_key)


def load_prompt_system_prompt() -> str:
    return PROMPT_SYSTEM_PROMPT_PATH.read_text()


def collect_rich_prompts() -> list[str]:
    """Collect rich prompts from TECHNIQUE_CATEGORIES and high-vibes approved shaders."""
    from curate_training import TECHNIQUE_CATEGORIES

    prompts = []

    # All prompts from technique categories
    for category_prompts in TECHNIQUE_CATEGORIES.values():
        prompts.extend(category_prompts)

    # High-vibes prompts from batch history
    if BATCHES_DIR.exists():
        for batch_dir in sorted(BATCHES_DIR.iterdir()):
            meta_path = batch_dir / "batch.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text())
            for entry in meta.get("shaders", []):
                vibes = entry.get("vibes")
                if vibes and vibes >= 4 and entry.get("status") == "approved":
                    prompt = entry.get("prompt", "")
                    if prompt and prompt not in prompts:
                        prompts.append(prompt)

    return prompts


def generate_degraded_prompts(client, rich_prompt: str, count: int = 3) -> list[str]:
    """Use Gemini to generate simplified/degraded versions of a rich prompt."""
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=(
                f"Take this rich shader prompt and create {count} simpler, "
                f"more generic versions that a user might actually type. "
                f"Each should be 2-6 words, losing specificity but keeping the core idea.\n\n"
                f"Rich prompt: \"{rich_prompt}\"\n\n"
                f"Return ONLY the simplified prompts, one per line, no numbering or bullets."
            ),
            config=genai.types.GenerateContentConfig(
                temperature=0.8,
                max_output_tokens=256,
                thinking_config=genai.types.ThinkingConfig(thinking_budget=0),
            ),
        )
        if response.text:
            lines = [l.strip().strip('"').strip("'").strip('-').strip()
                     for l in response.text.strip().split('\n')
                     if l.strip() and len(l.strip()) > 2]
            return lines[:count]
    except Exception as e:
        print(f"    Error generating degraded prompts: {e}")
    return []


def generate_novel_prompts(client, seed_prompts: list[str], count: int = 20) -> list[str]:
    """Use Gemini to generate novel creative shader prompts inspired by seeds."""
    seeds = random.sample(seed_prompts, min(5, len(seed_prompts)))
    seed_text = "\n".join(f"- {s}" for s in seeds)

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=(
                f"Generate {count} creative, original prompts for AI-generated Shadertoy GLSL shaders. "
                f"Each should be vivid and evocative, 10-30 words, describing abstract generative art.\n\n"
                f"Here are some examples of the style and quality level:\n{seed_text}\n\n"
                f"Generate {count} NEW prompts that are equally creative but completely different. "
                f"Explore unexpected combinations, synesthetic imagery, and unusual metaphors.\n\n"
                f"Return ONLY the prompts, one per line, no numbering or bullets."
            ),
            config=genai.types.GenerateContentConfig(
                temperature=0.9,
                max_output_tokens=2048,
                thinking_config=genai.types.ThinkingConfig(thinking_budget=0),
            ),
        )
        if response.text:
            lines = [l.strip().strip('"').strip("'").strip('-').strip()
                     for l in response.text.strip().split('\n')
                     if l.strip() and len(l.strip()) > 5]
            return lines[:count]
    except Exception as e:
        print(f"    Error generating novel prompts: {e}")
    return []


def format_enrichment_example(system_prompt: str, simple: str, rich: str) -> dict:
    """Format an enrichment training example."""
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Enrich this prompt: {simple}"},
            {"role": "assistant", "content": rich},
        ]
    }


def format_random_example(system_prompt: str, prompt: str) -> dict:
    """Format a random generation training example."""
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Generate a creative shader prompt."},
            {"role": "assistant", "content": prompt},
        ]
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate prompt training data via Gemini Flash"
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be generated without calling API")
    parser.add_argument("--enrich-only", action="store_true",
                        help="Only generate enrichment pairs")
    parser.add_argument("--random-only", action="store_true",
                        help="Only generate random prompt examples")
    parser.add_argument("--enrich-count", type=int, default=3,
                        help="Degraded versions per rich prompt (default: 3)")
    parser.add_argument("--random-batches", type=int, default=15,
                        help="Number of random prompt batches (default: 15)")
    parser.add_argument("--random-per-batch", type=int, default=20,
                        help="Prompts per random batch (default: 20)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--val-split", type=float, default=0.1,
                        help="Validation split ratio (default: 0.1)")
    args = parser.parse_args()

    random.seed(args.seed)
    system_prompt = load_prompt_system_prompt()
    rich_prompts = collect_rich_prompts()

    print(f"Collected {len(rich_prompts)} rich prompts")
    print(f"  - TECHNIQUE_CATEGORIES: ~170")
    print(f"  - High-vibes from batches: {max(0, len(rich_prompts) - 170)}")

    if args.dry_run:
        do_enrich = not args.random_only
        do_random = not args.enrich_only
        if do_enrich:
            est_pairs = len(rich_prompts) * args.enrich_count
            print(f"\nEnrichment: ~{est_pairs} pairs from {len(rich_prompts)} prompts "
                  f"x {args.enrich_count} degraded each")
        if do_random:
            est_random = args.random_batches * args.random_per_batch
            print(f"Random: ~{est_random} prompts from {args.random_batches} batches "
                  f"x {args.random_per_batch} per batch")
        print("\nEstimated cost: ~$0.50-$1.00 via Gemini Flash")
        return

    client = get_client()
    examples = []

    # Source A: Enrichment pairs
    if not args.random_only:
        print(f"\n=== Generating enrichment pairs ===")
        enrich_count = 0
        for i, rich in enumerate(rich_prompts):
            print(f"  [{i+1}/{len(rich_prompts)}] {rich[:60]}...")
            degraded = generate_degraded_prompts(client, rich, args.enrich_count)
            for simple in degraded:
                examples.append(format_enrichment_example(system_prompt, simple, rich))
                enrich_count += 1

            # Rate limit
            if (i + 1) % 10 == 0:
                time.sleep(1)

        print(f"  Generated {enrich_count} enrichment pairs")

    # Source B: Random prompt generation
    if not args.enrich_only:
        print(f"\n=== Generating random prompt examples ===")
        random_count = 0
        for batch_i in range(args.random_batches):
            print(f"  Batch [{batch_i+1}/{args.random_batches}]...")
            novel = generate_novel_prompts(client, rich_prompts, args.random_per_batch)
            for prompt in novel:
                examples.append(format_random_example(system_prompt, prompt))
                random_count += 1

            # Rate limit
            time.sleep(1)

        print(f"  Generated {random_count} random prompt examples")

    if not examples:
        print("\nNo examples generated.")
        sys.exit(1)

    # Shuffle and split
    random.shuffle(examples)
    val_size = max(1, int(len(examples) * args.val_split))
    val_examples = examples[:val_size]
    train_examples = examples[val_size:]

    # Write output
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_path = DATA_DIR / "prompt_train.jsonl"
    val_path = DATA_DIR / "prompt_val.jsonl"

    def write_jsonl(path, data):
        with open(path, "w") as f:
            for ex in data:
                f.write(json.dumps(ex) + "\n")

    write_jsonl(train_path, train_examples)
    write_jsonl(val_path, val_examples)

    print(f"\n=== Output ===")
    print(f"Train: {train_path} ({len(train_examples)} examples)")
    print(f"Val:   {val_path} ({len(val_examples)} examples)")
    print(f"Total: {len(examples)} examples")

    # Show breakdown
    enrich = sum(1 for e in examples
                 if "Enrich this prompt:" in e["messages"][1]["content"])
    random_gen = len(examples) - enrich
    print(f"\nBreakdown:")
    print(f"  Enrichment pairs: {enrich}")
    print(f"  Random generation: {random_gen}")


if __name__ == "__main__":
    main()
