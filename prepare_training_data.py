#!/usr/bin/env python3
"""Package approved shaders into training data JSONL format.

Reads approved shaders from training/approved/, existing output shaders,
and optionally curated reference shaders. Outputs ChatML-formatted JSONL
files for fine-tuning.

Usage:
  python prepare_training_data.py                  # Package all approved + output shaders
  python prepare_training_data.py --include-curated  # Also include curated reference shaders
  python prepare_training_data.py --include-prompts  # Merge prompt training data into combined JSONL
  python prepare_training_data.py --val-split 0.15   # 15% validation split
  python prepare_training_data.py --stats             # Show dataset statistics
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
TRAINING_DIR = PROJECT_DIR / "training"
APPROVED_DIR = TRAINING_DIR / "approved"
OUTPUT_DIR = PROJECT_DIR / "output"
CURATED_DIR = PROJECT_DIR / "curated"
SYSTEM_PROMPT_PATH = PROJECT_DIR / "system_prompt.txt"

DATA_DIR = TRAINING_DIR / "data"


def load_system_prompt() -> str:
    return SYSTEM_PROMPT_PATH.read_text()


def collect_approved_shaders() -> list[dict]:
    """Collect approved shaders with their prompts from training/approved/."""
    pairs = []
    if not APPROVED_DIR.exists():
        return pairs

    for meta_file in sorted(APPROVED_DIR.glob("*.json")):
        glsl_file = meta_file.with_suffix(".glsl")
        if not glsl_file.exists():
            continue

        meta = json.loads(meta_file.read_text())
        code = glsl_file.read_text().strip()

        if not code or "mainImage" not in code:
            print(f"  Skipping {glsl_file.name}: no mainImage found")
            continue

        pairs.append({
            "prompt": meta["prompt"],
            "code": code,
            "source": "approved",
            "category": meta.get("category", "unknown"),
        })

    return pairs


def collect_output_shaders() -> list[dict]:
    """Collect existing generated shaders from output/ with inferred prompts."""
    pairs = []
    if not OUTPUT_DIR.exists():
        return pairs

    # Map filenames to reasonable prompts
    name_to_prompt = {
        "01_painterly": "ambient generative art with painterly aesthetic",
        "02_rain": "rain falling on a window at night",
        "03_cyberpunk": "neon cyberpunk cityscape with glowing signs",
        "04_cosmic": "cosmic nebula with swirling dust and stars",
        "05_creature": "ethereal creature beyond comprehension",
        "aurora": "aurora borealis rippling across arctic sky",
        "hypno_caustics": "tidal pools of liquid light under a microscope",
        "hypno_embers": "floating embers rising from dying campfire",
        "hypno_ink": "ink dissolving in water creating organic patterns",
        "hypno_moire": "hypnotic moire interference patterns",
        "hypno_sand": "wind-sculpted sand dunes shifting slowly",
        "jellyfish": "bioluminescent jellyfish drifting in dark ocean",
        "lava": "flowing lava rivers through volcanic landscape",
    }

    for glsl_file in sorted(OUTPUT_DIR.glob("*.glsl")):
        code = glsl_file.read_text().strip()
        if not code or "mainImage" not in code:
            continue

        stem = glsl_file.stem
        prompt = name_to_prompt.get(stem)

        if not prompt:
            # Try to infer from filename
            prompt = stem.replace("_", " ").replace("-", " ").strip()
            if len(prompt) < 3:
                continue

        pairs.append({
            "prompt": prompt,
            "code": code,
            "source": "output",
            "category": "existing",
        })

    return pairs


def collect_curated_shaders() -> list[dict]:
    """Collect curated reference shaders with LLM-generated prompts.

    Uses the analysis_cache.json descriptions as prompts.
    """
    pairs = []
    analysis_path = CURATED_DIR / "analysis_cache.json"
    cleaned_path = CURATED_DIR / "cleaned_cache.json"
    selection_path = CURATED_DIR / "selection.json"

    if not all(p.exists() for p in [analysis_path, cleaned_path, selection_path]):
        print("  Curated data not found (need analysis_cache.json, cleaned_cache.json, selection.json)")
        return pairs

    analysis = json.loads(analysis_path.read_text())
    cleaned = json.loads(cleaned_path.read_text())
    selection = json.loads(selection_path.read_text())

    for shader_name in selection:
        if shader_name not in analysis or shader_name not in cleaned:
            continue

        info = analysis[shader_name]
        code = cleaned[shader_name].strip()

        if not code or "mainImage" not in code:
            continue

        # Use the description as the prompt
        prompt = info.get("description", "")
        if not prompt or len(prompt) < 10:
            continue

        pairs.append({
            "prompt": prompt,
            "code": code,
            "source": "curated",
            "category": info.get("style", "unknown"),
        })

    return pairs


def format_chatml(system_prompt: str, prompt: str, code: str) -> dict:
    """Format a single training example in ChatML format."""
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Create a shader for: {prompt}"},
            {"role": "assistant", "content": f"```glsl\n{code}\n```"},
        ]
    }


def write_jsonl(path: Path, examples: list[dict]):
    """Write examples to a JSONL file."""
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")


def show_stats(pairs: list[dict]):
    """Show dataset statistics."""
    print(f"\n=== Training Data Statistics ===")
    print(f"Total examples: {len(pairs)}")

    # By source
    sources = {}
    for p in pairs:
        sources[p["source"]] = sources.get(p["source"], 0) + 1
    print(f"\nBy source:")
    for src, count in sorted(sources.items()):
        print(f"  {src}: {count}")

    # By category
    categories = {}
    for p in pairs:
        categories[p["category"]] = categories.get(p["category"], 0) + 1
    print(f"\nBy category:")
    for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {count}")

    # Code stats
    line_counts = [len(p["code"].splitlines()) for p in pairs]
    if line_counts:
        print(f"\nShader lines: min={min(line_counts)}, max={max(line_counts)}, "
              f"avg={sum(line_counts)/len(line_counts):.0f}")

    prompt_lens = [len(p["prompt"]) for p in pairs]
    if prompt_lens:
        print(f"Prompt chars: min={min(prompt_lens)}, max={max(prompt_lens)}, "
              f"avg={sum(prompt_lens)/len(prompt_lens):.0f}")


def main():
    parser = argparse.ArgumentParser(
        description="Package training data into JSONL format"
    )
    parser.add_argument("--include-curated", action="store_true",
                        help="Include curated reference shaders")
    parser.add_argument("--include-prompts", action="store_true",
                        help="Merge prompt training data (prompt_train/val.jsonl) into combined output")
    parser.add_argument("--val-split", type=float, default=0.1,
                        help="Validation split ratio (default: 0.1)")
    parser.add_argument("--stats", action="store_true",
                        help="Show dataset statistics only")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for train/val split")
    args = parser.parse_args()

    print("Collecting training data...")

    # Collect from all sources
    approved = collect_approved_shaders()
    print(f"  Approved shaders: {len(approved)}")

    output = collect_output_shaders()
    print(f"  Output shaders: {len(output)}")

    curated = []
    if args.include_curated:
        curated = collect_curated_shaders()
        print(f"  Curated shaders: {len(curated)}")

    all_pairs = approved + output + curated

    if not all_pairs:
        print("\nNo training data found. Run curate_training.py to generate and approve shaders.")
        sys.exit(1)

    if args.stats:
        show_stats(all_pairs)
        return

    show_stats(all_pairs)

    # Format into ChatML
    system_prompt = load_system_prompt()
    examples = [format_chatml(system_prompt, p["prompt"], p["code"]) for p in all_pairs]

    # Shuffle and split
    random.seed(args.seed)
    random.shuffle(examples)

    val_size = max(1, int(len(examples) * args.val_split))
    val_examples = examples[:val_size]
    train_examples = examples[val_size:]

    # Write output
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "val.jsonl"
    all_path = DATA_DIR / "all.jsonl"

    write_jsonl(train_path, train_examples)
    write_jsonl(val_path, val_examples)
    write_jsonl(all_path, examples)

    print(f"\n=== Output ===")
    print(f"Train: {train_path} ({len(train_examples)} examples)")
    print(f"Val:   {val_path} ({len(val_examples)} examples)")
    print(f"All:   {all_path} ({len(examples)} examples)")

    # Merge prompt training data if requested
    if args.include_prompts:
        merge_prompt_data(train_path, val_path)


def merge_prompt_data(shader_train_path: Path, shader_val_path: Path):
    """Merge prompt training data with shader training data into combined files."""
    prompt_train_path = DATA_DIR / "prompt_train.jsonl"
    prompt_val_path = DATA_DIR / "prompt_val.jsonl"

    if not prompt_train_path.exists():
        print("\nNo prompt training data found. Run prepare_prompt_data.py first.")
        return

    def read_jsonl(path):
        examples = []
        if path.exists():
            with open(path) as f:
                for line in f:
                    if line.strip():
                        examples.append(json.loads(line))
        return examples

    shader_train = read_jsonl(shader_train_path)
    shader_val = read_jsonl(shader_val_path)
    prompt_train = read_jsonl(prompt_train_path)
    prompt_val = read_jsonl(prompt_val_path)

    # Interleave shader and prompt examples
    combined_train = shader_train + prompt_train
    combined_val = shader_val + prompt_val
    random.shuffle(combined_train)
    random.shuffle(combined_val)

    combined_train_path = DATA_DIR / "combined_train.jsonl"
    combined_val_path = DATA_DIR / "combined_val.jsonl"

    write_jsonl(combined_train_path, combined_train)
    write_jsonl(combined_val_path, combined_val)

    print(f"\n=== Combined Output (shader + prompt) ===")
    print(f"Train: {combined_train_path} ({len(combined_train)} = "
          f"{len(shader_train)} shader + {len(prompt_train)} prompt)")
    print(f"Val:   {combined_val_path} ({len(combined_val)} = "
          f"{len(shader_val)} shader + {len(prompt_val)} prompt)")


if __name__ == "__main__":
    main()
