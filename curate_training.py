#!/usr/bin/env python3
"""Human-in-the-loop training data curation for shader generation.

Generates batches of shaders via Gemini Flash, renders them as a live HTML
preview page for review, and saves approved pairs to training/approved/.

Usage:
  python curate_training.py                     # Auto-suggest 10 diverse prompts
  python curate_training.py --prompts "lava" "ocean waves"  # Use specific prompts
  python curate_training.py --batch-size 5       # Generate 5 shaders per batch
  python curate_training.py --status              # Show curation progress
"""

import argparse
import json
import os
import random
import shutil
import sys
import time
import webbrowser
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv()

PROJECT_DIR = Path(__file__).parent
TRAINING_DIR = PROJECT_DIR / "training"
APPROVED_DIR = TRAINING_DIR / "approved"
BATCHES_DIR = TRAINING_DIR / "batches"
REVIEW_HTML = TRAINING_DIR / "review.html"
SYSTEM_PROMPT_PATH = PROJECT_DIR / "system_prompt.txt"

# Prompt categories — wide variety to cover the full space of user inputs.
# Focused on what shaders can actually do well (abstract, pattern-based, colorful)
# while avoiding overly literal prompts that just produce "colored smoke."
TECHNIQUE_CATEGORIES = {
    "fractals_mandalas": [
        "mandala slowly rotating and pulsing with sacred geometry",
        "infinite fractal zoom into Mandelbrot set",
        "recursive Sierpinski triangle dissolving into color",
        "fractal tree branching with golden ratio spirals",
        "Celtic knot pattern endlessly weaving",
        "kaleidoscope of rotating fractal flowers",
        "Julia set morphing through parameter space",
        "sacred geometry seed of life radiating light",
        "Penrose tiling shifting between symmetries",
        "fractal coral growing and branching infinitely",
    ],
    "geometric_patterns": [
        "honeycomb lattice dissolving at edges",
        "kaleidoscopic stained glass window",
        "voronoi cells like cracked dried earth",
        "spirograph patterns drawn in light",
        "Islamic geometric tile pattern evolving",
        "op art black and white illusion pulsing",
        "rotating hexagonal grid with color waves",
        "concentric rings rippling with phase offsets",
        "triangular tessellation with shifting hues",
        "dotted halftone pattern morphing into waves",
    ],
    "cosmic_space": [
        "spiral galaxy formation in deep space",
        "supernova explosion sending shockwaves",
        "nebula nursery birthing new stars",
        "wormhole tunnel through spacetime",
        "solar flare erupting from the sun surface",
        "cosmic microwave background radiation visualized",
        "pulsar beam sweeping through interstellar dust",
        "event horizon distortion around a black hole",
        "interstellar gas cloud collapsing into stars",
        "aurora on an alien planet with two suns",
    ],
    "fluid_dynamics": [
        "ink dissolving in water creating organic tendrils",
        "psychedelic oil slick on wet pavement",
        "tidal pools of liquid light under microscope",
        "lava lamp blobs merging and splitting",
        "mercury droplets coalescing on a surface",
        "cream swirling into coffee shot from above",
        "paint marbling in a water bath",
        "two colored fluids mixing in zero gravity",
        "kelvin-helmholtz cloud instability rolling waves",
        "smoke ring vortex in slow motion",
    ],
    "organic_biological": [
        "neurons firing in a brain network",
        "butterfly wing scales under electron microscope",
        "heartbeat visualized as expanding rings of color",
        "cell division mitosis in real time",
        "bacterial colony growing in a petri dish",
        "vascular system branching and pulsing",
        "bioluminescent plankton trail in dark water",
        "pollen grain surface texture magnified",
        "coral polyps extending and retracting",
        "slime mold network solving a maze",
    ],
    "music_synesthesia": [
        "synesthesia colors from a cello suite",
        "bass drop visualized as rippling shockwave",
        "jazz improvisation as swirling paint",
        "ambient music as slowly breathing fog",
        "drum solo as exploding particles",
        "vinyl record grooves spinning into color",
        "piano keys sending cascading waves of light",
        "choir harmonics as overlapping golden halos",
        "electronic beat as pulsing neon grid",
        "didgeridoo drone as deep earth vibration",
    ],
    "emotions_abstract": [
        "anxiety as tangled vibrating threads",
        "serenity as slow ripples in still water",
        "joy as rising golden bubbles of light",
        "rage as cracking molten earth",
        "nostalgia as fading polaroid colors",
        "wonder as expanding prismatic light",
        "love as two spirals intertwining",
        "curiosity as branching paths of light",
        "grief as slowly dissolving particles",
        "euphoria as iridescent waves cascading upward",
    ],
    "materials_textures": [
        "marble veins flowing through polished stone",
        "frosted glass with ice crystal patterns",
        "oil paint thick impasto strokes drying",
        "wood grain swirling around a knot",
        "soap bubble surface tension rainbow",
        "oxidized copper patina evolving",
        "molten glass being blown into shape",
        "ceramic glaze crawling and crackling",
        "woven silk threads catching light",
        "geological strata layers shifting over time",
    ],
    "retro_digital": [
        "VHS tracking glitch distortion",
        "CRT monitor scanlines with phosphor glow",
        "retrowave sunset grid vanishing point",
        "matrix code rain in green phosphor",
        "oscilloscope trace drawing Lissajous figures",
        "corrupted JPEG artifact patterns",
        "old film projector light flicker and dust",
        "wireframe 3D rotating object from the 80s",
        "demoscene plasma effect with scrolling text",
        "Game Boy screen with dithered gradients",
    ],
    "psychedelic": [
        "acid trip color tunnels spiraling inward",
        "tie-dye pattern flowing and morphing",
        "moiré interference pattern shifting",
        "neon blacklight poster come to life",
        "peacock feather eye pattern zooming",
        "morphing Rorschach inkblot test",
        "double exposure photograph dissolving",
        "liquid crystal display under polarized light",
        "reaction-diffusion Turing patterns evolving",
        "agate slice cross-section with banded colors",
    ],
    "fire_plasma": [
        "campfire embers floating into starry sky",
        "candle flame dancing in slow motion",
        "electrical arc between two tesla coils",
        "ball lightning floating through a room",
        "magma chamber roiling beneath the surface",
        "plasma globe tendrils reaching for a finger",
        "welding sparks cascading in slow motion",
        "forge heat glow on red-hot metal",
        "St Elmo's fire dancing on ship masts",
        "thermite reaction white-hot waterfall",
    ],
    "weather_atmosphere": [
        "snowflake crystal growing in real time",
        "rainbow forming in waterfall mist",
        "frost creeping across a window pane",
        "cloud formation timelapse from below",
        "sun dogs and ice halos in arctic sky",
        "heat shimmer rising from summer asphalt",
        "fog bank rolling over coastal hills",
        "lightning bolt branching in slow motion",
        "rain streaking down a window at night",
        "dust devil spinning in desert light",
    ],
    "light_optics": [
        "prismatic light through a crystal",
        "eclipse corona streaming from dark circle",
        "caustic light patterns on a pool floor",
        "lens flare and bokeh circles at night",
        "holographic foil shifting colors with angle",
        "laser beam hitting a disco ball",
        "light diffraction through a feather edge",
        "sunset light scattering through dusty air",
        "bioluminescent waves on a dark beach",
        "fiber optic cables glowing and pulsing",
    ],
    "math_visualization": [
        "Lorenz attractor butterfly traced in light",
        "sine wave interference creating standing patterns",
        "Perlin noise landscape viewed from the side",
        "golden ratio spiral unfolding outward",
        "strange attractor orbits in phase space",
        "cellular automata evolving like Game of Life",
        "Fourier series building a square wave visually",
        "probability wave function collapsing",
        "hyperbolic geometry Poincaré disk tiling",
        "chaotic double pendulum trace over time",
    ],
    "cultural_artistic": [
        "Japanese ink wash painting coming to life",
        "stained glass rose window with light streaming",
        "Aboriginal dreamtime dot painting animating",
        "art nouveau organic curves in iron and glass",
        "Mondrian painting with shifting colored blocks",
        "Chinese landscape scroll slowly unrolling",
        "graffiti spray paint dripping on brick wall",
        "Klimt gold leaf pattern shimmering",
        "Rothko color field painting breathing",
        "Pollock paint splatter in slow motion",
    ],
    "microscopic": [
        "snowflake crystal structure rotating slowly",
        "bismuth crystal staircase growing",
        "diatom shells viewed under microscope",
        "ferrofluid spikes responding to magnetic field",
        "crystal lattice vibrating at atomic level",
        "supercooled water crystallizing on contact",
        "soap film interference colors shifting",
        "dendritic crystal growth in a solution",
        "magnetic domain walls shifting in iron",
        "Chladni plate vibration patterns in sand",
    ],
    "nature_phenomena": [
        "aurora borealis curtains rippling in green",
        "volcanic lightning in an ash cloud",
        "bioluminescent tide washing on dark shore",
        "desert sand dunes shifting in wind",
        "tide pool with shimmering caustics",
        "northern lights reflected in still lake",
        "morning glory cloud roll across sky",
        "sun pillar at arctic sunset",
        "moonbow over a misty waterfall",
        "crepuscular rays through forest canopy",
    ],
}


def get_client():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_PAID_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not set. Copy .env.example to .env and add your key.")
        sys.exit(1)
    return genai.Client(api_key=api_key)


def load_system_prompt() -> str:
    return SYSTEM_PROMPT_PATH.read_text()


def get_coverage() -> dict[str, int]:
    """Check which technique categories are covered by approved shaders."""
    coverage = {cat: 0 for cat in TECHNIQUE_CATEGORIES}
    if not APPROVED_DIR.exists():
        return coverage

    for json_file in APPROVED_DIR.glob("*.json"):
        meta = json.loads(json_file.read_text())
        category = meta.get("category", "")
        if category in coverage:
            coverage[category] += 1

    return coverage


def get_previous_feedback() -> dict:
    """Gather feedback from all previous batches to steer future prompts."""
    feedback = {
        "used_prompts": set(),
        "category_scores": {},     # cat -> list of (accuracy, vibes)
        "category_rejections": {}, # cat -> count of rejections
        "compile_failures": set(), # prompts that caused compile errors
        "batch_notes": [],         # batch-level notes
        "rejection_notes": [],     # notes from rejected/low-scored shaders
    }

    if not BATCHES_DIR.exists():
        return feedback

    for batch_dir in sorted(BATCHES_DIR.iterdir()):
        meta_path = batch_dir / "batch.json"
        if not meta_path.exists():
            continue

        meta = json.loads(meta_path.read_text())

        if meta.get("batch_notes"):
            feedback["batch_notes"].append(meta["batch_notes"])

        for entry in meta.get("shaders", []):
            prompt = entry.get("prompt", "")
            feedback["used_prompts"].add(prompt)

            cat = entry.get("category", "")
            status = entry.get("status", "")
            acc = entry.get("accuracy")
            vib = entry.get("vibes")
            notes = entry.get("notes", "")

            if cat and (acc or vib):
                if cat not in feedback["category_scores"]:
                    feedback["category_scores"][cat] = []
                feedback["category_scores"][cat].append((acc or 3, vib or 3))

            if status == "rejected":
                feedback["category_rejections"][cat] = \
                    feedback["category_rejections"].get(cat, 0) + 1
                if notes and "compile" in notes.lower():
                    feedback["compile_failures"].add(prompt)

            # Collect notes from rejections and low scores
            if notes and (status == "rejected" or (acc and acc <= 2) or (vib and vib <= 2)):
                feedback["rejection_notes"].append({
                    "prompt": prompt,
                    "category": cat,
                    "accuracy": acc,
                    "vibes": vib,
                    "status": status,
                    "notes": notes,
                })

    return feedback


def suggest_prompts(n: int = 10) -> list[tuple[str, str]]:
    """Suggest diverse prompts weighted toward under-represented categories.

    Uses feedback from previous batches to:
    - Avoid repeating prompts already used
    - Weight toward categories that scored well on vibes but low on accuracy
      (the model needs more practice there)
    - Weight toward categories with less coverage

    Returns list of (prompt, category) tuples.
    """
    coverage = get_coverage()
    feedback = get_previous_feedback()

    # Build category weights from coverage + feedback + rejections
    cat_weights = {}
    for cat in TECHNIQUE_CATEGORIES:
        count = coverage.get(cat, 0)
        base_weight = max(1, 10 - count * 2)  # Less coverage = more weight

        scores = feedback["category_scores"].get(cat, [])
        if scores:
            avg_acc = sum(a for a, v in scores) / len(scores)
            avg_vib = sum(v for a, v in scores) / len(scores)
            # High vibes = worth pursuing more
            vib_boost = max(0, (avg_vib - 2.5)) * 2    # Up to +5 for high vibes
            # Low accuracy but high vibes = the model makes pretty but wrong things
            # We still want these categories but they need better prompts
            acc_boost = max(0, (3.5 - avg_acc))          # Up to +3.5 for low accuracy
            base_weight += vib_boost + acc_boost

        # Penalize categories with lots of compile failures
        rejections = feedback["category_rejections"].get(cat, 0)
        if rejections >= 3:
            base_weight *= 0.5  # Halve weight for very failure-prone categories

        cat_weights[cat] = max(1, base_weight)

    prompts = []
    used_categories = set()

    for _ in range(n):
        # Pick a category, preferring ones that need work
        available = {cat: w for cat, w in cat_weights.items() if cat not in used_categories}
        if not available:
            available = cat_weights  # Reset if all categories used

        cats = list(available.keys())
        weights = [available[c] for c in cats]
        category = random.choices(cats, weights=weights, k=1)[0]
        used_categories.add(category)

        # Pick a prompt not already used
        unused = [p for p in TECHNIQUE_CATEGORIES[category]
                  if p not in feedback["used_prompts"]]
        if unused:
            prompt = random.choice(unused)
        else:
            prompt = random.choice(TECHNIQUE_CATEGORIES[category])

        prompts.append((prompt, category))

    return prompts


def check_glsl_compiles(code: str) -> tuple[bool, str]:
    """Quick GLSL syntax check by looking for common generation errors.

    Returns (ok, error_message). Not a full compiler, but catches the most
    common issues like redefined uniforms, duplicate functions, and brace mismatches.
    """
    import re

    # Check for redefined Shadertoy uniforms (model sometimes re-declares them)
    uniform_pattern = r'^\s*uniform\s+'
    if re.search(uniform_pattern, code, re.MULTILINE):
        return False, "shader re-declares Shadertoy uniforms"

    # Check for duplicate function definitions
    func_defs = re.findall(r'(?:float|vec[234]|mat[234]|void|int|bool)\s+(\w+)\s*\(', code)
    seen = {}
    for name in func_defs:
        if name in seen:
            return False, f"duplicate function definition: {name}"
        seen[name] = True

    # Must have mainImage
    if "mainImage" not in code:
        return False, "no mainImage function"

    # Check balanced braces
    depth = 0
    for ch in code:
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
        if depth < 0:
            return False, "unbalanced braces (extra closing brace)"
    if depth != 0:
        return False, f"unbalanced braces ({depth} unclosed)"

    # Check balanced parentheses
    depth = 0
    for ch in code:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if depth < 0:
            return False, "unbalanced parentheses"
    if depth != 0:
        return False, f"unbalanced parentheses ({depth} unclosed)"

    # Check for #version or #include (shouldn't be in Shadertoy code)
    if re.search(r'^\s*#\s*(version|include)', code, re.MULTILINE):
        return False, "contains preprocessor directives (#version/#include)"

    return True, ""


def generate_shader(client, system_prompt: str, prompt: str, retries: int = 1) -> str | None:
    """Generate a single shader via Gemini Flash, with compile check and retry."""
    from generate import extract_glsl

    for attempt in range(retries + 1):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=f"Create a shader for: {prompt}",
                config=genai.types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.7,
                    max_output_tokens=16384,
                    thinking_config=genai.types.ThinkingConfig(thinking_budget=2048),
                ),
            )
            if response.text:
                code = extract_glsl(response.text)
                ok, err = check_glsl_compiles(code)
                if ok:
                    return code
                if attempt < retries:
                    print(f"    Compile issue ({err}), retrying...")
                else:
                    print(f"    Compile issue ({err}), skipping")
        except Exception as e:
            print(f"  Error generating shader: {e}")
    return None


def generate_batch(prompts: list[tuple[str, str]], batch_id: str) -> Path:
    """Generate a batch of shaders and save to batches/ directory.

    Returns path to batch directory.
    """
    client = get_client()
    system_prompt = load_system_prompt()
    batch_dir = BATCHES_DIR / batch_id

    batch_dir.mkdir(parents=True, exist_ok=True)

    batch_data = {
        "id": batch_id,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "shaders": [],
    }

    for i, (prompt, category) in enumerate(prompts):
        print(f"  [{i+1}/{len(prompts)}] Generating: {prompt[:60]}...")
        glsl = generate_shader(client, system_prompt, prompt)

        if glsl:
            shader_file = batch_dir / f"shader_{i:02d}.glsl"
            shader_file.write_text(glsl)
            batch_data["shaders"].append({
                "index": i,
                "prompt": prompt,
                "category": category,
                "file": shader_file.name,
                "status": "pending",  # pending, approved, rejected
            })
            print(f"    Saved ({len(glsl.splitlines())} lines)")
        else:
            batch_data["shaders"].append({
                "index": i,
                "prompt": prompt,
                "category": category,
                "file": None,
                "status": "failed",
            })
            print("    Failed to generate")

    # Save batch metadata
    meta_path = batch_dir / "batch.json"
    meta_path.write_text(json.dumps(batch_data, indent=2))

    return batch_dir


def write_review_page(batch_dir: Path):
    """Write a review HTML page for the batch that loads shaders from batch.json."""
    batch_meta = json.loads((batch_dir / "batch.json").read_text())
    shaders = []

    for entry in batch_meta["shaders"]:
        if entry["file"] and entry["status"] != "failed":
            glsl_path = batch_dir / entry["file"]
            if glsl_path.exists():
                shaders.append({
                    "index": entry["index"],
                    "prompt": entry["prompt"],
                    "category": entry["category"],
                    "code": glsl_path.read_text(),
                    "status": entry["status"],
                })

    # Read the review.html template and inject data
    template_path = TRAINING_DIR / "review.html"
    if not template_path.exists():
        print(f"Error: {template_path} not found. Ensure training/review.html exists.")
        sys.exit(1)

    template = template_path.read_text()

    # Create a batch-specific review page with embedded data
    review_page = batch_dir / "review.html"
    injected = template.replace(
        "/* BATCH_DATA_PLACEHOLDER */",
        f"BATCH_DATA = {json.dumps(shaders)};\n"
        f"BATCH_ID = {json.dumps(batch_meta['id'])};\n"
        f"BATCH_DIR = {json.dumps(str(batch_dir))};"
    )
    review_page.write_text(injected)
    return review_page


def find_latest_batch() -> Path | None:
    """Find the most recent batch directory."""
    if not BATCHES_DIR.exists():
        return None
    batches = sorted(BATCHES_DIR.iterdir())
    return batches[-1] if batches else None


def auto_collect(batch_dir: Path, downloads_dir: Path | None = None):
    """Auto-find decisions.json from Downloads and collect it."""
    decisions_in_batch = batch_dir / "decisions.json"

    if not decisions_in_batch.exists():
        # Try to find it in Downloads
        if downloads_dir is None:
            # Try common locations
            for candidate in [
                Path.home() / "Downloads",
                Path("/mnt/c/Users") / os.getenv("USER", "Julian") / "Downloads",
            ]:
                if (candidate / "decisions.json").exists():
                    downloads_dir = candidate
                    break

        if downloads_dir and (downloads_dir / "decisions.json").exists():
            src = downloads_dir / "decisions.json"
            shutil.copy2(src, decisions_in_batch)
            print(f"  Found decisions.json in {downloads_dir}")
            src.unlink()  # Clean up the download
        else:
            print("No decisions.json found. Review the batch in browser first.")
            return

    collect_decisions(batch_dir)


def collect_decisions(batch_dir: Path):
    """Collect approval decisions from the decisions.json written by the review page."""
    decisions_path = batch_dir / "decisions.json"

    if not decisions_path.exists():
        print("\nNo decisions found. Review the batch in browser and click Save.")
        return

    raw = json.loads(decisions_path.read_text())

    # Handle both formats: {decisions: [...], batch_notes: "..."} or just [...]
    if isinstance(raw, dict):
        decisions = raw.get("decisions", [])
        batch_notes = raw.get("batch_notes", "")
    else:
        decisions = raw
        batch_notes = ""

    batch_meta = json.loads((batch_dir / "batch.json").read_text())

    if batch_notes:
        batch_meta["batch_notes"] = batch_notes
        print(f"  Batch notes: {batch_notes}")

    approved_count = 0
    for decision in decisions:
        idx = decision["index"]
        status = decision["status"]
        acc = decision.get("accuracy")
        vib = decision.get("vibes")
        decision_notes = decision.get("notes", "")

        # Find the matching shader entry
        for entry in batch_meta["shaders"]:
            if entry["index"] == idx:
                entry["status"] = status
                entry["accuracy"] = acc
                entry["vibes"] = vib
                entry["notes"] = decision_notes
                if status == "approved" and entry["file"]:
                    # Copy approved shader + metadata to approved/
                    src = batch_dir / entry["file"]
                    if src.exists():
                        approved_count += 1
                        slug = entry["prompt"][:50].lower()
                        slug = "".join(c if c.isalnum() or c in " -_" else "" for c in slug)
                        slug = slug.strip().replace(" ", "_")
                        dst_name = f"{batch_meta['id']}_{idx:02d}_{slug}"

                        dst_glsl = APPROVED_DIR / f"{dst_name}.glsl"
                        dst_meta = APPROVED_DIR / f"{dst_name}.json"

                        shutil.copy2(src, dst_glsl)
                        dst_meta.write_text(json.dumps({
                            "prompt": entry["prompt"],
                            "category": entry["category"],
                            "batch": batch_meta["id"],
                            "accuracy": acc,
                            "vibes": vib,
                            "notes": decision_notes,
                            "approved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        }, indent=2))
                break

    # Update batch metadata
    (batch_dir / "batch.json").write_text(json.dumps(batch_meta, indent=2))

    print(f"\nApproved {approved_count} shaders from batch {batch_meta['id']}")
    total = len(list(APPROVED_DIR.glob("*.glsl")))
    print(f"Total approved shaders: {total}")

    # Show score breakdown
    acc_scores = [d["accuracy"] for d in decisions if d.get("accuracy")]
    vib_scores = [d["vibes"] for d in decisions if d.get("vibes")]
    if acc_scores:
        print(f"Avg accuracy: {sum(acc_scores)/len(acc_scores):.1f}/5 ({len(acc_scores)} rated)")
    if vib_scores:
        print(f"Avg vibes: {sum(vib_scores)/len(vib_scores):.1f}/5 ({len(vib_scores)} rated)")

    # Extract high-vibes prompts for prompt training pool
    _extract_high_vibes_prompts(decisions, batch_meta)


def _extract_high_vibes_prompts(decisions: list, batch_meta: dict):
    """Save high-vibes prompts to a pool for prompt training data generation."""
    pool_path = TRAINING_DIR / "data" / "high_vibes_prompts.json"
    pool_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing pool
    pool = []
    if pool_path.exists():
        pool = json.loads(pool_path.read_text())

    existing = {p["prompt"] for p in pool}
    added = 0

    for decision in decisions:
        vibes = decision.get("vibes")
        if vibes and vibes >= 4 and decision.get("status") == "approved":
            # Find the prompt from batch metadata
            for entry in batch_meta.get("shaders", []):
                if entry["index"] == decision["index"]:
                    prompt = entry.get("prompt", "")
                    if prompt and prompt not in existing:
                        pool.append({
                            "prompt": prompt,
                            "vibes": vibes,
                            "batch": batch_meta["id"],
                            "category": entry.get("category", ""),
                        })
                        existing.add(prompt)
                        added += 1
                    break

    if added:
        pool_path.write_text(json.dumps(pool, indent=2))
        print(f"Added {added} high-vibes prompts to training pool ({len(pool)} total)")


def show_status():
    """Show curation progress."""
    coverage = get_coverage()
    total = sum(coverage.values())

    print(f"\n=== Training Data Curation Status ===")
    print(f"Total approved shaders: {total}")
    print(f"\nCategory coverage:")

    for cat, count in sorted(coverage.items(), key=lambda x: x[1]):
        bar = "#" * count + "." * max(0, 10 - count)
        print(f"  {cat:25s} [{bar}] {count}")

    # Show batch history
    if BATCHES_DIR.exists():
        batches = sorted(BATCHES_DIR.iterdir())
        if batches:
            print(f"\nBatches:")
            for batch_dir in batches:
                meta_path = batch_dir / "batch.json"
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text())
                    statuses = [s["status"] for s in meta["shaders"]]
                    approved = statuses.count("approved")
                    rejected = statuses.count("rejected")
                    pending = statuses.count("pending")
                    print(f"  {meta['id']:20s} "
                          f"approved={approved} rejected={rejected} pending={pending}")


def main():
    parser = argparse.ArgumentParser(
        description="Human-in-the-loop training data curation"
    )
    parser.add_argument("--prompts", nargs="+", help="Specific prompts to use")
    parser.add_argument("--batch-size", type=int, default=10, help="Shaders per batch (default: 10)")
    parser.add_argument("--status", action="store_true", help="Show curation progress")
    parser.add_argument("--collect", type=str, help="Collect decisions from a batch ID")
    parser.add_argument("--collect-latest", action="store_true",
                        help="Auto-find decisions.json from Downloads and collect latest batch")
    parser.add_argument("--no-open", action="store_true", help="Don't auto-open review page")
    args = parser.parse_args()

    APPROVED_DIR.mkdir(parents=True, exist_ok=True)
    BATCHES_DIR.mkdir(parents=True, exist_ok=True)

    if args.status:
        show_status()
        return

    if args.collect_latest:
        batch_dir = find_latest_batch()
        if not batch_dir:
            print("No batches found.")
            sys.exit(1)
        print(f"Collecting latest batch: {batch_dir.name}")
        auto_collect(batch_dir)
        return

    if args.collect:
        batch_dir = BATCHES_DIR / args.collect
        if not batch_dir.exists():
            print(f"Error: Batch directory not found: {batch_dir}")
            sys.exit(1)
        auto_collect(batch_dir)
        return

    # Show feedback summary from previous batches
    feedback = get_previous_feedback()
    if feedback["batch_notes"]:
        print("Previous batch notes:")
        for note in feedback["batch_notes"][-3:]:
            print(f"  > {note}")
        print()

    if feedback["compile_failures"]:
        print(f"Compile failures to avoid: {len(feedback['compile_failures'])} prompts")
    if feedback["category_rejections"]:
        worst = sorted(feedback["category_rejections"].items(), key=lambda x: -x[1])[:3]
        print(f"Most rejected categories: {', '.join(f'{c}({n})' for c, n in worst)}")
    if feedback["batch_notes"] or feedback["category_rejections"]:
        print()

    # Generate a batch
    batch_id = time.strftime("batch_%Y%m%d_%H%M%S")

    if args.prompts:
        prompts = [(p, "custom") for p in args.prompts[:args.batch_size]]
    else:
        prompts = suggest_prompts(args.batch_size)

    print(f"=== Generating batch: {batch_id} ===")
    print(f"Prompts:")
    for i, (prompt, cat) in enumerate(prompts):
        print(f"  {i+1}. [{cat}] {prompt}")
    print()

    batch_dir = generate_batch(prompts, batch_id)

    # Generate review page
    review_page = write_review_page(batch_dir)
    print(f"\nBatch generated: {batch_dir}")
    print(f"Review page: {review_page}")


if __name__ == "__main__":
    main()
