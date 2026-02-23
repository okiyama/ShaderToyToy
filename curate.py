#!/usr/bin/env python3
"""LLM-powered corpus curation pipeline for ShaderToyToy.

Stages:
  1. Pre-filter: Narrow 1,302 files to viable candidates using cheap heuristics
  2. LLM Analysis: Analyze each candidate with Gemini for techniques, quality, style
  3. Select Representatives: Pick ~30-50 diverse, high-quality shaders
  4. LLM-Assisted Cleaning: Strip boilerplate, add technique tags
  5. Assemble reference.md: Organize into structured reference document
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv()

CORPUS_DIR = Path(__file__).parent / "commercial_large"
CURATED_DIR = Path(__file__).parent / "curated"
ANALYSIS_CACHE = CURATED_DIR / "analysis_cache.json"
REFERENCE_OUTPUT = CURATED_DIR / "reference.md"

ANALYSIS_MODEL = os.getenv("CURATION_MODEL", "gemini-2.5-flash-lite")
ASSEMBLY_MODEL = os.getenv("CURATION_MODEL", "gemini-2.5-flash-lite")


def get_client():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_PAID_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not set. Copy .env.example to .env and add your key.")
        sys.exit(1)
    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# Stage 1: Pre-filter
# ---------------------------------------------------------------------------

def prefilter(corpus_dir: Path) -> list[Path]:
    """Narrow corpus to viable single-pass, standalone candidates."""
    candidates = []
    for f in sorted(corpus_dir.glob("*.glsl")):
        # Skip multi-pass shaders
        if "_pass_" in f.name:
            continue

        text = f.read_text(errors="replace")
        lines = text.splitlines()
        line_count = len(lines)

        # Must have mainImage
        if "mainImage" not in text:
            continue

        # Skip shaders with iChannel dependencies (not standalone)
        if "iChannel" in text:
            continue

        # Must use iTime (animated)
        if "iTime" not in text:
            continue

        # Reasonable complexity: 40-500 lines
        if line_count < 40 or line_count > 500:
            continue

        # Skip files with large data blobs (lines over 500 chars)
        long_lines = sum(1 for line in lines if len(line) > 500)
        if long_lines > 3:
            continue

        candidates.append(f)

    return candidates


# ---------------------------------------------------------------------------
# Stage 2: LLM Analysis
# ---------------------------------------------------------------------------

ANALYSIS_PROMPT = """\
Analyze this GLSL fragment shader. Return ONLY valid JSON (no markdown fences) with these fields:

{
  "techniques": ["list of techniques: noise, fbm, domain_warping, cosine_palette, sdf, raymarching, voronoi, fractal, vignette, grain, tonemapping, rotation, smoothstep, polar_coords, kaleidoscope, glow, etc."],
  "description": "1-2 sentence description of what the shader creates visually",
  "quality": 7,
  "style": "abstract|organic|geometric|landscape|cosmic|fluid|particle|psychedelic|minimal|other",
  "complexity": "simple|moderate|complex"
}

Quality (1-10) rates code readability, elegance, and value as a teaching example.
Higher quality means: clear variable names, well-structured code, demonstrates techniques cleanly.
"""


def analyze_shader(client, shader_path: Path, model: str) -> dict | None:
    """Send a single shader to the LLM for analysis."""
    code = shader_path.read_text(errors="replace")
    prompt = ANALYSIS_PROMPT + "\n\nShader code:\n```glsl\n" + code + "\n```"

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=1024,
            ),
        )
        text = response.text.strip()
        # Strip markdown code fences if present
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        return json.loads(text)
    except (json.JSONDecodeError, Exception) as e:
        print(f"  Warning: Failed to analyze {shader_path.name}: {e}")
        return None


def run_analysis(client, candidates: list[Path], model: str) -> dict:
    """Analyze all candidates, using a cache to avoid re-analyzing."""
    CURATED_DIR.mkdir(parents=True, exist_ok=True)

    cache = {}
    if ANALYSIS_CACHE.exists():
        cache = json.loads(ANALYSIS_CACHE.read_text())

    total = len(candidates)
    for i, path in enumerate(candidates):
        name = path.name
        if name in cache:
            print(f"  [{i+1}/{total}] {name} (cached)")
            continue

        print(f"  [{i+1}/{total}] Analyzing {name}...")
        result = analyze_shader(client, path, model)
        if result:
            cache[name] = result
            # Save after each analysis so we don't lose progress
            ANALYSIS_CACHE.write_text(json.dumps(cache, indent=2))

        # Rate limiting for free tier (15 RPM for flash-lite)
        time.sleep(4.5)

    return cache


# ---------------------------------------------------------------------------
# Stage 3: Select Representatives
# ---------------------------------------------------------------------------

TECHNIQUE_CATEGORIES = [
    "noise", "fbm", "domain_warping", "cosine_palette", "sdf",
    "raymarching", "voronoi", "fractal", "vignette", "grain",
    "tonemapping", "rotation", "smoothstep", "polar_coords",
    "kaleidoscope", "glow",
]


def select_representatives(analysis: dict, target_count: int = 40) -> list[str]:
    """Select diverse, high-quality shaders covering all technique categories."""
    # Score each shader: quality + technique diversity bonus
    scored = []
    for name, info in analysis.items():
        quality = info.get("quality", 0)
        techniques = set(info.get("techniques", []))
        complexity = info.get("complexity", "moderate")

        # Prefer moderate complexity for teaching
        complexity_bonus = {"simple": 0.5, "moderate": 1.0, "complex": 0.0}.get(complexity, 0.5)
        score = quality + complexity_bonus

        scored.append((name, score, techniques, info))

    scored.sort(key=lambda x: x[1], reverse=True)

    selected = []
    covered_techniques = set()

    # First pass: ensure we cover all technique categories
    for category in TECHNIQUE_CATEGORIES:
        # Find the highest-scored shader that uses this technique
        for name, score, techniques, info in scored:
            if name in selected:
                continue
            technique_lower = {t.lower() for t in techniques}
            if category in technique_lower:
                selected.append(name)
                covered_techniques.update(technique_lower)
                break

    # Second pass: fill up to target with highest-quality remaining shaders
    for name, score, techniques, info in scored:
        if len(selected) >= target_count:
            break
        if name not in selected:
            selected.append(name)
            covered_techniques.update(t.lower() for t in techniques)

    return selected


# ---------------------------------------------------------------------------
# Stage 4: LLM-Assisted Cleaning
# ---------------------------------------------------------------------------

CLEANING_PROMPT = """\
Clean this GLSL shader for use as a reference example. Do the following:
1. Replace any multi-line license blocks with a single comment: // Original: [shader ID from filename]
2. Remove any large data tables or lookup arrays (replace with a comment noting what was removed)
3. Add a comment block at the top with:
   // Techniques: [comma-separated list from the analysis]
   // Style: [style from analysis]
   // [description from analysis]
4. Add brief explanatory comments for non-obvious code sections
5. Keep the shader functionally identical — do NOT change the algorithm

Return ONLY the cleaned GLSL code (no markdown fences).

Analysis: {analysis_json}

Original shader:
```glsl
{code}
```
"""


def clean_shader(client, shader_path: Path, analysis_info: dict, model: str) -> str | None:
    """Use LLM to clean a shader for the reference document."""
    code = shader_path.read_text(errors="replace")
    prompt = CLEANING_PROMPT.format(
        analysis_json=json.dumps(analysis_info),
        code=code,
    )

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=4096,
            ),
        )
        text = response.text.strip()
        # Strip markdown fences if present
        text = re.sub(r"^```(?:glsl)?\s*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
        return text
    except Exception as e:
        print(f"  Warning: Failed to clean {shader_path.name}: {e}")
        return None


# ---------------------------------------------------------------------------
# Stage 5: Assemble reference.md
# ---------------------------------------------------------------------------

SECTION_ORDER = [
    ("Foundations", ["noise", "rotation", "smoothstep", "polar_coords"]),
    ("Noise & FBM", ["fbm", "grain"]),
    ("Domain Warping", ["domain_warping"]),
    ("Color Techniques", ["cosine_palette", "tonemapping"]),
    ("SDF & Raymarching", ["sdf", "raymarching"]),
    ("Patterns & Symmetry", ["voronoi", "kaleidoscope", "fractal"]),
    ("Post-Processing & Effects", ["vignette", "glow"]),
]


def assemble_reference(
    selected_names: list[str],
    analysis: dict,
    cleaned_shaders: dict[str, str],
) -> str:
    """Organize cleaned shaders into a structured reference document."""
    doc = ["# Shader Technique Reference\n"]
    doc.append("A curated collection of GLSL fragment shader techniques for generative art.\n")
    doc.append("Each shader is standalone, single-pass, animated with iTime, and uses no external textures.\n")

    # Categorize shaders by their primary technique
    categorized = {section: [] for section, _ in SECTION_ORDER}
    uncategorized = []

    for name in selected_names:
        if name not in analysis or name not in cleaned_shaders:
            continue
        info = analysis[name]
        techniques = {t.lower() for t in info.get("techniques", [])}

        placed = False
        for section, keywords in SECTION_ORDER:
            if techniques & set(keywords):
                categorized[section].append((name, info, cleaned_shaders[name]))
                placed = True
                break
        if not placed:
            uncategorized.append((name, info, cleaned_shaders[name]))

    # Write each section
    for section, _ in SECTION_ORDER:
        shaders = categorized[section]
        if not shaders:
            continue

        doc.append(f"\n## {section}\n")

        for name, info, code in shaders:
            shader_id = name.replace(".glsl", "")
            description = info.get("description", "")
            techniques = ", ".join(info.get("techniques", []))
            doc.append(f"\n### {shader_id}\n")
            doc.append(f"**{description}**\n")
            doc.append(f"Techniques: {techniques}\n")
            doc.append(f"\n```glsl\n{code}\n```\n")

    # Uncategorized / complete examples
    if uncategorized:
        doc.append("\n## Complete Examples\n")
        doc.append("Full shaders combining multiple techniques.\n")
        for name, info, code in uncategorized:
            shader_id = name.replace(".glsl", "")
            description = info.get("description", "")
            techniques = ", ".join(info.get("techniques", []))
            doc.append(f"\n### {shader_id}\n")
            doc.append(f"**{description}**\n")
            doc.append(f"Techniques: {techniques}\n")
            doc.append(f"\n```glsl\n{code}\n```\n")

    return "\n".join(doc)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Curate shader corpus into reference.md")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4, 5],
                        help="Run only a specific stage (default: all)")
    parser.add_argument("--target", type=int, default=40,
                        help="Target number of reference shaders (default: 40)")
    parser.add_argument("--model", type=str, default=ANALYSIS_MODEL,
                        help=f"Gemini model for analysis/cleaning (default: {ANALYSIS_MODEL})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Pre-filter only, show candidates without calling LLM")
    args = parser.parse_args()

    run_all = args.stage is None

    # Stage 1: Pre-filter
    if run_all or args.stage == 1:
        print("=== Stage 1: Pre-filtering corpus ===")
        candidates = prefilter(CORPUS_DIR)
        print(f"  {len(candidates)} candidates from {len(list(CORPUS_DIR.glob('*.glsl')))} total files")
        if args.dry_run:
            for c in candidates:
                print(f"    {c.name}")
            return
        print()

    if args.dry_run:
        return

    # Stage 2: LLM Analysis
    if run_all or args.stage == 2:
        if run_all or args.stage == 2:
            candidates = prefilter(CORPUS_DIR)
        print("=== Stage 2: LLM Analysis ===")
        client = get_client()
        analysis = run_analysis(client, candidates, args.model)
        print(f"  Analyzed {len(analysis)} shaders")
        print()

    # Stage 3: Select Representatives
    if run_all or args.stage >= 3:
        if not ANALYSIS_CACHE.exists():
            print("Error: No analysis cache found. Run stages 1-2 first.")
            sys.exit(1)
        analysis = json.loads(ANALYSIS_CACHE.read_text())

    if run_all or args.stage == 3:
        print("=== Stage 3: Selecting Representatives ===")
        selected = select_representatives(analysis, args.target)
        print(f"  Selected {len(selected)} shaders")
        for name in selected:
            info = analysis.get(name, {})
            print(f"    {name}: quality={info.get('quality', '?')} "
                  f"techniques={info.get('techniques', [])} "
                  f"style={info.get('style', '?')}")
        # Save selection
        selection_path = CURATED_DIR / "selection.json"
        selection_path.write_text(json.dumps(selected, indent=2))
        print()

    # Stage 4: LLM-Assisted Cleaning
    if run_all or args.stage == 4:
        print("=== Stage 4: LLM-Assisted Cleaning ===")
        selection_path = CURATED_DIR / "selection.json"
        if not selection_path.exists():
            print("Error: No selection found. Run stage 3 first.")
            sys.exit(1)
        selected = json.loads(selection_path.read_text())
        analysis = json.loads(ANALYSIS_CACHE.read_text())

        client = get_client()
        cleaned_cache_path = CURATED_DIR / "cleaned_cache.json"
        cleaned = {}
        if cleaned_cache_path.exists():
            cleaned = json.loads(cleaned_cache_path.read_text())

        total = len(selected)
        for i, name in enumerate(selected):
            if name in cleaned:
                print(f"  [{i+1}/{total}] {name} (cached)")
                continue

            shader_path = CORPUS_DIR / name
            if not shader_path.exists():
                print(f"  [{i+1}/{total}] {name} NOT FOUND, skipping")
                continue

            print(f"  [{i+1}/{total}] Cleaning {name}...")
            result = clean_shader(client, shader_path, analysis.get(name, {}), args.model)
            if result:
                cleaned[name] = result
                cleaned_cache_path.write_text(json.dumps(cleaned, indent=2))

            time.sleep(4.5)

        print(f"  Cleaned {len(cleaned)} shaders")
        print()

    # Stage 5: Assemble reference.md
    if run_all or args.stage == 5:
        print("=== Stage 5: Assembling reference.md ===")
        selection_path = CURATED_DIR / "selection.json"
        cleaned_cache_path = CURATED_DIR / "cleaned_cache.json"

        if not selection_path.exists() or not cleaned_cache_path.exists():
            print("Error: Missing selection or cleaned cache. Run stages 3-4 first.")
            sys.exit(1)

        selected = json.loads(selection_path.read_text())
        analysis = json.loads(ANALYSIS_CACHE.read_text())
        cleaned = json.loads(cleaned_cache_path.read_text())

        reference = assemble_reference(selected, analysis, cleaned)
        CURATED_DIR.mkdir(parents=True, exist_ok=True)
        REFERENCE_OUTPUT.write_text(reference)

        # Token count estimate (rough: ~4 chars per token for code)
        char_count = len(reference)
        est_tokens = char_count // 4
        print(f"  Written to {REFERENCE_OUTPUT}")
        print(f"  Size: {char_count:,} chars (~{est_tokens:,} tokens estimated)")

        # Use Gemini to get exact token count if possible
        try:
            client = get_client()
            token_count = client.models.count_tokens(
                model=args.model,
                contents=reference,
            )
            print(f"  Exact token count: {token_count.total_tokens:,}")
        except Exception:
            pass

        print()

    print("Done!")


if __name__ == "__main__":
    main()
