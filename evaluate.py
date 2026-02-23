#!/usr/bin/env python3
"""Evaluate and compare shader generation quality across models.

Generates shaders from a fixed set of prompts with different models,
then opens a side-by-side HTML comparison page for visual review.

Usage:
  python evaluate.py --compare flash local          # Compare flash vs local
  python evaluate.py --compare flash local --count 5 # Fewer prompts for quick test
  python evaluate.py --generate flash               # Generate with one model only
  python evaluate.py --preview eval/flash/lava.glsl  # Preview a specific shader
  python evaluate.py --report                        # Show eval results summary
"""

import argparse
import json
import os
import sys
import time
import webbrowser
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_DIR = Path(__file__).parent
EVAL_DIR = PROJECT_DIR / "eval"

# Fixed evaluation prompts covering different technique categories
EVAL_PROMPTS = [
    "flowing lava rivers through volcanic landscape",
    "aurora borealis rippling across arctic sky",
    "ink dissolving in water creating organic tendrils",
    "bioluminescent deep sea organisms pulsing gently",
    "geometric crystal growth in a cave",
    "turbulent cloud formations rolling across sunset sky",
    "neon signs reflecting in rain puddles at night",
    "ancient runes glowing softly in darkness",
    "microscopic view of crystallizing minerals",
    "psychedelic oil slick on wet pavement",
    "breath visualized as expanding warm light",
    "coral reef swaying in gentle current",
    "spiral galaxy formation in deep space",
    "weathered parchment with fading ink",
    "lightning storm over dark ocean",
    "kaleidoscopic stained glass window",
    "campfire embers floating into starry sky",
    "frosted glass with ice crystal patterns",
    "silk fabric billowing in slow motion",
    "gravitational waves distorting spacetime fabric",
]


def generate_eval_set(model_name: str, prompts: list[str]):
    """Generate shaders for all eval prompts with a given model."""
    from generate import generate, slugify

    model_dir = EVAL_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i, prompt in enumerate(prompts):
        slug = slugify(prompt)
        glsl_path = model_dir / f"{slug}.glsl"

        # Skip if already generated
        if glsl_path.exists():
            print(f"  [{i+1}/{len(prompts)}] Skipping (exists): {slug}")
            code = glsl_path.read_text()
            results.append({
                "prompt": prompt,
                "file": glsl_path.name,
                "lines": len(code.splitlines()),
                "has_mainImage": "mainImage" in code,
                "cached": True,
            })
            continue

        print(f"  [{i+1}/{len(prompts)}] Generating: {prompt[:50]}...")
        start = time.time()

        try:
            code = generate(prompt, model_name, use_reference=True, use_cache=True)
            elapsed = time.time() - start

            glsl_path.write_text(code)
            results.append({
                "prompt": prompt,
                "file": glsl_path.name,
                "lines": len(code.splitlines()),
                "has_mainImage": "mainImage" in code,
                "time": round(elapsed, 1),
                "cached": False,
            })
            print(f"    Done ({len(code.splitlines())} lines, {elapsed:.1f}s)")

        except SystemExit:
            results.append({
                "prompt": prompt,
                "file": None,
                "error": "generation failed",
            })
            print(f"    Failed")
        except Exception as e:
            results.append({
                "prompt": prompt,
                "file": None,
                "error": str(e),
            })
            print(f"    Error: {e}")

    # Save results metadata
    meta_path = model_dir / "results.json"
    meta_path.write_text(json.dumps({
        "model": model_name,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": results,
    }, indent=2))

    return results


def build_comparison_page(models: list[str]) -> Path:
    """Build an HTML page for side-by-side visual comparison."""
    all_data = {}
    for model in models:
        model_dir = EVAL_DIR / model
        results_path = model_dir / "results.json"
        if not results_path.exists():
            print(f"Warning: No results for model '{model}'. Run --generate first.")
            continue

        meta = json.loads(results_path.read_text())
        shaders = {}
        for r in meta["results"]:
            if r.get("file"):
                glsl_path = model_dir / r["file"]
                if glsl_path.exists():
                    shaders[r["prompt"]] = {
                        "code": glsl_path.read_text(),
                        "lines": r.get("lines", 0),
                        "time": r.get("time"),
                    }
        all_data[model] = shaders

    if not all_data:
        print("No evaluation data found.")
        sys.exit(1)

    # Get all prompts that have results in at least one model
    all_prompts = []
    seen = set()
    for model_shaders in all_data.values():
        for prompt in model_shaders:
            if prompt not in seen:
                all_prompts.append(prompt)
                seen.add(prompt)

    # Build HTML
    html = _generate_comparison_html(models, all_data, all_prompts)
    comparison_path = EVAL_DIR / "comparison.html"
    comparison_path.write_text(html)
    return comparison_path


def _generate_comparison_html(models, all_data, prompts):
    """Generate the comparison HTML page."""
    # Build shader data for JavaScript
    js_data = {}
    for prompt in prompts:
        js_data[prompt] = {}
        for model in models:
            shader = all_data.get(model, {}).get(prompt)
            if shader:
                js_data[prompt][model] = shader

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Shader Evaluation: {' vs '.join(models)}</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ background: #111; color: #eee; font-family: -apple-system, BlinkMacSystemFont, sans-serif; padding: 16px; }}
h1 {{ text-align: center; color: #aaa; font-size: 1.3em; margin-bottom: 16px; }}
.prompt-section {{ margin-bottom: 24px; border: 1px solid #333; border-radius: 8px; overflow: hidden; }}
.prompt-header {{ background: #1a1a1a; padding: 10px 14px; font-size: 0.9em; color: #ccc; }}
.prompt-row {{ display: flex; gap: 2px; }}
.shader-cell {{ flex: 1; background: #000; position: relative; }}
.shader-cell canvas {{ width: 100%; aspect-ratio: 16/9; display: block; }}
.shader-cell .label {{ position: absolute; top: 6px; left: 8px; background: rgba(0,0,0,0.7);
    padding: 2px 8px; border-radius: 4px; font-size: 0.75em; color: #aaa; }}
.shader-cell .meta {{ position: absolute; bottom: 6px; right: 8px; background: rgba(0,0,0,0.7);
    padding: 2px 8px; border-radius: 4px; font-size: 0.7em; color: #666; }}
.error {{ color: #c44; padding: 20px; text-align: center; font-size: 0.8em; }}
.nav {{ text-align: center; margin-bottom: 16px; }}
.nav button {{ background: #333; color: #ccc; border: none; padding: 6px 16px; border-radius: 4px;
    cursor: pointer; margin: 0 4px; font-size: 0.85em; }}
.nav button:hover {{ background: #444; }}
</style>
</head>
<body>
<h1>Shader Evaluation: {' vs '.join(models)}</h1>
<div class="nav">
    <button onclick="toggleAll()">Toggle Animation</button>
    <span style="color:#666;margin-left:16px">{len(prompts)} prompts, {len(models)} models</span>
</div>
<div id="container"></div>
<script>
const MODELS = {json.dumps(models)};
const SHADER_DATA = {json.dumps(js_data)};
const PROMPTS = {json.dumps(prompts)};

const VERT_SRC = `#version 300 es
in vec4 a_position;
void main() {{ gl_Position = a_position; }}`;

function wrapShader(code) {{
    return `#version 300 es
precision highp float;
uniform vec3 iResolution;
uniform float iTime;
uniform float iTimeDelta;
uniform int iFrame;
uniform vec4 iMouse;
uniform vec4 iDate;
out vec4 fragColor_out;
${{code}}
void main() {{ mainImage(fragColor_out, gl_FragCoord.xy); }}`;
}}

function compileShader(gl, type, src) {{
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {{
        const e = gl.getShaderInfoLog(s);
        gl.deleteShader(s);
        throw new Error(e);
    }}
    return s;
}}

const contexts = [];
const startTime = performance.now() / 1000;
let animating = true;
let frame = 0;

const container = document.getElementById('container');

PROMPTS.forEach(prompt => {{
    const data = SHADER_DATA[prompt];
    if (!data) return;

    const section = document.createElement('div');
    section.className = 'prompt-section';

    const header = document.createElement('div');
    header.className = 'prompt-header';
    header.textContent = prompt;
    section.appendChild(header);

    const row = document.createElement('div');
    row.className = 'prompt-row';

    MODELS.forEach(model => {{
        const cell = document.createElement('div');
        cell.className = 'shader-cell';

        const canvas = document.createElement('canvas');
        canvas.width = 640;
        canvas.height = 360;
        cell.appendChild(canvas);

        const label = document.createElement('div');
        label.className = 'label';
        label.textContent = model;
        cell.appendChild(label);

        const shader = data[model];
        if (!shader) {{
            const err = document.createElement('div');
            err.className = 'error';
            err.textContent = 'Not generated';
            cell.appendChild(err);
            row.appendChild(cell);
            return;
        }}

        const meta = document.createElement('div');
        meta.className = 'meta';
        meta.textContent = `${{shader.lines}} lines` + (shader.time ? ` / ${{shader.time}}s` : '');
        cell.appendChild(meta);

        const gl = canvas.getContext('webgl2');
        if (!gl) {{ row.appendChild(cell); return; }}

        try {{
            const fragSrc = wrapShader(shader.code);
            const vert = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
            const frag = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc);
            const prog = gl.createProgram();
            gl.attachShader(prog, vert);
            gl.attachShader(prog, frag);
            gl.linkProgram(prog);

            const buf = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, buf);
            gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1,1,-1,-1,1,-1,1,1,-1,1,1]), gl.STATIC_DRAW);
            const pos = gl.getAttribLocation(prog, 'a_position');
            gl.enableVertexAttribArray(pos);
            gl.vertexAttribPointer(pos, 2, gl.FLOAT, false, 0, 0);

            contexts.push({{
                gl, prog, canvas,
                u: {{
                    iResolution: gl.getUniformLocation(prog, 'iResolution'),
                    iTime: gl.getUniformLocation(prog, 'iTime'),
                    iTimeDelta: gl.getUniformLocation(prog, 'iTimeDelta'),
                    iFrame: gl.getUniformLocation(prog, 'iFrame'),
                    iMouse: gl.getUniformLocation(prog, 'iMouse'),
                    iDate: gl.getUniformLocation(prog, 'iDate'),
                }}
            }});
        }} catch (e) {{
            const err = document.createElement('div');
            err.className = 'error';
            err.textContent = 'Compile error: ' + e.message.slice(0, 120);
            cell.appendChild(err);
        }}

        row.appendChild(cell);
    }});

    section.appendChild(row);
    container.appendChild(section);
}});

let lastTime = 0;
function render(now) {{
    if (!animating) {{ requestAnimationFrame(render); return; }}
    const t = now / 1000;
    const dt = t - lastTime;
    lastTime = t;
    frame++;

    for (const ctx of contexts) {{
        const {{ gl, prog, canvas, u }} = ctx;
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.useProgram(prog);
        if (u.iResolution) gl.uniform3f(u.iResolution, canvas.width, canvas.height, 1);
        if (u.iTime) gl.uniform1f(u.iTime, t - startTime);
        if (u.iTimeDelta) gl.uniform1f(u.iTimeDelta, dt);
        if (u.iFrame) gl.uniform1i(u.iFrame, frame);
        if (u.iMouse) gl.uniform4f(u.iMouse, 0, 0, 0, 0);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
    }}

    requestAnimationFrame(render);
}}

function toggleAll() {{ animating = !animating; }}

requestAnimationFrame(render);
</script>
</body>
</html>"""


def show_report():
    """Show evaluation results summary."""
    if not EVAL_DIR.exists():
        print("No evaluation data found. Run --generate or --compare first.")
        return

    for model_dir in sorted(EVAL_DIR.iterdir()):
        if not model_dir.is_dir():
            continue

        results_path = model_dir / "results.json"
        if not results_path.exists():
            continue

        meta = json.loads(results_path.read_text())
        results = meta["results"]

        success = sum(1 for r in results if r.get("file"))
        failed = sum(1 for r in results if r.get("error"))
        lines = [r.get("lines", 0) for r in results if r.get("lines")]
        times = [r.get("time", 0) for r in results if r.get("time")]

        print(f"\n=== {meta['model']} ({meta['generated_at']}) ===")
        print(f"  Generated: {success}/{len(results)}")
        if failed:
            print(f"  Failed: {failed}")
        if lines:
            print(f"  Lines: min={min(lines)}, max={max(lines)}, avg={sum(lines)/len(lines):.0f}")
        if times:
            print(f"  Time: min={min(times):.1f}s, max={max(times):.1f}s, avg={sum(times)/len(times):.1f}s")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate and compare shader generation quality"
    )
    parser.add_argument("--generate", type=str, help="Generate eval set for a model")
    parser.add_argument("--compare", nargs="+", help="Models to compare (e.g., flash local)")
    parser.add_argument("--count", type=int, default=20, help="Number of prompts (default: 20)")
    parser.add_argument("--preview", type=str, help="Preview a specific shader file")
    parser.add_argument("--report", action="store_true", help="Show results summary")
    parser.add_argument("--no-open", action="store_true", help="Don't auto-open comparison page")
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    if args.report:
        show_report()
        return

    if args.preview:
        from preview import preview_file
        preview_file(args.preview)
        return

    prompts = EVAL_PROMPTS[:args.count]

    if args.generate:
        print(f"\n=== Generating eval set: {args.generate} ===")
        generate_eval_set(args.generate, prompts)
        return

    if args.compare:
        for model in args.compare:
            print(f"\n=== Generating eval set: {model} ===")
            generate_eval_set(model, prompts)

        print("\nBuilding comparison page...")
        page = build_comparison_page(args.compare)
        print(f"Comparison page: {page}")

        if not args.no_open:
            webbrowser.open(f"file://{page.resolve()}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
