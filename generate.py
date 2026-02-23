#!/usr/bin/env python3
"""Generate GLSL shaders from natural language prompts using Gemini.

Usage:
  python generate.py "ambient generative art with painterly aesthetic"
  python generate.py "ethereal creature beyond comprehension" -o leviathan.glsl
  python generate.py --preview "cosmic nebula with swirling dust"
  python generate.py --stdout < prompt.txt
  python generate.py --model pro "important shader"
  python generate.py --model flash "quick iteration shader"
  python generate.py --no-cache "one-off generation"
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv
from google import genai

load_dotenv()

PROJECT_DIR = Path(__file__).parent
SYSTEM_PROMPT_PATH = PROJECT_DIR / "system_prompt.txt"
PROMPT_SYSTEM_PROMPT_PATH = PROJECT_DIR / "prompt_system_prompt.txt"
REFERENCE_PATH = PROJECT_DIR / "curated" / "reference.md"
OUTPUT_DIR = PROJECT_DIR / "output"
CACHE_NAME_PATH = PROJECT_DIR / "curated" / ".cache_name"

# Model presets: (model_id, thinking_budget)
# thinking_budget: None = model default, 0 = disabled, N = token budget
MODEL_PRESETS = {
    "pro": ("gemini-2.5-pro", None),
    "flash": ("gemini-2.5-flash", 2048),
    "lite": ("gemini-2.5-flash-lite", None),  # no thinking support
    "local": ("shadertoy-qwen3", None),  # Ollama local model
}

DEFAULT_PRESET = os.getenv("SHADERTOY_MODEL", "flash")


def resolve_model(model_arg: str) -> tuple[str, int | None]:
    """Resolve a model argument to (model_id, thinking_budget).

    Accepts either a preset name (pro/flash/lite) or a raw model ID.
    """
    if model_arg in MODEL_PRESETS:
        return MODEL_PRESETS[model_arg]
    # Raw model ID — use default thinking behavior
    return (model_arg, None)


def get_client():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_PAID_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not set. Copy .env.example to .env and add your key.")
        sys.exit(1)
    return genai.Client(api_key=api_key)


def load_system_prompt(path: Path = None) -> str:
    path = path or SYSTEM_PROMPT_PATH
    if not path.exists():
        print(f"Error: {path} not found.")
        sys.exit(1)
    return path.read_text()


def load_reference() -> str | None:
    if REFERENCE_PATH.exists():
        return REFERENCE_PATH.read_text()
    return None


def get_or_create_cache(client, model: str, system_prompt: str, reference: str) -> str | None:
    """Get an existing cache or create one. Returns the cache name string."""
    reference_content = (
        "<reference_shaders>\n"
        "Use these curated shader examples as reference for techniques and patterns. "
        "Do not copy them directly — synthesize the techniques to match the prompt.\n\n"
        + reference
        + "\n</reference_shaders>"
    )

    # Try to reuse a saved cache name
    if CACHE_NAME_PATH.exists():
        saved = json.loads(CACHE_NAME_PATH.read_text())
        if saved.get("model") == model:
            try:
                cache = client.caches.get(name=saved["name"])
                # Extend TTL on reuse
                client.caches.update(
                    name=cache.name,
                    config=genai.types.UpdateCachedContentConfig(ttl="3600s"),
                )
                print(f"  Reusing cache: {cache.name} ({cache.usage_metadata.total_token_count} tokens)")
                return cache.name
            except Exception:
                # Cache expired or deleted — will create a new one
                pass

    # Try to find an existing cache by display name
    display_name = f"shadertoy-{model}"
    try:
        for existing in client.caches.list():
            if existing.display_name == display_name:
                # Extend TTL
                client.caches.update(
                    name=existing.name,
                    config=genai.types.UpdateCachedContentConfig(ttl="3600s"),
                )
                _save_cache_name(existing.name, model)
                print(f"  Found existing cache: {existing.name} ({existing.usage_metadata.total_token_count} tokens)")
                return existing.name
    except Exception:
        pass

    # Create a new cache
    try:
        cache = client.caches.create(
            model=model,
            config=genai.types.CreateCachedContentConfig(
                contents=[reference_content],
                system_instruction=system_prompt,
                display_name=display_name,
                ttl="3600s",
            ),
        )
        _save_cache_name(cache.name, model)
        print(f"  Created cache: {cache.name} ({cache.usage_metadata.total_token_count} tokens)")
        return cache.name
    except Exception as e:
        print(f"  Cache creation failed ({e}), falling back to uncached request")
        return None


def _save_cache_name(name: str, model: str):
    """Persist cache name to disk for reuse across process runs."""
    CACHE_NAME_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_NAME_PATH.write_text(json.dumps({"name": name, "model": model}))


def extract_glsl(response_text: str) -> str:
    """Extract GLSL code from the model response.

    Handles:
    - Code fenced with ```glsl ... ```
    - Code fenced with ``` ... ```
    - Unclosed code fences (output truncated)
    - Raw GLSL (contains mainImage)
    """
    # Try ```glsl fence with closing
    match = re.search(r"```glsl\s*\n(.*?)```", response_text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Try generic ``` fence with closing
    match = re.search(r"```\s*\n(.*?)```", response_text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Try unclosed ```glsl fence (output was truncated)
    match = re.search(r"```glsl\s*\n(.*)", response_text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Try unclosed generic ``` fence
    match = re.search(r"```\s*\n(.*)", response_text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # If the whole response looks like GLSL
    if "mainImage" in response_text:
        return response_text.strip()

    return response_text.strip()


def slugify(text: str) -> str:
    """Convert prompt text to a filename-safe slug."""
    slug = re.sub(r"[^\w\s-]", "", text.lower())
    slug = re.sub(r"[\s_]+", "_", slug)
    return slug[:60].strip("_")


def generate_local(prompt: str, model_name: str = "shadertoy-qwen3", retries: int = 2) -> str:
    """Generate a GLSL shader using a local Ollama model."""
    system_prompt = load_system_prompt()
    ollama_url = os.getenv("OLLAMA_HOST", "http://localhost:11434")

    print(f"Generating with local model ({model_name})...")

    for attempt in range(retries + 1):
        try:
            resp = requests.post(
                f"{ollama_url}/api/chat",
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Create a shader for: {prompt}"},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "num_predict": 4096,
                    },
                },
                timeout=300,
            )
            resp.raise_for_status()
            result = resp.json()
            text = result.get("message", {}).get("content", "")

            if not text:
                print(f"  Attempt {attempt + 1}: empty response")
                continue

            glsl = extract_glsl(text)
            if "mainImage" in glsl:
                if result.get("eval_count"):
                    print(f"  Tokens: {result.get('eval_count')} output, "
                          f"{result.get('eval_duration', 0) / 1e9:.1f}s")
                return glsl

            print(f"  Attempt {attempt + 1}: no mainImage in output, retrying...")

        except requests.ConnectionError:
            print(f"Error: Cannot connect to Ollama at {ollama_url}")
            print("Make sure Ollama is running: ollama serve")
            sys.exit(1)
        except requests.Timeout:
            print(f"  Attempt {attempt + 1}: timeout after 300s")
        except Exception as e:
            print(f"  Attempt {attempt + 1}: {e}")

    print("Error: Failed to generate valid shader after all retries.")
    sys.exit(1)


def generate_prompt_local(
    prompt: str | None = None,
    enrich: bool = False,
    model_name: str = "shadertoy-qwen3",
) -> str:
    """Generate or enrich a prompt using a local Ollama model.

    If enrich=True, enriches the given prompt. Otherwise generates a random prompt.
    """
    system_prompt = load_system_prompt(PROMPT_SYSTEM_PROMPT_PATH)
    ollama_url = os.getenv("OLLAMA_HOST", "http://localhost:11434")

    if enrich and prompt:
        user_message = f"Enrich this prompt: {prompt}"
        print(f"Enriching prompt with local model ({model_name})...")
    else:
        user_message = "Generate a creative shader prompt."
        print(f"Generating random prompt with local model ({model_name})...")

    try:
        resp = requests.post(
            f"{ollama_url}/api/chat",
            json={
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                "stream": False,
                "options": {
                    "temperature": 0.9,
                    "num_predict": 256,
                },
            },
            timeout=60,
        )
        resp.raise_for_status()
        result = resp.json()
        text = result.get("message", {}).get("content", "").strip()
        if text:
            return text
        print("Error: Empty response from model.")
        sys.exit(1)
    except requests.ConnectionError:
        print(f"Error: Cannot connect to Ollama at {ollama_url}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


def generate(
    prompt: str,
    model_arg: str = DEFAULT_PRESET,
    use_reference: bool = True,
    use_cache: bool = True,
) -> str:
    """Generate a GLSL shader from a natural language prompt."""
    if model_arg == "local":
        model_name = os.getenv("OLLAMA_MODEL", "shadertoy-qwen3")
        return generate_local(prompt, model_name)

    model, thinking_budget = resolve_model(model_arg)
    client = get_client()
    system_prompt = load_system_prompt()
    reference = load_reference() if use_reference else None

    # Try context caching if we have reference material
    cache_name = None
    if use_cache and reference:
        print(f"Generating with {model_arg} ({model})...")
        cache_name = get_or_create_cache(client, model, system_prompt, reference)

    if not cache_name:
        print(f"Generating with {model_arg} ({model}), no cache...")

    # Build the user message
    if cache_name:
        # Reference and system prompt are in the cache — just send the prompt
        user_message = f"Create a shader for: {prompt}"
    else:
        # No cache — include reference inline
        user_parts = []
        if reference:
            user_parts.append(
                "<reference_shaders>\n"
                "Use these curated shader examples as reference for techniques and patterns. "
                "Do not copy them directly — synthesize the techniques to match the prompt.\n\n"
                + reference
                + "\n</reference_shaders>\n\n"
            )
        user_parts.append(f"Create a shader for: {prompt}")
        user_message = "".join(user_parts)

    # Build generation config
    gen_config = {}
    gen_config["temperature"] = 0.7
    gen_config["max_output_tokens"] = 16384

    if cache_name:
        gen_config["cached_content"] = cache_name
    else:
        gen_config["system_instruction"] = system_prompt

    if thinking_budget is not None:
        gen_config["thinking_config"] = genai.types.ThinkingConfig(
            thinking_budget=thinking_budget,
        )

    response = client.models.generate_content(
        model=model,
        contents=user_message,
        config=genai.types.GenerateContentConfig(**gen_config),
    )

    # Log token usage
    if response.usage_metadata:
        meta = response.usage_metadata
        parts = [f"tokens: {meta.total_token_count} total"]
        if meta.cached_content_token_count:
            parts.append(f"{meta.cached_content_token_count} cached")
        if hasattr(meta, "thoughts_token_count") and meta.thoughts_token_count:
            parts.append(f"{meta.thoughts_token_count} thinking")
        parts.append(f"{meta.candidates_token_count} output")
        print(f"  Usage: {', '.join(parts)}")

    if response.text is None:
        # Check for blocking/filtering
        if response.candidates:
            reason = response.candidates[0].finish_reason
            print(f"Warning: Empty response (finish_reason={reason})")
        print("Error: Model returned empty response. The reference context may exceed "
              "the model's input limit on the free tier. Try with --no-reference or "
              "set GEMINI_PAID_API_KEY.", file=sys.stderr)
        sys.exit(1)

    return extract_glsl(response.text)


def main():
    preset_help = ", ".join(f"{k} ({v[0]})" for k, v in MODEL_PRESETS.items())
    parser = argparse.ArgumentParser(
        description="Generate GLSL shaders from natural language prompts"
    )
    parser.add_argument("prompt", nargs="?", help="Natural language description of the shader")
    parser.add_argument("-o", "--output", type=str, help="Output filename (saved in output/)")
    parser.add_argument("--stdout", action="store_true", help="Print GLSL to stdout only")
    parser.add_argument("--preview", action="store_true", help="Open preview window after generation")
    parser.add_argument("--no-reference", action="store_true", help="Skip loading reference corpus")
    parser.add_argument("--no-cache", action="store_true", help="Disable context caching")
    parser.add_argument("--enrich", action="store_true",
                        help="Enrich a simple prompt into a rich one")
    parser.add_argument("--random-prompt", action="store_true",
                        help="Generate a random creative shader prompt")
    parser.add_argument("--random", action="store_true",
                        help="Generate a random prompt, then generate a shader from it")
    parser.add_argument(
        "--model", type=str, default=DEFAULT_PRESET,
        help=f"Model preset or Gemini model ID. Presets: {preset_help} (default: {DEFAULT_PRESET})",
    )
    args = parser.parse_args()

    # Handle prompt-only modes first
    if args.random_prompt:
        model_name = os.getenv("OLLAMA_MODEL", "shadertoy-qwen3")
        result = generate_prompt_local(model_name=model_name)
        print(result)
        return

    if args.enrich:
        if args.prompt:
            prompt = args.prompt
        elif not sys.stdin.isatty():
            prompt = sys.stdin.read().strip()
        else:
            print("Error: --enrich requires a prompt to enrich.")
            sys.exit(1)
        model_name = os.getenv("OLLAMA_MODEL", "shadertoy-qwen3")
        result = generate_prompt_local(prompt, enrich=True, model_name=model_name)
        print(result)
        return

    if args.random:
        model_name = os.getenv("OLLAMA_MODEL", "shadertoy-qwen3")
        prompt = generate_prompt_local(model_name=model_name)
        print(f"Generated prompt: {prompt}\n")
        # Fall through to generate shader from this prompt
    else:
        # Read prompt from argument or stdin
        if args.prompt:
            prompt = args.prompt
        elif not sys.stdin.isatty():
            prompt = sys.stdin.read().strip()
        else:
            print("Error: No prompt provided. Pass as argument or pipe via stdin.")
            parser.print_help()
            sys.exit(1)

    if not prompt:
        print("Error: Empty prompt.")
        sys.exit(1)

    # Generate shader
    glsl_code = generate(
        prompt,
        args.model,
        use_reference=not args.no_reference,
        use_cache=not args.no_cache,
    )

    if args.stdout:
        print(glsl_code)
        return

    # Save to file
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.output:
        filename = args.output
    else:
        filename = slugify(prompt) + ".glsl"

    output_path = OUTPUT_DIR / filename
    output_path.write_text(glsl_code)
    print(f"Saved to {output_path}")

    # Print the shader
    print("\n--- Generated GLSL ---")
    print(glsl_code)
    print("--- End ---\n")

    # Preview
    if args.preview:
        print("Opening preview...")
        from preview import preview_code
        preview_code(glsl_code)


if __name__ == "__main__":
    main()
