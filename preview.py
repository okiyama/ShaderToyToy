#!/usr/bin/env python3
"""Local shader preview using wgpu-shadertoy.

Usage:
  python preview.py output/my_shader.glsl
  python preview.py --code "void mainImage(out vec4 O, in vec2 U){ O = vec4(U/iResolution.xy, 0, 1); }"
"""

import argparse
import sys
from pathlib import Path

from wgpu_shadertoy import Shadertoy


def preview_file(filepath: str, resolution: tuple[int, int] = (800, 600)):
    """Preview a shader from a .glsl file."""
    path = Path(filepath)
    if not path.exists():
        print(f"Error: File not found: {filepath}")
        sys.exit(1)

    code = path.read_text()
    print(f"Previewing {path.name} ({len(code.splitlines())} lines)")
    preview_code(code, resolution)


def preview_code(code: str, resolution: tuple[int, int] = (800, 600)):
    """Preview a shader from a code string."""
    shader = Shadertoy(code, resolution=resolution)
    shader.show()


def main():
    parser = argparse.ArgumentParser(description="Preview GLSL shaders locally")
    parser.add_argument("file", nargs="?", help="Path to .glsl file")
    parser.add_argument("--code", type=str, help="Inline GLSL code to preview")
    parser.add_argument("--resolution", type=str, default="800x600",
                        help="Window resolution WxH (default: 800x600)")
    args = parser.parse_args()

    # Parse resolution
    try:
        w, h = args.resolution.split("x")
        resolution = (int(w), int(h))
    except ValueError:
        print(f"Error: Invalid resolution format '{args.resolution}'. Use WxH (e.g., 800x600)")
        sys.exit(1)

    if args.code:
        preview_code(args.code, resolution)
    elif args.file:
        preview_file(args.file, resolution)
    elif not sys.stdin.isatty():
        code = sys.stdin.read()
        preview_code(code, resolution)
    else:
        print("Error: Provide a .glsl file path, --code, or pipe GLSL via stdin.")
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
