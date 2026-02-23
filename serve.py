#!/usr/bin/env python3
"""Local HTTP server for ShaderToyToy — serves web frontend + proxies to Ollama.

Provides the same shader generation experience as the deployed WASM version,
but uses local Ollama for much faster generation (~3-10s vs ~15-40s).

Usage:
  python serve.py                    # Start on localhost:8000
  python serve.py --port 9000        # Custom port
  python serve.py --fullscreen       # Open browser in kiosk/fullscreen mode
"""

import argparse
import json
import os
import sys
import webbrowser
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv()

PROJECT_DIR = Path(__file__).parent
WEB_DIR = PROJECT_DIR / "web"


class ShaderToyHandler(SimpleHTTPRequestHandler):
    """Serves web/ files and proxies /api/* to Ollama via generate.py."""

    def __init__(self, *args, ollama_model=None, **kwargs):
        self.ollama_model = ollama_model or os.getenv("OLLAMA_MODEL", "shadertoy-qwen3")
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def do_GET(self):
        if self.path == '/api/health':
            self._json_response({"status": "ok", "model": self.ollama_model})
            return
        super().do_GET()

    def do_POST(self):
        if self.path == '/api/generate':
            self._handle_generate()
        elif self.path == '/api/enrich':
            self._handle_enrich()
        elif self.path == '/api/random-prompt':
            self._handle_random_prompt()
        else:
            self.send_error(404)

    def _read_body(self) -> dict:
        length = int(self.headers.get('Content-Length', 0))
        if length:
            return json.loads(self.rfile.read(length))
        return {}

    def _json_response(self, data: dict, status: int = 200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)

    def _json_error(self, message: str, status: int = 500):
        self._json_response({"error": message}, status)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def _handle_generate(self):
        try:
            body = self._read_body()
            prompt = body.get("prompt", "").strip()
            if not prompt:
                self._json_error("Missing prompt", 400)
                return

            from generate import generate_local, extract_glsl
            glsl = generate_local(prompt, self.ollama_model)
            self._json_response({"glsl": glsl, "prompt": prompt})

        except SystemExit:
            self._json_error("Generation failed (Ollama not running?)")
        except Exception as e:
            self._json_error(str(e))

    def _handle_enrich(self):
        try:
            body = self._read_body()
            prompt = body.get("prompt", "").strip()
            if not prompt:
                self._json_error("Missing prompt", 400)
                return

            from generate import generate_prompt_local
            enriched = generate_prompt_local(prompt, enrich=True, model_name=self.ollama_model)
            self._json_response({"prompt": enriched})

        except SystemExit:
            self._json_error("Enrichment failed (Ollama not running?)")
        except Exception as e:
            self._json_error(str(e))

    def _handle_random_prompt(self):
        try:
            from generate import generate_prompt_local
            prompt = generate_prompt_local(model_name=self.ollama_model)
            self._json_response({"prompt": prompt})

        except SystemExit:
            self._json_error("Prompt generation failed (Ollama not running?)")
        except Exception as e:
            self._json_error(str(e))

    def log_message(self, format, *args):
        # Quieter logging — skip static file requests
        path = args[0].split()[1] if args else ""
        if path.startswith("/api/"):
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description="Local ShaderToyToy server")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    parser.add_argument("--host", type=str, default="localhost", help="Host (default: localhost)")
    parser.add_argument("--fullscreen", action="store_true", help="Open in kiosk/fullscreen mode")
    parser.add_argument("--no-open", action="store_true", help="Don't auto-open browser")
    parser.add_argument("--model", type=str, help="Ollama model name (default: from env or shadertoy-qwen3)")
    args = parser.parse_args()

    if not WEB_DIR.exists():
        print(f"Error: Web directory not found at {WEB_DIR}")
        sys.exit(1)

    model = args.model or os.getenv("OLLAMA_MODEL", "shadertoy-qwen3")
    handler = partial(ShaderToyHandler, ollama_model=model)

    server = HTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}"

    print(f"ShaderToyToy server running at {url}")
    print(f"Ollama model: {model}")
    print(f"Serving web files from: {WEB_DIR}")
    print("Press Ctrl+C to stop\n")

    if not args.no_open:
        if args.fullscreen:
            # Try Chrome kiosk mode first, fall back to regular browser
            import subprocess
            chrome_names = ["google-chrome", "chrome", "chromium-browser", "chromium"]
            opened = False
            for name in chrome_names:
                try:
                    subprocess.Popen([name, f"--kiosk", url],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    opened = True
                    break
                except FileNotFoundError:
                    continue
            if not opened:
                webbrowser.open(url)
        else:
            webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
