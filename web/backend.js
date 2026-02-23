/**
 * Backend abstraction — LocalBackend (serve.py + Ollama) vs WasmBackend (Transformers.js).
 *
 * Auto-detects mode at startup by probing /api/health.
 * Both backends expose the same API for generation, enrichment, and random prompts.
 */

// System prompt (condensed for inference — matches app.js)
const SYSTEM_PROMPT = `You are an expert Shadertoy GLSL programmer. You translate artistic descriptions into beautiful fragment shaders.

Return ONLY a complete GLSL fragment shader inside a single \`\`\`glsl code fence.
- Single-pass, standalone — no iChannel inputs, no external textures
- Use: void mainImage(out vec4 fragColor, in vec2 fragCoord)
- Target 60–150 lines
- ALWAYS animate with iTime
- Apply gamma correction: pow(col, vec3(1.0/2.2))
- Keep self-contained — no #include, no iChannel`;

const PROMPT_SYSTEM_PROMPT = `You are a creative prompt writer for AI-generated Shadertoy GLSL shaders. You craft vivid, evocative natural language descriptions that inspire beautiful generative art.

When asked to ENRICH a prompt: expand it into a rich, specific prompt. Add sensory details, color suggestions, motion qualities. Keep it to 1-2 sentences.
When asked to GENERATE a prompt: create an original, creative shader prompt. Aim for unexpected combinations and synesthetic imagery.

Return ONLY the prompt text — no quotes, no explanation, no preamble.`;

const MODEL_ID = 'julianjocque/shadertoy-qwen3-1.7b';
const MAX_NEW_TOKENS = 600;
const MAX_PROMPT_TOKENS = 128;

function extractGLSL(text) {
    let match = text.match(/```glsl\s*\n([\s\S]*?)```/);
    if (match) return match[1].trim();
    match = text.match(/```\s*\n([\s\S]*?)```/);
    if (match) return match[1].trim();
    match = text.match(/```glsl\s*\n([\s\S]*)/);
    if (match) return match[1].trim();
    match = text.match(/```\s*\n([\s\S]*)/);
    if (match) return match[1].trim();
    if (text.includes('mainImage')) return text.trim();
    return text.trim();
}

/**
 * LocalBackend — proxies to serve.py which calls Ollama.
 */
class LocalBackend {
    constructor() {
        this.type = 'local';
        this.ready = true;
    }

    async generateShader(prompt) {
        const resp = await fetch('/api/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt }),
        });
        const data = await resp.json();
        if (data.error) throw new Error(data.error);
        return data.glsl;
    }

    async enrichPrompt(prompt) {
        const resp = await fetch('/api/enrich', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt }),
        });
        const data = await resp.json();
        if (data.error) throw new Error(data.error);
        return data.prompt;
    }

    async generatePrompt() {
        const resp = await fetch('/api/random-prompt', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
        });
        const data = await resp.json();
        if (data.error) throw new Error(data.error);
        return data.prompt;
    }
}

/**
 * WasmBackend — runs Transformers.js pipeline in-browser.
 */
class WasmBackend {
    constructor() {
        this.type = 'wasm';
        this.pipeline = null;
        this.ready = false;
        this._loadPromise = null;
    }

    async load(progressCallback) {
        if (this._loadPromise) return this._loadPromise;
        this._loadPromise = this._doLoad(progressCallback);
        return this._loadPromise;
    }

    async _doLoad(progressCallback) {
        const { pipeline: createPipeline } = await import(
            'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3'
        );

        if (navigator.storage && navigator.storage.persist) {
            await navigator.storage.persist();
        }

        this.pipeline = await createPipeline('text-generation', MODEL_ID, {
            dtype: 'q4',
            device: 'webgpu',
            progress_callback: progressCallback || (() => {}),
        });

        this.ready = true;
    }

    async generateShader(prompt) {
        if (!this.pipeline) throw new Error('Model not loaded');

        const messages = [
            { role: 'system', content: SYSTEM_PROMPT },
            { role: 'user', content: `Create a shader for: ${prompt}` },
        ];

        const output = await this.pipeline(messages, {
            max_new_tokens: MAX_NEW_TOKENS,
            temperature: 0.7,
            do_sample: true,
            return_full_text: false,
        });

        const text = output[0]?.generated_text ?? '';
        const responseText = typeof text === 'string'
            ? text
            : (Array.isArray(text) ? text.map(m => m.content).join('') : String(text));

        const glsl = extractGLSL(responseText);
        if (!glsl || !glsl.includes('mainImage')) {
            throw new Error('Generated code does not contain a valid mainImage function');
        }
        return glsl;
    }

    async enrichPrompt(prompt) {
        if (!this.pipeline) throw new Error('Model not loaded');

        const messages = [
            { role: 'system', content: PROMPT_SYSTEM_PROMPT },
            { role: 'user', content: `Enrich this prompt: ${prompt}` },
        ];

        const output = await this.pipeline(messages, {
            max_new_tokens: MAX_PROMPT_TOKENS,
            temperature: 0.9,
            do_sample: true,
            return_full_text: false,
        });

        const text = output[0]?.generated_text ?? '';
        return typeof text === 'string'
            ? text.trim()
            : (Array.isArray(text) ? text.map(m => m.content).join('').trim() : String(text).trim());
    }

    async generatePrompt() {
        if (!this.pipeline) throw new Error('Model not loaded');

        const messages = [
            { role: 'system', content: PROMPT_SYSTEM_PROMPT },
            { role: 'user', content: 'Generate a creative shader prompt.' },
        ];

        const output = await this.pipeline(messages, {
            max_new_tokens: MAX_PROMPT_TOKENS,
            temperature: 0.9,
            do_sample: true,
            return_full_text: false,
        });

        const text = output[0]?.generated_text ?? '';
        return typeof text === 'string'
            ? text.trim()
            : (Array.isArray(text) ? text.map(m => m.content).join('').trim() : String(text).trim());
    }
}

/**
 * Detect and create the appropriate backend.
 */
async function createBackend() {
    // Try local server first
    try {
        const resp = await fetch('/api/health', { signal: AbortSignal.timeout(1000) });
        if (resp.ok) {
            console.log('Backend: local (serve.py + Ollama)');
            return new LocalBackend();
        }
    } catch {
        // Not available — fall through
    }

    console.log('Backend: WASM (Transformers.js + WebGPU)');
    return new WasmBackend();
}

export { createBackend, LocalBackend, WasmBackend, extractGLSL };
