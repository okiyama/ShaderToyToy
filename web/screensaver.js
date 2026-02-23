/**
 * Screensaver mode — continuously generates prompts → shaders → smooth crossfade transitions.
 *
 * Pipeline (async, runs during shader display):
 *   generatePrompt() → generateShader(prompt) → compileToInactive(glsl) → wait → startTransition()
 *
 * Timing:
 *   Display each shader: 45-75 seconds (randomized)
 *   Pre-generation starts ~30s into current display
 *   Crossfade: 3 seconds
 *   On compile failure: retry with new prompt (up to 3 attempts)
 */

import { ScreensaverRenderer } from './screensaver-renderer.js';

// Known-good fallback shaders — displayed while first generation runs
const FALLBACK_SHADERS = [
    {
        prompt: 'cosmic nebula flowing with stardust',
        code: `void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (2.0 * fragCoord - iResolution.xy) / iResolution.y;
    float t = iTime * 0.05;

    float hash21(vec2 p) {
        p = fract(p * vec2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
    }

    // Inline noise
    vec2 i = floor(uv * 3.0 + t), f = fract(uv * 3.0 + t);
    f = f * f * (3.0 - 2.0 * f);
    float n = mix(mix(hash21(i), hash21(i+vec2(1,0)), f.x),
                  mix(hash21(i+vec2(0,1)), hash21(i+vec2(1,1)), f.x), f.y);

    vec3 col = 0.5 + 0.5 * cos(6.28318 * (n * 1.5 + t * 0.3 + vec3(0.0, 0.1, 0.2)));
    col *= 0.8 + 0.2 * n;
    fragColor = vec4(pow(col, vec3(1.0/2.2)), 1.0);
}`,
    },
    {
        prompt: 'liquid light pooling and flowing',
        code: `void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (2.0 * fragCoord - iResolution.xy) / iResolution.y;
    float t = iTime * 0.08;

    vec2 p = uv;
    float v = 0.0;
    for (int i = 0; i < 5; i++) {
        float fi = float(i);
        p = vec2(sin(p.y * 2.1 + t + fi), cos(p.x * 1.9 + t * 1.1 + fi)) * 1.1;
        v += sin(p.x + p.y + t * 0.5) * (0.5 / (1.0 + fi));
    }

    v = v * 0.5 + 0.5;
    vec3 col = 0.5 + 0.5 * cos(6.28318 * (v + t * 0.1 + vec3(0.0, 0.15, 0.3)));
    col = pow(col, vec3(1.0/2.2));
    fragColor = vec4(col, 1.0);
}`,
    },
];

export class Screensaver {
    constructor(canvas, backend, callbacks = {}) {
        this.canvas = canvas;
        this.backend = backend;
        this.callbacks = callbacks; // { onPrompt, onGenerating, onError, onTransition }
        this.renderer = null;
        this.active = false;

        // Config
        this.minDisplayTime = 45;
        this.maxDisplayTime = 75;
        this.pregenLeadTime = 30; // Start generating next shader this many seconds in
        this.crossfadeDuration = 3;
        this.maxRetries = 3;

        // State
        this._currentPrompt = '';
        this._nextReady = false;
        this._generating = false;
        this._displayTimer = null;
        this._pregenTimer = null;
    }

    async start() {
        if (this.active) return;
        this.active = true;

        // Create screensaver renderer (separate from main ShaderRenderer)
        this.renderer = new ScreensaverRenderer(this.canvas);
        this.renderer.start();

        // Load a fallback shader immediately
        const fallback = FALLBACK_SHADERS[Math.floor(Math.random() * FALLBACK_SHADERS.length)];
        this.renderer.compileToInactive(fallback.code);
        this._currentPrompt = fallback.prompt;
        this._notify('onPrompt', fallback.prompt);

        // Start generating the first real shader
        this._schedulePregen(2); // Start after 2 seconds
        this._scheduleDisplay(this._randomDisplayTime());
    }

    stop() {
        this.active = false;
        this._clearTimers();
        if (this.renderer) {
            this.renderer.stop();
            this.renderer.destroy();
            this.renderer = null;
        }
    }

    _randomDisplayTime() {
        return this.minDisplayTime + Math.random() * (this.maxDisplayTime - this.minDisplayTime);
    }

    _scheduleDisplay(seconds) {
        this._clearTimer('_displayTimer');
        this._displayTimer = setTimeout(() => {
            if (!this.active) return;
            this._tryTransition();
        }, seconds * 1000);
    }

    _schedulePregen(seconds) {
        this._clearTimer('_pregenTimer');
        this._pregenTimer = setTimeout(() => {
            if (!this.active) return;
            this._generateNext();
        }, seconds * 1000);
    }

    _clearTimer(name) {
        if (this[name]) {
            clearTimeout(this[name]);
            this[name] = null;
        }
    }

    _clearTimers() {
        this._clearTimer('_displayTimer');
        this._clearTimer('_pregenTimer');
    }

    async _generateNext() {
        if (!this.active || this._generating || this._nextReady) return;
        this._generating = true;
        this._notify('onGenerating', true);

        for (let attempt = 0; attempt < this.maxRetries; attempt++) {
            if (!this.active) break;

            try {
                // Generate a random prompt
                const prompt = await this.backend.generatePrompt();
                if (!this.active) break;

                // Generate shader from that prompt
                const glsl = await this.backend.generateShader(prompt);
                if (!this.active) break;

                // Compile into inactive slot
                const result = this.renderer.compileToInactive(glsl);
                if (result.success) {
                    this._nextPrompt = prompt;
                    this._nextReady = true;
                    this._generating = false;
                    this._notify('onGenerating', false);
                    return;
                }

                console.warn(`Screensaver: compile failed (attempt ${attempt + 1}):`, result.error);
            } catch (e) {
                console.warn(`Screensaver: generation failed (attempt ${attempt + 1}):`, e.message);
            }
        }

        // All retries failed — use fallback
        this._generating = false;
        this._notify('onGenerating', false);
        this._notify('onError', 'Generation failed, using fallback');

        const fallback = FALLBACK_SHADERS[Math.floor(Math.random() * FALLBACK_SHADERS.length)];
        this.renderer.compileToInactive(fallback.code);
        this._nextPrompt = fallback.prompt;
        this._nextReady = true;
    }

    _tryTransition() {
        if (!this.active) return;

        if (this._nextReady && !this.renderer.isTransitioning) {
            // Start crossfade
            this.renderer.startTransition(this.crossfadeDuration);
            this._currentPrompt = this._nextPrompt;
            this._nextReady = false;
            this._notify('onTransition', this._currentPrompt);
            this._notify('onPrompt', this._currentPrompt);

            // Schedule next display + pre-generation
            const displayTime = this._randomDisplayTime();
            this._scheduleDisplay(displayTime);
            this._schedulePregen(Math.min(this.pregenLeadTime, displayTime - 5));
        } else if (this._generating) {
            // Still generating — check again in 2 seconds
            this._scheduleDisplay(2);
        } else {
            // Nothing ready and not generating — start generating now
            this._generateNext();
            this._scheduleDisplay(5);
        }
    }

    _notify(event, data) {
        if (this.callbacks[event]) {
            try { this.callbacks[event](data); } catch {}
        }
    }
}
