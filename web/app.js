/**
 * ShaderToyToy — In-browser AI shader generation.
 *
 * Uses Backend abstraction to work with either:
 *   - Local mode: serve.py + Ollama (fast, no download)
 *   - WASM mode: Transformers.js + WebGPU (standalone, ~1.1GB download)
 *
 * Includes screensaver mode for continuous shader generation with crossfade transitions.
 */

import { ShaderRenderer } from './shader-renderer.js';
import { createBackend } from './backend.js';
import { Screensaver } from './screensaver.js';

// ---- State ----

let backend = null;
let renderer = null;
let screensaver = null;
let generating = false;
let screensaverActive = false;

// ---- DOM Elements ----

const canvas = document.getElementById('shaderCanvas');
const promptInput = document.getElementById('promptInput');
const generateBtn = document.getElementById('generateBtn');
const screensaverBtn = document.getElementById('screensaverBtn');
const enrichCheckbox = document.getElementById('enrichCheckbox');
const statusBadge = document.getElementById('statusBadge');
const overlayMessage = document.getElementById('overlayMessage');
const canvasOverlay = document.getElementById('canvasOverlay');
const progressBar = document.getElementById('progressBar');
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');
const errorBanner = document.getElementById('errorBanner');
const shaderMeta = document.getElementById('shaderMeta');
const screensaverOverlay = document.getElementById('screensaverOverlay');
const screensaverPrompt = document.getElementById('screensaverPrompt');
const screensaverDot = document.getElementById('screensaverDot');

// ---- Initialization ----

async function init() {
    // Check WebGPU support (needed for WASM mode)
    const hasWebGPU = !!navigator.gpu;

    // Initialize shader renderer
    try {
        renderer = new ShaderRenderer(canvas);
        renderer.clear();
        renderer.start();
    } catch (e) {
        showError(`WebGL2 initialization failed: ${e.message}`);
        return;
    }

    // Detect backend
    setStatus('Detecting...', 'loading');
    backend = await createBackend();

    if (backend.type === 'local') {
        // Local mode — ready immediately
        setStatus('Ready (local)', 'ready');
        canvasOverlay.style.display = 'none';
        promptInput.disabled = false;
        generateBtn.disabled = false;
        screensaverBtn.disabled = false;
        promptInput.focus();
    } else {
        // WASM mode — need WebGPU and model download
        if (!hasWebGPU) {
            showError('WebGPU is not supported in this browser. Use Chrome 113+ or Edge 113+, or run python serve.py for local mode.');
            setStatus('No WebGPU', 'error');
            overlayMessage.innerHTML = `
                <p>WebGPU is required for in-browser AI inference.</p>
                <p style="margin-top:8px">Alternative: run <code>python serve.py</code> for local mode</p>
                <p style="margin-top:8px"><a href="https://caniuse.com/webgpu">Check browser support</a></p>
            `;
            return;
        }

        setStatus('Loading model...', 'loading');
        showProgress('Downloading model (first time only)...', 0);

        try {
            await backend.load((progress) => {
                if (progress.status === 'downloading' || progress.status === 'progress') {
                    showProgress(`Downloading: ${progress.file || 'model'}`, progress.progress || 0);
                } else if (progress.status === 'ready') {
                    hideProgress();
                }
            });

            setStatus('Ready', 'ready');
            hideProgress();
            canvasOverlay.style.display = 'none';
            promptInput.disabled = false;
            generateBtn.disabled = false;
            screensaverBtn.disabled = false;
            promptInput.focus();

        } catch (e) {
            console.error('Model loading failed:', e);
            setStatus('Load failed', 'error');
            showError(`Failed to load model: ${e.message}`);
            overlayMessage.innerHTML = `
                <p>Failed to load the AI model.</p>
                <p style="margin-top:8px;font-size:0.85em;color:#888">${e.message}</p>
                <p style="margin-top:12px">
                    <button onclick="location.reload()" style="background:#6a9fff;color:#000;border:none;
                        padding:8px 20px;border-radius:6px;cursor:pointer;font-size:0.9em">Retry</button>
                </p>
            `;
        }
    }
}

// ---- Shader Generation ----

async function generateShader() {
    const prompt = promptInput.value.trim();
    if (!prompt || !backend || generating) return;

    generating = true;
    generateBtn.disabled = true;
    generateBtn.textContent = 'Generating...';
    setStatus('Generating...', 'loading');
    hideError();
    showProgress('Generating shader...', -1);

    try {
        // Optionally enrich the prompt first
        let finalPrompt = prompt;
        if (enrichCheckbox && enrichCheckbox.checked) {
            showProgress('Enriching prompt...', -1);
            finalPrompt = await backend.enrichPrompt(prompt);
        }

        showProgress('Generating shader...', -1);
        const startTime = performance.now();
        const glsl = await backend.generateShader(finalPrompt);
        const elapsed = ((performance.now() - startTime) / 1000).toFixed(1);

        // Compile and render
        const result = renderer.setShader(glsl);
        if (!result.success) {
            throw new Error(`Shader compilation failed: ${result.error}`);
        }

        canvasOverlay.style.display = 'none';
        setStatus('Ready', 'ready');

        const lines = glsl.split('\n').length;
        shaderMeta.textContent = `${lines} lines | ${elapsed}s`;
        shaderMeta.style.display = 'block';

    } catch (e) {
        console.error('Generation failed:', e);
        showError(e.message);
        setStatus('Ready', 'ready');
    } finally {
        generating = false;
        generateBtn.disabled = false;
        generateBtn.textContent = 'Generate';
        hideProgress();
    }
}

window.generateShader = generateShader;

// ---- Screensaver Mode ----

function enterScreensaver() {
    if (!backend || screensaverActive) return;
    screensaverActive = true;

    // Stop the normal renderer
    renderer.stop();

    // Enter fullscreen
    document.documentElement.requestFullscreen?.().catch(() => {});

    // Show screensaver overlay
    screensaverOverlay.style.display = 'flex';
    canvas.classList.add('screensaver-active');

    // Create screensaver
    screensaver = new Screensaver(canvas, backend, {
        onPrompt: (prompt) => {
            screensaverPrompt.textContent = prompt;
            screensaverPrompt.classList.add('visible');
            // Fade out after 8 seconds
            setTimeout(() => {
                if (screensaverActive) screensaverPrompt.classList.remove('visible');
            }, 8000);
        },
        onGenerating: (isGenerating) => {
            screensaverDot.classList.toggle('visible', isGenerating);
        },
        onError: (msg) => {
            console.warn('Screensaver:', msg);
        },
        onTransition: () => {
            // Prompt text fades out before transition
            screensaverPrompt.classList.remove('visible');
        },
    });

    screensaver.start();
}

function exitScreensaver() {
    if (!screensaverActive) return;
    screensaverActive = false;

    if (screensaver) {
        screensaver.stop();
        screensaver = null;
    }

    // Exit fullscreen
    if (document.fullscreenElement) {
        document.exitFullscreen?.().catch(() => {});
    }

    // Hide overlay
    screensaverOverlay.style.display = 'none';
    canvas.classList.remove('screensaver-active');

    // Restart normal renderer
    renderer.start();
}

window.enterScreensaver = enterScreensaver;
window.exitScreensaver = exitScreensaver;

// ---- UI Helpers ----

function setStatus(text, type) {
    statusBadge.textContent = text;
    statusBadge.className = `status-badge ${type || ''}`;
}

function showProgress(text, pct) {
    progressBar.classList.add('visible');
    progressText.textContent = text;
    if (pct < 0) {
        progressFill.style.width = '100%';
        progressFill.style.opacity = '0.3';
        progressFill.style.animation = 'pulse 1.5s ease-in-out infinite';
    } else {
        progressFill.style.width = `${Math.round(pct)}%`;
        progressFill.style.opacity = '1';
        progressFill.style.animation = 'none';
    }
}

function hideProgress() {
    progressBar.classList.remove('visible');
}

function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.add('visible');
}

function hideError() {
    errorBanner.classList.remove('visible');
}

// ---- Event Listeners ----

promptInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        generateShader();
    }
});

// Escape exits screensaver
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && screensaverActive) {
        exitScreensaver();
    }
});

// Fullscreen change (e.g. user presses Escape via browser)
document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement && screensaverActive) {
        exitScreensaver();
    }
});

// ---- Start ----

init();
