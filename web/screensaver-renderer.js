/**
 * Dual-FBO crossfade renderer for smooth shader transitions.
 *
 * Two shader "slots" (A and B), each rendering to its own FBO+texture.
 * During transitions, both render every frame and a blend shader mixes them.
 * When not transitioning, only the active slot renders directly to screen.
 */

import { VERT_SRC, wrapShader } from './shader-renderer.js';

const BLEND_FRAG = `#version 300 es
precision highp float;
uniform sampler2D uTexA;
uniform sampler2D uTexB;
uniform float uMix;
out vec4 fragColor;
void main() {
    vec2 uv = gl_FragCoord.xy / vec2(textureSize(uTexA, 0));
    vec4 a = texture(uTexA, uv);
    vec4 b = texture(uTexB, uv);
    fragColor = mix(a, b, uMix);
}`;

class ShaderSlot {
    constructor(gl) {
        this.gl = gl;
        this.program = null;
        this.uniforms = {};
        this.fbo = null;
        this.texture = null;
        this.startTime = performance.now() / 1000;
        this.frame = 0;
        this.width = 0;
        this.height = 0;
    }

    createFBO(width, height) {
        const gl = this.gl;

        // Clean up old FBO
        if (this.fbo) gl.deleteFramebuffer(this.fbo);
        if (this.texture) gl.deleteTexture(this.texture);

        this.width = width;
        this.height = height;

        this.texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, this.texture);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

        this.fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.texture, 0);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    compile(code) {
        const gl = this.gl;

        if (this.program) {
            gl.deleteProgram(this.program);
            this.program = null;
        }

        try {
            const fragSrc = wrapShader(code);
            const vert = this._compileShader(gl.VERTEX_SHADER, VERT_SRC);
            const frag = this._compileShader(gl.FRAGMENT_SHADER, fragSrc);

            const prog = gl.createProgram();
            gl.attachShader(prog, vert);
            gl.attachShader(prog, frag);
            gl.linkProgram(prog);

            if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
                const err = gl.getProgramInfoLog(prog);
                gl.deleteProgram(prog);
                return { success: false, error: err };
            }

            this.program = prog;
            this.uniforms = {
                iResolution: gl.getUniformLocation(prog, 'iResolution'),
                iTime: gl.getUniformLocation(prog, 'iTime'),
                iTimeDelta: gl.getUniformLocation(prog, 'iTimeDelta'),
                iFrame: gl.getUniformLocation(prog, 'iFrame'),
                iMouse: gl.getUniformLocation(prog, 'iMouse'),
                iDate: gl.getUniformLocation(prog, 'iDate'),
            };

            this.startTime = performance.now() / 1000;
            this.frame = 0;

            return { success: true };
        } catch (e) {
            return { success: false, error: e.message };
        }
    }

    renderToFBO(quadBuffer, dt) {
        if (!this.program) return;
        const gl = this.gl;

        gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
        gl.viewport(0, 0, this.width, this.height);
        gl.useProgram(this.program);

        this._setUniforms(dt);

        gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
        const posLoc = gl.getAttribLocation(this.program, 'a_position');
        gl.enableVertexAttribArray(posLoc);
        gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.TRIANGLES, 0, 6);

        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        this.frame++;
    }

    renderDirect(quadBuffer, width, height, dt) {
        if (!this.program) return;
        const gl = this.gl;

        gl.viewport(0, 0, width, height);
        gl.useProgram(this.program);

        this._setUniforms(dt);

        gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
        const posLoc = gl.getAttribLocation(this.program, 'a_position');
        gl.enableVertexAttribArray(posLoc);
        gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    _setUniforms(dt) {
        const gl = this.gl;
        const now = performance.now() / 1000;
        const u = this.uniforms;

        if (u.iResolution) gl.uniform3f(u.iResolution, this.width, this.height, 1);
        if (u.iTime) gl.uniform1f(u.iTime, now - this.startTime);
        if (u.iTimeDelta) gl.uniform1f(u.iTimeDelta, dt);
        if (u.iFrame) gl.uniform1i(u.iFrame, this.frame);
        if (u.iMouse) gl.uniform4f(u.iMouse, 0, 0, 0, 0);
        if (u.iDate) {
            const d = new Date();
            gl.uniform4f(u.iDate,
                d.getFullYear(), d.getMonth(), d.getDate(),
                d.getHours() * 3600 + d.getMinutes() * 60 + d.getSeconds());
        }
    }

    _compileShader(type, src) {
        const gl = this.gl;
        const shader = gl.createShader(type);
        gl.shaderSource(shader, src);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            const err = gl.getShaderInfoLog(shader);
            gl.deleteShader(shader);
            throw new Error(err);
        }
        return shader;
    }

    destroy() {
        const gl = this.gl;
        if (this.program) gl.deleteProgram(this.program);
        if (this.fbo) gl.deleteFramebuffer(this.fbo);
        if (this.texture) gl.deleteTexture(this.texture);
    }
}

export class ScreensaverRenderer {
    constructor(canvas) {
        this.canvas = canvas;
        this.gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: false });
        if (!this.gl) throw new Error('WebGL2 not available');

        const gl = this.gl;

        // Fullscreen quad
        this._quadBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this._quadBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
            -1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1,
        ]), gl.STATIC_DRAW);

        // Two shader slots
        this.slotA = new ShaderSlot(gl);
        this.slotB = new ShaderSlot(gl);
        this.activeSlot = null;   // Currently displaying
        this.inactiveSlot = null; // Waiting/pre-compiled

        // Blend shader (compiled once)
        this._blendProgram = this._compileBlendShader();
        this._blendUniforms = {
            uTexA: gl.getUniformLocation(this._blendProgram, 'uTexA'),
            uTexB: gl.getUniformLocation(this._blendProgram, 'uTexB'),
            uMix: gl.getUniformLocation(this._blendProgram, 'uMix'),
        };

        // Transition state
        this.isTransitioning = false;
        this._transitionStart = 0;
        this._transitionDuration = 3;
        this._transitionProgress = 0;

        // Timing
        this._shaderSetTime = 0; // When current active shader was set
        this._lastTime = performance.now() / 1000;
        this._animating = false;
        this._rafId = null;

        // Resize
        this._resizeObserver = new ResizeObserver(() => this._resize());
        this._resizeObserver.observe(canvas);
        this._resize();
    }

    _compileBlendShader() {
        const gl = this.gl;
        const vert = gl.createShader(gl.VERTEX_SHADER);
        gl.shaderSource(vert, VERT_SRC);
        gl.compileShader(vert);

        const frag = gl.createShader(gl.FRAGMENT_SHADER);
        gl.shaderSource(frag, BLEND_FRAG);
        gl.compileShader(frag);

        const prog = gl.createProgram();
        gl.attachShader(prog, vert);
        gl.attachShader(prog, frag);
        gl.linkProgram(prog);
        return prog;
    }

    _resize() {
        const rect = this.canvas.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        const w = Math.floor(rect.width * dpr);
        const h = Math.floor(rect.height * dpr);
        this.canvas.width = w;
        this.canvas.height = h;

        // Resize FBOs
        this.slotA.createFBO(w, h);
        this.slotB.createFBO(w, h);
    }

    /**
     * Compile a shader into the inactive slot, ready for transition.
     */
    compileToInactive(glslCode) {
        if (!this.inactiveSlot) {
            // First shader — set both slots, use slotA as active
            this.activeSlot = this.slotA;
            this.inactiveSlot = this.slotB;
            const result = this.activeSlot.compile(glslCode);
            this._shaderSetTime = performance.now() / 1000;
            return result;
        }
        return this.inactiveSlot.compile(glslCode);
    }

    /**
     * Begin crossfade transition from active to inactive slot.
     */
    startTransition(duration = 3) {
        if (!this.activeSlot || !this.inactiveSlot?.program) return;
        this.isTransitioning = true;
        this._transitionStart = performance.now() / 1000;
        this._transitionDuration = duration;
        this._transitionProgress = 0;
    }

    /** How long (seconds) the current shader has been displaying. */
    get activeTime() {
        return performance.now() / 1000 - this._shaderSetTime;
    }

    start() {
        if (this._animating) return;
        this._animating = true;
        this._lastTime = performance.now() / 1000;
        this._render();
    }

    stop() {
        this._animating = false;
        if (this._rafId) {
            cancelAnimationFrame(this._rafId);
            this._rafId = null;
        }
    }

    clear() {
        const gl = this.gl;
        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        gl.clearColor(0, 0, 0, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
    }

    _render() {
        if (!this._animating) return;
        this._rafId = requestAnimationFrame(() => this._render());

        const now = performance.now() / 1000;
        const dt = now - this._lastTime;
        this._lastTime = now;

        const gl = this.gl;
        const w = this.canvas.width;
        const h = this.canvas.height;

        if (this.isTransitioning && this.activeSlot?.program && this.inactiveSlot?.program) {
            // Smoothstep easing
            const t = Math.min(1, (now - this._transitionStart) / this._transitionDuration);
            this._transitionProgress = t * t * (3 - 2 * t);

            // Render both slots to their FBOs
            this.activeSlot.renderToFBO(this._quadBuffer, dt);
            this.inactiveSlot.renderToFBO(this._quadBuffer, dt);

            // Blend to screen
            gl.viewport(0, 0, w, h);
            gl.useProgram(this._blendProgram);

            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, this.activeSlot.texture);
            gl.uniform1i(this._blendUniforms.uTexA, 0);

            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_2D, this.inactiveSlot.texture);
            gl.uniform1i(this._blendUniforms.uTexB, 1);

            gl.uniform1f(this._blendUniforms.uMix, this._transitionProgress);

            gl.bindBuffer(gl.ARRAY_BUFFER, this._quadBuffer);
            const posLoc = gl.getAttribLocation(this._blendProgram, 'a_position');
            gl.enableVertexAttribArray(posLoc);
            gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);
            gl.drawArrays(gl.TRIANGLES, 0, 6);

            // Transition complete
            if (t >= 1) {
                this.isTransitioning = false;
                // Swap slots — inactive becomes active
                const temp = this.activeSlot;
                this.activeSlot = this.inactiveSlot;
                this.inactiveSlot = temp;
                this._shaderSetTime = now;

                // Clean up old program from now-inactive slot
                if (this.inactiveSlot.program) {
                    gl.deleteProgram(this.inactiveSlot.program);
                    this.inactiveSlot.program = null;
                }
            }
        } else if (this.activeSlot?.program) {
            // No transition — render active directly to screen
            this.activeSlot.renderDirect(this._quadBuffer, w, h, dt);
        } else {
            // Nothing to render
            gl.viewport(0, 0, w, h);
            gl.clearColor(0, 0, 0, 1);
            gl.clear(gl.COLOR_BUFFER_BIT);
        }
    }

    destroy() {
        this.stop();
        if (this._resizeObserver) this._resizeObserver.disconnect();
        this.slotA.destroy();
        this.slotB.destroy();
        if (this._blendProgram) this.gl.deleteProgram(this._blendProgram);
    }
}
