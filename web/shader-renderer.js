/**
 * WebGL2 shader renderer for Shadertoy-compatible GLSL.
 *
 * Compiles and renders fragment shaders with standard Shadertoy uniforms
 * (iResolution, iTime, iTimeDelta, iFrame, iMouse, iDate).
 */

const VERT_SRC = `#version 300 es
in vec4 a_position;
void main() { gl_Position = a_position; }`;

/**
 * Wrap a Shadertoy mainImage function into a full WebGL2 fragment shader.
 */
function wrapShader(code) {
    return `#version 300 es
precision highp float;
uniform vec3 iResolution;
uniform float iTime;
uniform float iTimeDelta;
uniform int iFrame;
uniform vec4 iMouse;
uniform vec4 iDate;
out vec4 fragColor_out;

${code}

void main() {
    mainImage(fragColor_out, gl_FragCoord.xy);
}`;
}

export { wrapShader, VERT_SRC };

export class ShaderRenderer {
    constructor(canvas) {
        this.canvas = canvas;
        this.gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: false });
        if (!this.gl) {
            throw new Error('WebGL2 not available');
        }

        this.program = null;
        this.uniforms = {};
        this.animating = false;
        this.startTime = performance.now() / 1000;
        this.frame = 0;
        this.mouseX = 0;
        this.mouseY = 0;
        this.mouseDown = false;
        this._rafId = null;

        // Setup fullscreen quad
        this._setupQuad();

        // Mouse tracking
        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            this.mouseX = e.clientX - rect.left;
            this.mouseY = rect.height - (e.clientY - rect.top);
        });
        canvas.addEventListener('mousedown', () => { this.mouseDown = true; });
        canvas.addEventListener('mouseup', () => { this.mouseDown = false; });

        // Resize handling
        this._resizeObserver = new ResizeObserver(() => this._resize());
        this._resizeObserver.observe(canvas);
        this._resize();
    }

    _setupQuad() {
        const gl = this.gl;
        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
            -1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1,
        ]), gl.STATIC_DRAW);
        this._quadBuffer = buf;
    }

    _resize() {
        const rect = this.canvas.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        this.canvas.width = Math.floor(rect.width * dpr);
        this.canvas.height = Math.floor(rect.height * dpr);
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

    /**
     * Compile and set a new shader from Shadertoy mainImage code.
     * Returns { success: true } or { success: false, error: string }.
     */
    setShader(code) {
        const gl = this.gl;

        // Clean up old program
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
                throw new Error(err);
            }

            this.program = prog;

            // Setup vertex attribute
            gl.bindBuffer(gl.ARRAY_BUFFER, this._quadBuffer);
            const posLoc = gl.getAttribLocation(prog, 'a_position');
            gl.enableVertexAttribArray(posLoc);
            gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

            // Cache uniform locations
            this.uniforms = {
                iResolution: gl.getUniformLocation(prog, 'iResolution'),
                iTime: gl.getUniformLocation(prog, 'iTime'),
                iTimeDelta: gl.getUniformLocation(prog, 'iTimeDelta'),
                iFrame: gl.getUniformLocation(prog, 'iFrame'),
                iMouse: gl.getUniformLocation(prog, 'iMouse'),
                iDate: gl.getUniformLocation(prog, 'iDate'),
            };

            // Reset time
            this.startTime = performance.now() / 1000;
            this.frame = 0;

            return { success: true };
        } catch (e) {
            return { success: false, error: e.message };
        }
    }

    /** Start the render loop. */
    start() {
        if (this.animating) return;
        this.animating = true;
        this._lastTime = performance.now() / 1000;
        this._render();
    }

    /** Stop the render loop. */
    stop() {
        this.animating = false;
        if (this._rafId) {
            cancelAnimationFrame(this._rafId);
            this._rafId = null;
        }
    }

    /** Clear the canvas to black. */
    clear() {
        const gl = this.gl;
        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        gl.clearColor(0, 0, 0, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
    }

    _render() {
        if (!this.animating) return;
        this._rafId = requestAnimationFrame(() => this._render());

        if (!this.program) return;

        const gl = this.gl;
        const now = performance.now() / 1000;
        const dt = now - this._lastTime;
        this._lastTime = now;
        this.frame++;

        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        gl.useProgram(this.program);

        const u = this.uniforms;
        if (u.iResolution) gl.uniform3f(u.iResolution, this.canvas.width, this.canvas.height, 1);
        if (u.iTime) gl.uniform1f(u.iTime, now - this.startTime);
        if (u.iTimeDelta) gl.uniform1f(u.iTimeDelta, dt);
        if (u.iFrame) gl.uniform1i(u.iFrame, this.frame);
        if (u.iMouse) {
            gl.uniform4f(u.iMouse,
                this.mouseX, this.mouseY,
                this.mouseDown ? this.mouseX : 0,
                this.mouseDown ? this.mouseY : 0,
            );
        }
        if (u.iDate) {
            const d = new Date();
            gl.uniform4f(u.iDate,
                d.getFullYear(), d.getMonth(), d.getDate(),
                d.getHours() * 3600 + d.getMinutes() * 60 + d.getSeconds(),
            );
        }

        gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    /**
     * Compile a shader without setting it as active. Returns the compiled
     * program and uniform locations, or an error.
     * Used by screensaver-renderer to pre-compile into an inactive slot.
     */
    compileShader(code) {
        const gl = this.gl;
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

            const uniforms = {
                iResolution: gl.getUniformLocation(prog, 'iResolution'),
                iTime: gl.getUniformLocation(prog, 'iTime'),
                iTimeDelta: gl.getUniformLocation(prog, 'iTimeDelta'),
                iFrame: gl.getUniformLocation(prog, 'iFrame'),
                iMouse: gl.getUniformLocation(prog, 'iMouse'),
                iDate: gl.getUniformLocation(prog, 'iDate'),
            };

            return { success: true, program: prog, uniforms };
        } catch (e) {
            return { success: false, error: e.message };
        }
    }

    /** Get the WebGL2 context (for screensaver-renderer sharing). */
    getGL() { return this.gl; }

    /** Get the quad buffer (for screensaver-renderer sharing). */
    getQuadBuffer() { return this._quadBuffer; }

    destroy() {
        this.stop();
        if (this._resizeObserver) {
            this._resizeObserver.disconnect();
        }
        if (this.program) {
            this.gl.deleteProgram(this.program);
        }
    }
}
