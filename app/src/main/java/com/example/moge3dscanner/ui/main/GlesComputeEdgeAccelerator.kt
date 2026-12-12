package com.example.moge3dscanner.ui.main

import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.opengl.GLES30
import android.opengl.GLES31
import android.util.Log
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Optional headless EGL14 + GLES 3.1 compute shader accelerator for 3x3 box-smoothed Sobel
 * edge magnitude extraction on float luminance / normalized temperature grids.
 *
 * All EGL/GLES calls run strictly on a single dedicated GL thread (thread-affine EGL context).
 * On init, executes a deterministic 16x16 GPU-vs-CPU parity self-test (`maxAbsDiff < 1e-2f`);
 * if EGL/GLES 3.1 is unavailable (e.g., JVM unit tests or unsupported drivers) or parity fails,
 * [isAvailable] becomes `false` without throwing and callers transparently use [cpuBoxSmoothedSobel].
 */
class GlesComputeEdgeAccelerator : Closeable {

    @Volatile
    var isAvailable: Boolean = false
        private set

    @Volatile
    var parityMaxAbsDiff: Float = Float.NaN
        private set

    @Volatile
    var glVersionString: String = "unavailable"
        private set

    private val closed = AtomicBoolean(false)
    private val glExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "GlesComputeEdge").apply { isDaemon = true }
    }

    // Owned exclusively by glExecutor thread
    private var eglDisplay: EGLDisplay? = null
    private var eglSurface: EGLSurface? = null
    private var eglContext: EGLContext? = null
    private var programId: Int = 0
    private var uWidthLoc: Int = -1
    private var uHeightLoc: Int = -1
    private var ssboIn: Int = 0
    private var ssboOut: Int = 0

    init {
        val ready = try {
            glExecutor.submit<Boolean> { initGlAndRunParitySelfTest() }.get()
        } catch (t: Throwable) {
            Log.d(TAG, "GLES 3.1 compute unavailable, using CPU fallback: ${t.message}")
            false
        }
        isAvailable = ready
        if (!ready) {
            runCatching { glExecutor.shutdownNow() }
        }
    }

    fun computeSmoothedSobelEdges(grid: FloatArray, h: Int, w: Int): FloatArray {
        if (h <= 0 || w <= 0 || grid.size < h * w) return FloatArray(0)
        if (!isAvailable || closed.get()) {
            return cpuBoxSmoothedSobel(grid, h, w)
        }
        return try {
            glExecutor.submit<FloatArray> {
                if (closed.get() || programId == 0) {
                    cpuBoxSmoothedSobel(grid, h, w)
                } else {
                    runComputeOnGlThread(grid, h, w) ?: cpuBoxSmoothedSobel(grid, h, w)
                }
            }.get()
        } catch (t: Throwable) {
            Log.w(TAG, "GLES compute execution failed, falling back to CPU: ${t.message}")
            cpuBoxSmoothedSobel(grid, h, w)
        }
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        isAvailable = false
        if (!glExecutor.isShutdown) {
            try {
                glExecutor.submit { releaseGlResourcesOnGlThread() }.get()
            } catch (_: Throwable) {
            } finally {
                glExecutor.shutdownNow()
            }
        }
    }

    private fun initGlAndRunParitySelfTest(): Boolean {
        try {
            val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            if (display == null || display == EGL14.EGL_NO_DISPLAY) return false
            eglDisplay = display

            val version = IntArray(2)
            if (!EGL14.eglInitialize(display, version, 0, version, 1)) {
                releaseGlResourcesOnGlThread()
                return false
            }

            val config = chooseEglConfig(display)
            if (config == null) {
                releaseGlResourcesOnGlThread()
                return false
            }

            val pbufferAttribs = intArrayOf(
                EGL14.EGL_WIDTH, 1,
                EGL14.EGL_HEIGHT, 1,
                EGL14.EGL_NONE,
            )
            val surface = EGL14.eglCreatePbufferSurface(display, config, pbufferAttribs, 0)
            if (surface == null || surface == EGL14.EGL_NO_SURFACE) {
                releaseGlResourcesOnGlThread()
                return false
            }
            eglSurface = surface

            val ctxAttribs = intArrayOf(
                EGL14.EGL_CONTEXT_CLIENT_VERSION, 3,
                EGL14.EGL_NONE,
            )
            val ctx = EGL14.eglCreateContext(display, config, EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
            if (ctx == null || ctx == EGL14.EGL_NO_CONTEXT) {
                releaseGlResourcesOnGlThread()
                return false
            }
            eglContext = ctx

            if (!EGL14.eglMakeCurrent(display, surface, surface, ctx)) {
                releaseGlResourcesOnGlThread()
                return false
            }

            val major = IntArray(1)
            val minor = IntArray(1)
            GLES20.glGetIntegerv(GLES30.GL_MAJOR_VERSION, major, 0)
            GLES20.glGetIntegerv(GLES30.GL_MINOR_VERSION, minor, 0)
            glVersionString = GLES20.glGetString(GLES20.GL_VERSION) ?: "${major[0]}.${minor[0]}"
            if (major[0] < 3 || (major[0] == 3 && minor[0] < 1)) {
                Log.i(TAG, "GLES ${major[0]}.${minor[0]} < 3.1 ($glVersionString); using CPU Sobel")
                releaseGlResourcesOnGlThread()
                return false
            }

            val prog = compileComputeProgram(COMPUTE_SHADER_SRC)
            if (prog == 0) {
                releaseGlResourcesOnGlThread()
                return false
            }
            programId = prog
            uWidthLoc = GLES20.glGetUniformLocation(prog, "uWidth")
            uHeightLoc = GLES20.glGetUniformLocation(prog, "uHeight")

            val bufs = IntArray(2)
            GLES20.glGenBuffers(2, bufs, 0)
            ssboIn = bufs[0]
            ssboOut = bufs[1]
            if (ssboIn == 0 || ssboOut == 0) {
                releaseGlResourcesOnGlThread()
                return false
            }

            // Deterministic 16x16 parity self-test vs CPU Sobel
            val testW = 16
            val testH = 16
            val testGrid = FloatArray(testW * testH) { idx ->
                val x = idx % testW
                val y = idx / testW
                val step = if (x >= 7 && y >= 5) 120f else 15f
                val grad = ((x * 17 + y * 31) % 53).toFloat()
                step + grad
            }
            val cpuOut = cpuBoxSmoothedSobel(testGrid, testH, testW)
            val gpuOut = runComputeOnGlThread(testGrid, testH, testW)
            if (gpuOut == null || gpuOut.size != cpuOut.size) {
                Log.w(TAG, "GLES 3.1 parity self-test returned null/size mismatch")
                releaseGlResourcesOnGlThread()
                return false
            }

            var maxDiff = 0f
            for (i in cpuOut.indices) {
                val g = gpuOut[i]
                if (!g.isFinite()) {
                    Log.w(TAG, "GLES 3.1 parity self-test non-finite value at $i")
                    releaseGlResourcesOnGlThread()
                    return false
                }
                val d = abs(cpuOut[i] - g)
                if (d > maxDiff) maxDiff = d
            }
            parityMaxAbsDiff = maxDiff
            if (maxDiff >= PARITY_MAX_ABS_DIFF) {
                Log.w(TAG, "GLES 3.1 parity self-test failed: maxAbsDiff=$maxDiff")
                releaseGlResourcesOnGlThread()
                return false
            }

            Log.i(TAG, "GLES 3.1 compute Sobel ready ($glVersionString, 16x16 parity maxAbsDiff=$maxDiff)")
            return true
        } catch (t: Throwable) {
            Log.d(TAG, "GLES 3.1 init exception, falling back to CPU: ${t.message}")
            releaseGlResourcesOnGlThread()
            return false
        }
    }

    private fun chooseEglConfig(display: EGLDisplay): EGLConfig? {
        val configs = arrayOfNulls<EGLConfig>(1)
        val numConfigs = IntArray(1)
        val renderableTypes = intArrayOf(
            EGLExt.EGL_OPENGL_ES3_BIT_KHR,
            EGL14.EGL_OPENGL_ES2_BIT,
        )
        for (rtype in renderableTypes) {
            val attribs = intArrayOf(
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_RENDERABLE_TYPE, rtype,
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_NONE,
            )
            numConfigs[0] = 0
            if (EGL14.eglChooseConfig(display, attribs, 0, configs, 0, 1, numConfigs, 0) &&
                numConfigs[0] > 0 &&
                configs[0] != null
            ) {
                return configs[0]
            }
        }
        return null
    }

    private fun compileComputeProgram(src: String): Int {
        val shader = GLES31.glCreateShader(GLES31.GL_COMPUTE_SHADER)
        if (shader == 0) return 0
        GLES20.glShaderSource(shader, src)
        GLES20.glCompileShader(shader)
        val compiled = IntArray(1)
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, compiled, 0)
        if (compiled[0] == 0) {
            Log.w(TAG, "Compute shader compile error: ${GLES20.glGetShaderInfoLog(shader)}")
            GLES20.glDeleteShader(shader)
            return 0
        }

        val prog = GLES20.glCreateProgram()
        if (prog == 0) {
            GLES20.glDeleteShader(shader)
            return 0
        }
        GLES20.glAttachShader(prog, shader)
        GLES20.glLinkProgram(prog)
        GLES20.glDeleteShader(shader)
        val linked = IntArray(1)
        GLES20.glGetProgramiv(prog, GLES20.GL_LINK_STATUS, linked, 0)
        if (linked[0] == 0) {
            Log.w(TAG, "Compute program link error: ${GLES20.glGetProgramInfoLog(prog)}")
            GLES20.glDeleteProgram(prog)
            return 0
        }
        return prog
    }

    private fun runComputeOnGlThread(grid: FloatArray, h: Int, w: Int): FloatArray? {
        val n = h * w
        val byteCount = n * 4
        val inBuf = ByteBuffer.allocateDirect(byteCount).order(ByteOrder.nativeOrder())
        inBuf.asFloatBuffer().put(grid, 0, n)
        inBuf.rewind()

        GLES20.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssboIn)
        GLES20.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, byteCount, inBuf, GLES20.GL_STREAM_DRAW)
        GLES30.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssboIn)

        GLES20.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssboOut)
        GLES20.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, byteCount, null, GLES30.GL_STREAM_READ)
        GLES30.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, ssboOut)

        GLES20.glUseProgram(programId)
        GLES20.glUniform1i(uWidthLoc, w)
        GLES20.glUniform1i(uHeightLoc, h)
        GLES31.glDispatchCompute((w + LOCAL_SIZE - 1) / LOCAL_SIZE, (h + LOCAL_SIZE - 1) / LOCAL_SIZE, 1)
        GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT or GLES31.GL_BUFFER_UPDATE_BARRIER_BIT)

        GLES20.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssboOut)
        val mapped = GLES30.glMapBufferRange(
            GLES31.GL_SHADER_STORAGE_BUFFER,
            0,
            byteCount,
            GLES30.GL_MAP_READ_BIT,
        ) ?: return null

        val out = FloatArray(n)
        try {
            when (mapped) {
                is ByteBuffer -> {
                    mapped.order(ByteOrder.nativeOrder())
                    mapped.asFloatBuffer().get(out)
                }
                is FloatBuffer -> {
                    mapped.get(out)
                }
                else -> return null
            }
        } finally {
            GLES30.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)
            GLES20.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, 0)
        }
        return if (GLES20.glGetError() == GLES20.GL_NO_ERROR) out else null
    }

    private fun releaseGlResourcesOnGlThread() {
        runCatching {
            val bufs = intArrayOf(ssboIn, ssboOut)
            if (ssboIn != 0 || ssboOut != 0) {
                GLES20.glDeleteBuffers(2, bufs, 0)
            }
        }
        ssboIn = 0
        ssboOut = 0

        runCatching {
            if (programId != 0) GLES20.glDeleteProgram(programId)
        }
        programId = 0
        uWidthLoc = -1
        uHeightLoc = -1

        val disp = eglDisplay
        if (disp != null && disp != EGL14.EGL_NO_DISPLAY) {
            runCatching {
                EGL14.eglMakeCurrent(disp, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            }
            eglSurface?.let { surf ->
                if (surf != EGL14.EGL_NO_SURFACE) runCatching { EGL14.eglDestroySurface(disp, surf) }
            }
            eglContext?.let { ctx ->
                if (ctx != EGL14.EGL_NO_CONTEXT) runCatching { EGL14.eglDestroyContext(disp, ctx) }
            }
            runCatching { EGL14.eglTerminate(disp) }
        }
        eglSurface = null
        eglContext = null
        eglDisplay = null
    }

    companion object {
        private const val TAG = "GlesComputeEdge"
        private const val LOCAL_SIZE = 16
        private const val PARITY_MAX_ABS_DIFF = 1e-2f

        private val COMPUTE_SHADER_SRC = """
            #version 310 es
            layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

            layout(std430, binding = 0) readonly buffer InputBuf {
                float data[];
            } inGrid;

            layout(std430, binding = 1) writeonly buffer OutputBuf {
                float data[];
            } outEdge;

            uniform int uWidth;
            uniform int uHeight;

            float boxSmooth(int cx, int cy) {
                int ym = max(0, cy - 1);
                int yp = min(uHeight - 1, cy + 1);
                int xm = max(0, cx - 1);
                int xp = min(uWidth - 1, cx + 1);
                float sum =
                    inGrid.data[ym * uWidth + xm] + inGrid.data[ym * uWidth + cx] + inGrid.data[ym * uWidth + xp] +
                    inGrid.data[cy * uWidth + xm] + inGrid.data[cy * uWidth + cx] + inGrid.data[cy * uWidth + xp] +
                    inGrid.data[yp * uWidth + xm] + inGrid.data[yp * uWidth + cx] + inGrid.data[yp * uWidth + xp];
                return sum / 9.0;
            }

            void main() {
                int x = int(gl_GlobalInvocationID.x);
                int y = int(gl_GlobalInvocationID.y);
                if (x >= uWidth || y >= uHeight) return;
                int idx = y * uWidth + x;
                if (x == 0 || x >= uWidth - 1 || y == 0 || y >= uHeight - 1) {
                    outEdge.data[idx] = 0.0;
                    return;
                }
                float tl = boxSmooth(x - 1, y - 1);
                float tc = boxSmooth(x,     y - 1);
                float tr = boxSmooth(x + 1, y - 1);
                float ml = boxSmooth(x - 1, y);
                float mr = boxSmooth(x + 1, y);
                float bl = boxSmooth(x - 1, y + 1);
                float bc = boxSmooth(x,     y + 1);
                float br = boxSmooth(x + 1, y + 1);
                float gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
                float gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
                outEdge.data[idx] = sqrt(gx * gx + gy * gy);
            }
        """.trimIndent()

        fun cpuBoxSmoothedSobel(grid: FloatArray, h: Int, w: Int): FloatArray {
            if (h <= 0 || w <= 0 || grid.size < h * w) return FloatArray(0)
            val smooth = FloatArray(h * w)
            for (y in 0 until h) {
                val ym = max(0, y - 1)
                val yp = min(h - 1, y + 1)
                for (x in 0 until w) {
                    val xm = max(0, x - 1)
                    val xp = min(w - 1, x + 1)
                    val sum = grid[ym * w + xm] + grid[ym * w + x] + grid[ym * w + xp] +
                        grid[y * w + xm] + grid[y * w + x] + grid[y * w + xp] +
                        grid[yp * w + xm] + grid[yp * w + x] + grid[yp * w + xp]
                    smooth[y * w + x] = sum / 9f
                }
            }
            val out = FloatArray(h * w)
            for (y in 1 until h - 1) {
                val rowM = (y - 1) * w
                val row0 = y * w
                val rowP = (y + 1) * w
                for (x in 1 until w - 1) {
                    val gx = -smooth[rowM + x - 1] + smooth[rowM + x + 1] -
                        2f * smooth[row0 + x - 1] + 2f * smooth[row0 + x + 1] -
                        smooth[rowP + x - 1] + smooth[rowP + x + 1]
                    val gy = -smooth[rowM + x - 1] - 2f * smooth[rowM + x] - smooth[rowM + x + 1] +
                        smooth[rowP + x - 1] + 2f * smooth[rowP + x] + smooth[rowP + x + 1]
                    out[row0 + x] = hypot(gx, gy)
                }
            }
            return out
        }
    }
}
