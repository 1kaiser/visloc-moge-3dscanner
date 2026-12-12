package com.example.moge3dscanner.ui.main

import android.content.Context
import android.util.AttributeSet
import android.util.Log
import android.view.Choreographer
import android.view.MotionEvent
import android.view.SurfaceView
import com.google.android.filament.Camera
import com.google.android.filament.Colors
import com.google.android.filament.utils.ModelViewer
import com.google.android.filament.utils.Utils
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.math.tan

class Filament3DViewer @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : SurfaceView(context, attrs) {

    init {
        Utils.init()
    }

    var modelViewer: ModelViewer? = null
        private set

    @Volatile
    private var pendingAutoFitCount = 0

    private val frameCallback = object : Choreographer.FrameCallback {
        override fun doFrame(frameTimeNanos: Long) {
            Choreographer.getInstance().postFrameCallback(this)
            val viewer = modelViewer ?: return
            if (pendingAutoFitCount > 0) {
                val vp = viewer.view.viewport
                if (vp.width > 0 && vp.height > 0 && viewer.asset != null) {
                    fitModelToViewport()
                }
            }
            val rendered = viewer.render(frameTimeNanos)
            if (rendered && pendingAutoFitCount > 0) {
                val vp = viewer.view.viewport
                if (vp.width > 0 && vp.height > 0 && viewer.asset != null) {
                    fitModelToViewport()
                    pendingAutoFitCount--
                }
            }
        }
    }

    init {
        val viewer = ModelViewer(this)
        // Set clean light theme background (#F7F6F2)
        val clearColor = Colors.cct(6500.0f)
        viewer.view.blendMode = com.google.android.filament.View.BlendMode.OPAQUE
        viewer.camera.setExposure(16.0f, 1.0f / 125.0f, 100.0f)
        modelViewer = viewer
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        Choreographer.getInstance().postFrameCallback(frameCallback)
    }

    private var lastLoadedGlbRef: ByteArray? = null

    override fun onDetachedFromWindow() {
        super.onDetachedFromWindow()
        Choreographer.getInstance().removeFrameCallback(frameCallback)
        pendingAutoFitCount = 0
        lastLoadedGlbRef = null
        modelViewer?.destroyModel()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        modelViewer?.onTouchEvent(event)
        return true
    }

    fun loadGlbData(glbBytes: ByteArray) {
        if (glbBytes === lastLoadedGlbRef) return
        lastLoadedGlbRef = glbBytes
        val buffer = ByteBuffer.wrap(glbBytes)
        modelViewer?.let { viewer ->
            viewer.loadModelGlb(buffer)
            pendingAutoFitCount = 2
            fitModelToViewport()
        }
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (w > 0 && h > 0) {
            pendingAutoFitCount = 2
            if (modelViewer?.asset != null) {
                fitModelToViewport()
            }
        }
    }

    /**
     * Scales and centers the loaded glTF asset at `(0, 0, -4)` so its bounding box occupies
     * [fillFraction] (default 0.85x) of `min(width, height)` regardless of portrait/landscape aspect.
     */
    fun fitModelToViewport(fillFraction: Float = 0.85f) {
        val viewer = modelViewer ?: return
        val asset = viewer.asset ?: return
        val vp = viewer.view.viewport
        val wPx = if (vp.width > 0) vp.width else width
        val hPx = if (vp.height > 0) vp.height else height
        if (wPx <= 0 || hPx <= 0) {
            pendingAutoFitCount = max(pendingAutoFitCount, 2)
            return
        }

        val box = asset.boundingBox
        val center = box.center
        val half = box.halfExtent
        val maxExtent = (2.0f * max(half[0], max(half[1], half[2]))).coerceAtLeast(1e-4f)

        val aspect = wPx.toFloat() / hPx.toFloat()
        val fovYDeg = runCatching {
            viewer.camera.getFieldOfViewInDegrees(Camera.Fov.VERTICAL)
        }.getOrNull()?.takeIf { it.isFinite() && it in 1.0..170.0 } ?: 45.0
        val tanHalfV = tan(Math.toRadians(fovYDeg * 0.5)).toFloat()
        val tanHalfMin = min(tanHalfV, tanHalfV * aspect).coerceAtLeast(1e-3f)

        val eye = FloatArray(3)
        val dist = runCatching {
            viewer.camera.getPosition(eye)
            val dx = eye[0]
            val dy = eye[1]
            val dz = eye[2] + 4.0f
            sqrt(dx * dx + dy * dy + dz * dz)
        }.getOrNull()?.takeIf { it.isFinite() && it in 0.2f..50f } ?: 4.0f

        val visibleMin = 2.0f * dist * tanHalfMin
        val scale = ((fillFraction * visibleMin) / maxExtent).coerceIn(0.05f, 25.0f)

        Log.i(
            "Filament3DViewer",
            "fitModelToViewport: vp=${wPx}x${hPx}, fovY=$fovYDeg, dist=$dist, maxExtent=$maxExtent, scale=$scale"
        )

        val tm = viewer.engine.transformManager
        val rootInstance = tm.getInstance(asset.root)
        if (rootInstance != 0) {
            val mat = floatArrayOf(
                scale, 0f, 0f, 0f,
                0f, scale, 0f, 0f,
                0f, 0f, scale, 0f,
                -scale * center[0], -scale * center[1], -scale * center[2] - 4.0f, 1.0f,
            )
            tm.setTransform(rootInstance, mat)
        } else {
            viewer.transformToUnitCube()
        }
    }

    fun resetCamera() {
        pendingAutoFitCount = 2
        fitModelToViewport()
    }
}

