package com.example.moge3dscanner.ui.main

import android.content.Context
import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import android.graphics.Bitmap
import android.graphics.Matrix
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.util.Locale
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.roundToInt

enum class MogeModelArch {
    MOGE2_VITS_480X640,
    MOGE3_672,
    MOGE2_LEGACY_518,
}

data class MogeDenseOutput(
    val pointsRaw: FloatArray,
    val normals: FloatArray?,
    val mask: FloatArray?,
    val metricScale: Float,
    val alreadyMetric: Boolean,
    val rgbU8: ByteArray,
    val outWidth: Int,
    val outHeight: Int,
    val arch: MogeModelArch,
)

/**
 * LiteRT interpreter for native 4:3 MoGe-2 ViT-S INT8 (420x560 -> 480x640),
 * with automatic offline fallback to MoGe-3 INT8 (672x672) or bundled MoGe-2 FP16 (518x518),
 * plus transparent GPU-to-CPU XNNPACK fallback if an on-device GPU delegate fails at init or runtime.
 */
class MogeInterpreter(
    private val context: Context,
    preferredAccelerator: InferenceAccelerator = ThermalCalibrationManager.getPreferredAccelerator(context),
    private val onStatusUpdate: ((String) -> Unit)? = null
) {

    companion object {
        private const val TAG = "MogeInterpreter"
        const val MOGE2_VITS_FILENAME = "moge2_vits_480x640_int8.tflite"
        private const val HF_MOGE2_VITS_URL =
            "https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu/resolve/main/litert/moge2_480x640/moge2_vits_480x640_int8.tflite"
        private const val MIN_MOGE2_VITS_BYTES = 25L * 1024L * 1024L
        private const val MIN_VALID_MODEL_BYTES = 10L * 1024L * 1024L

        private val FALLBACK_CANDIDATES = listOf(
            "moge3_dense_stage_weight_only_int8.tflite",
            "moge3_dense_stage_fp16.tflite",
            "moge_v2_fp16.tflite"
        )

        /**
         * Rotates 480x640 portrait mobile captures 90 degrees CCW into calibrated 640x480 landscape
         * matching `1kaiser/moge2_loopvim` (`rotatePortraitCcw = true`).
         */
        fun orientRgbToCalibratedLandscape(bitmap: Bitmap, rotatePortraitCcw: Boolean = true): Bitmap {
            if (!rotatePortraitCcw || bitmap.width >= bitmap.height) return bitmap
            val matrix = Matrix().apply { postRotate(-90f) }
            return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        }

        /**
         * Center-crops [bitmap] to match the aspect ratio of [targetW] x [targetH] if needed,
         * then scales bilinearly to exact dimensions.
         */
        fun cropResizeToExactSize(bitmap: Bitmap, targetW: Int, targetH: Int): Bitmap {
            val iw = bitmap.width
            val ih = bitmap.height
            if (iw == targetW && ih == targetH) return bitmap

            val targetAr = targetW.toFloat() / targetH.toFloat()
            val srcAr = iw.toFloat() / ih.coerceAtLeast(1).toFloat()
            var sx = 0
            var sy = 0
            var sw = iw
            var sh = ih
            if (abs(srcAr - targetAr) > 1e-3f) {
                if (srcAr > targetAr) {
                    sw = (ih * targetAr).roundToInt().coerceIn(1, iw)
                    sx = ((iw - sw) / 2).coerceAtLeast(0)
                } else {
                    sh = (iw / targetAr).roundToInt().coerceIn(1, ih)
                    sy = ((ih - sh) / 2).coerceAtLeast(0)
                }
            }
            val cropped = if (sx != 0 || sy != 0 || sw != iw || sh != ih) {
                Bitmap.createBitmap(bitmap, sx, sy, sw, sh)
            } else {
                bitmap
            }
            return if (cropped.width == targetW && cropped.height == targetH) {
                cropped
            } else {
                Bitmap.createScaledBitmap(cropped, targetW, targetH, true)
            }
        }

        fun bitmapToRgbU8(bitmap: Bitmap, targetW: Int, targetH: Int): ByteArray {
            val scaled = cropResizeToExactSize(bitmap, targetW, targetH)
            val n = targetW * targetH
            val px = IntArray(n)
            scaled.getPixels(px, 0, targetW, 0, 0, targetW, targetH)
            val out = ByteArray(n * 3)
            for (i in 0 until n) {
                val p = px[i]
                out[3 * i] = ((p shr 16) and 0xFF).toByte()
                out[3 * i + 1] = ((p shr 8) and 0xFF).toByte()
                out[3 * i + 2] = (p and 0xFF).toByte()
            }
            return out
        }

        internal fun normalizeMogeAccelerator(accel: InferenceAccelerator): InferenceAccelerator =
            when (accel) {
                InferenceAccelerator.HYBRID_AUTO -> InferenceAccelerator.CPU_XNNPACK
                else -> accel
            }
    }

    @Volatile
    var preferredAccelerator: InferenceAccelerator = preferredAccelerator
        private set

    private val interpreterLock = Any()
    private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null
    private var nnapiDelegate: NnApiDelegate? = null
    private var loadedRequestedAccelerator: InferenceAccelerator? = null
    private var mappedModelBuffer: MappedByteBuffer? = null

    var modelArch: MogeModelArch = MogeModelArch.MOGE2_VITS_480X640
        private set

    val isMoge3: Boolean
        get() = modelArch == MogeModelArch.MOGE3_672

    val isMoge2Vits480: Boolean
        get() = modelArch == MogeModelArch.MOGE2_VITS_480X640

    val outputWidth: Int
        get() = when (modelArch) {
            MogeModelArch.MOGE2_VITS_480X640 -> ThermalGeometryEngine.MOGE_OUT_W
            MogeModelArch.MOGE3_672 -> 672
            MogeModelArch.MOGE2_LEGACY_518 -> 518
        }

    val outputHeight: Int
        get() = when (modelArch) {
            MogeModelArch.MOGE2_VITS_480X640 -> ThermalGeometryEngine.MOGE_OUT_H
            MogeModelArch.MOGE3_672 -> 672
            MogeModelArch.MOGE2_LEGACY_518 -> 518
        }

    var isReady: Boolean = false
        private set

    var loadError: String? = null
        private set

    var activeModelName: String = MOGE2_VITS_FILENAME
        private set

    var activeAccelerator = "CPU (XNNPACK)"
        private set

    // MoGe-2 480x640 ViT-S buffers (input 420x560x3 -> output 480x640)
    private val mogeVitsInputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(1 * ThermalGeometryEngine.MOGE_IN_H * ThermalGeometryEngine.MOGE_IN_W * 3 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    private val mogeVitsInputFloatBuffer: FloatBuffer = mogeVitsInputBuffer.asFloatBuffer()
    private val mogeVitsPixels = IntArray(ThermalGeometryEngine.MOGE_IN_H * ThermalGeometryEngine.MOGE_IN_W)

    private val mogeVitsPointsBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(1 * ThermalGeometryEngine.MOGE_OUT_H * ThermalGeometryEngine.MOGE_OUT_W * 3 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    private val mogeVitsNormalsBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(1 * ThermalGeometryEngine.MOGE_OUT_H * ThermalGeometryEngine.MOGE_OUT_W * 3 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    private val mogeVitsMaskBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(1 * ThermalGeometryEngine.MOGE_OUT_H * ThermalGeometryEngine.MOGE_OUT_W * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    private val mogeVitsScaleBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(4).apply {
            order(ByteOrder.nativeOrder())
        }

    // Legacy MoGe Input buffer: 1 * 3 * 518 * 518 * 4 bytes (fits both CHW 672 and HWC 518)
    private val inputBuffer518: ByteBuffer by lazy {
        ByteBuffer.allocateDirect(1 * 3 * 518 * 518 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    }
    private val inputFloatBuffer518: FloatBuffer by lazy { inputBuffer518.asFloatBuffer() }
    private val pixels518: IntArray by lazy { IntArray(518 * 518) }

    // MoGe-3 Output buffers [1, 3, 672, 672]
    private val moge3PointsBuffer: ByteBuffer by lazy {
        ByteBuffer.allocateDirect(1 * 3 * 672 * 672 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    }
    private val moge3PointsFloatBuffer: FloatBuffer by lazy { moge3PointsBuffer.asFloatBuffer() }
    private val moge3NormalsBuffer: ByteBuffer by lazy {
        ByteBuffer.allocateDirect(1 * 3 * 672 * 672 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    }
    private val moge3MaskBuffer: ByteBuffer by lazy {
        ByteBuffer.allocateDirect(1 * 1 * 672 * 672 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    }
    private val moge3ScaleArray = FloatArray(1)
    private val moge3FeaturesBuffer: ByteBuffer by lazy {
        ByteBuffer.allocateDirect(1 * 1024 * 42 * 42 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    }

    // Legacy MoGe v2 Output buffer [1, 518, 518, 3]
    private val mogeV2OutputBuffer: ByteBuffer by lazy {
        ByteBuffer.allocateDirect(1 * 518 * 518 * 3 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    }
    private val mogeV2OutputFloatBuffer: FloatBuffer by lazy { mogeV2OutputBuffer.asFloatBuffer() }

    init {
        initModel()
    }

    private fun initModel() {
        var loadedModel: String? = null
        var modelBuffer: MappedByteBuffer? = null

        val assetList = try { context.assets.list("")?.toSet() ?: emptySet() } catch (_: Exception) { emptySet() }
        val modelsDir = File(context.noBackupFilesDir, "models").apply { mkdirs() }

        // 1. Prefer native 4:3 MoGe-2 ViT-S INT8 (bundled asset -> cached file -> HF download)
        if (assetList.contains(MOGE2_VITS_FILENAME)) {
            try {
                onStatusUpdate?.invoke("Loading bundled $MOGE2_VITS_FILENAME...")
                modelBuffer = loadAssetModelFile(context, MOGE2_VITS_FILENAME)
                loadedModel = MOGE2_VITS_FILENAME
            } catch (e: Exception) {
                Log.w(TAG, "Failed to load bundled $MOGE2_VITS_FILENAME: ${e.message}")
            }
        }

        if (modelBuffer == null) {
            val cachedVits = File(modelsDir, MOGE2_VITS_FILENAME)
            if (cachedVits.exists() && cachedVits.length() >= MIN_MOGE2_VITS_BYTES) {
                try {
                    onStatusUpdate?.invoke("Loading cached MoGe-2 480x640 INT8...")
                    modelBuffer = mapFileReadOnly(cachedVits)
                    loadedModel = MOGE2_VITS_FILENAME
                } catch (e: Exception) {
                    Log.w(TAG, "Failed to map cached $MOGE2_VITS_FILENAME: ${e.message}")
                }
            }
        }

        if (modelBuffer == null) {
            val targetVits = File(modelsDir, MOGE2_VITS_FILENAME)
            try {
                downloadModelFromHuggingFace(
                    sourceUrl = HF_MOGE2_VITS_URL,
                    targetFile = targetVits,
                    minValidBytes = MIN_MOGE2_VITS_BYTES,
                    label = "MoGe-2 480x640 INT8",
                )
                onStatusUpdate?.invoke("Initializing MoGe-2 480x640 LiteRT engine...")
                modelBuffer = mapFileReadOnly(targetVits)
                loadedModel = MOGE2_VITS_FILENAME
            } catch (e: Exception) {
                Log.w(TAG, "Could not download $MOGE2_VITS_FILENAME (${e.message}); checking local fallbacks")
            }
        }

        // 2. Fallback to bundled / cached MoGe-3 INT8 or MoGe-2 518x518 FP16 if offline
        if (modelBuffer == null) {
            for (candidate in FALLBACK_CANDIDATES) {
                if (assetList.contains(candidate)) {
                    try {
                        onStatusUpdate?.invoke("Loading fallback $candidate...")
                        modelBuffer = loadAssetModelFile(context, candidate)
                        loadedModel = candidate
                        break
                    } catch (e: Exception) {
                        Log.w(TAG, "Failed to load asset fallback $candidate: ${e.message}")
                    }
                }
            }
        }

        if (modelBuffer == null) {
            for (candidate in FALLBACK_CANDIDATES) {
                val localFile = File(modelsDir, candidate)
                if (localFile.exists() && localFile.length() >= MIN_VALID_MODEL_BYTES) {
                    try {
                        onStatusUpdate?.invoke("Loading cached fallback $candidate...")
                        modelBuffer = mapFileReadOnly(localFile)
                        loadedModel = candidate
                        break
                    } catch (e: Exception) {
                        Log.w(TAG, "Failed to map cached fallback $candidate: ${e.message}")
                    }
                }
            }
        }

        if (modelBuffer == null) {
            loadError = "No MoGe LiteRT model available"
            Log.e(TAG, "No MoGe LiteRT model available!")
            return
        }

        mappedModelBuffer = modelBuffer
        activeModelName = loadedModel ?: MOGE2_VITS_FILENAME

        synchronized(interpreterLock) {
            if (!configureLoadedInterpreter(modelBuffer, preferredAccelerator)) {
                isReady = false
                return
            }
            val interp = interpreter ?: run {
                isReady = false
                return
            }
            modelArch = detectModelArch(interp)
            isReady = true
            loadError = null
            val inShape = interp.getInputTensor(0).shape()
            Log.i(TAG, "Initialized $activeModelName arch=$modelArch accel=$activeAccelerator inputShape=${inShape.joinToString()}")
        }
    }

    private fun detectModelArch(interp: Interpreter): MogeModelArch {
        val inShape = interp.getInputTensor(0).shape()
        return when {
            inShape.size == 4 &&
                inShape[1] == ThermalGeometryEngine.MOGE_IN_H &&
                inShape[2] == ThermalGeometryEngine.MOGE_IN_W &&
                inShape[3] == 3 ->
                MogeModelArch.MOGE2_VITS_480X640
            inShape.size == 4 && inShape[1] == 3 ->
                MogeModelArch.MOGE3_672
            else ->
                MogeModelArch.MOGE2_LEGACY_518
        }
    }

    private fun configureLoadedInterpreter(
        modelBuffer: MappedByteBuffer,
        targetAccelerator: InferenceAccelerator = preferredAccelerator,
    ): Boolean {
        val ok = when (targetAccelerator) {
            InferenceAccelerator.CPU_XNNPACK,
            InferenceAccelerator.HYBRID_AUTO -> {
                onStatusUpdate?.invoke("Initializing $activeModelName on CPU (XNNPACK)...")
                initCpuInterpreter(modelBuffer)
            }
            InferenceAccelerator.NNAPI_NPU -> {
                onStatusUpdate?.invoke("Initializing $activeModelName on NPU (NNAPI)...")
                initInterpreterWithNnapiFallback(modelBuffer)
            }
            InferenceAccelerator.GPU_OPENCL -> {
                onStatusUpdate?.invoke("Initializing $activeModelName on GPU (OpenCL)...")
                initInterpreterWithGpuFallback(modelBuffer)
            }
        }
        if (ok) {
            loadedRequestedAccelerator = normalizeMogeAccelerator(targetAccelerator)
        }
        return ok
    }

    private fun initInterpreterWithNnapiFallback(modelBuffer: MappedByteBuffer): Boolean {
        try {
            closeDelegateAndInterpreterOnly()
            val nnapiOpts = NnApiDelegate.Options().apply {
                setExecutionPreference(NnApiDelegate.Options.EXECUTION_PREFERENCE_SUSTAINED_SPEED)
                setUseNnapiCpu(false)
                setAllowFp16(true)
                setCacheDir(context.codeCacheDir.absolutePath)
                setModelToken(activeModelName)
            }
            val delegate = NnApiDelegate(nnapiOpts)
            nnapiDelegate = delegate
            val options = Interpreter.Options().apply { addDelegate(delegate) }
            modelBuffer.rewind()
            val interp = Interpreter(modelBuffer, options)
            if (delegate.hasErrors()) {
                interp.close()
                throw IllegalStateException("NNAPI delegate reported init error errno=${delegate.getNnapiErrno()}")
            }
            interpreter = interp
            activeAccelerator = "NPU (NNAPI)"
            return true
        } catch (nnapiException: Throwable) {
            Log.w(TAG, "NNAPI Delegate init failed; falling back to CPU XNNPACK", nnapiException)
            closeDelegateAndInterpreterOnly()
        }
        return initCpuInterpreter(modelBuffer)
    }

    private fun initInterpreterWithGpuFallback(modelBuffer: MappedByteBuffer): Boolean {
        closeDelegateAndInterpreterOnly()
        var gpuSupported = false
        var bestGpuOpts: GpuDelegate.Options? = null
        try {
            CompatibilityList().use { compat ->
                gpuSupported = compat.isDelegateSupportedOnThisDevice
                if (gpuSupported) {
                    bestGpuOpts = compat.bestOptionsForThisDevice
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "CompatibilityList probe failed: ${t.message}")
        }

        if (gpuSupported) {
            try {
                val delegate = if (bestGpuOpts != null) GpuDelegate(bestGpuOpts) else GpuDelegate()
                gpuDelegate = delegate
                val gpuOptions = Interpreter.Options().apply { addDelegate(delegate) }
                modelBuffer.rewind()
                interpreter = Interpreter(modelBuffer, gpuOptions)
                activeAccelerator = "GPU"
                return true
            } catch (gpuException: Throwable) {
                Log.w(TAG, "GPU Delegate init failed; falling back to CPU XNNPACK", gpuException)
                closeDelegateAndInterpreterOnly()
            }
        }

        return initCpuInterpreter(modelBuffer)
    }

    private fun initCpuInterpreter(modelBuffer: MappedByteBuffer): Boolean {
        return try {
            closeDelegateAndInterpreterOnly()
            modelBuffer.rewind()
            val numThreads = Runtime.getRuntime().availableProcessors().coerceIn(4, 6)
            val cpuOptions = Interpreter.Options().apply {
                setNumThreads(numThreads)
                setUseXNNPACK(true)
            }
            interpreter = Interpreter(modelBuffer, cpuOptions)
            activeAccelerator = "CPU (${numThreads}T XNNPACK)"
            true
        } catch (cpuException: Throwable) {
            loadError = cpuException.message ?: "LiteRT CPU initialization failed"
            Log.e(TAG, "CPU LiteRT initialization failed", cpuException)
            false
        }
    }

    private fun fallbackToCpu(): Boolean {
        val buf = mappedModelBuffer ?: return false
        Log.w(TAG, "Runtime $activeAccelerator inference failed for $activeModelName; switching to CPU (XNNPACK)")
        val ok = initCpuInterpreter(buf)
        if (ok) {
            loadedRequestedAccelerator = InferenceAccelerator.CPU_XNNPACK
            onStatusUpdate?.invoke("Switched $activeModelName to CPU (XNNPACK)")
        }
        return ok
    }

    private fun closeDelegateAndInterpreterOnly() {
        try { interpreter?.close() } catch (_: Throwable) {}
        interpreter = null
        try { gpuDelegate?.close() } catch (_: Throwable) {}
        gpuDelegate = null
        try { nnapiDelegate?.close() } catch (_: Throwable) {}
        nnapiDelegate = null
        loadedRequestedAccelerator = null
    }

    /**
     * Releases the active LiteRT interpreter and hardware delegates while keeping the mapped model
     * buffer and architecture metadata so external multi-view runners (LoopViM) can reuse RAM.
     */
    fun releaseForExternalInference() {
        synchronized(interpreterLock) {
            if (interpreter == null && gpuDelegate == null && nnapiDelegate == null && !isReady) {
                return
            }
            closeDelegateAndInterpreterOnly()
            isReady = false
            Log.i(TAG, "Released MoGe interpreter to free native RAM")
        }
    }

    /**
     * Reloads the LiteRT interpreter from the retained mapped model buffer if previously released
     * or if a different [targetAccelerator] is requested.
     */
    fun ensureInterpreterLoaded(
        targetAccelerator: InferenceAccelerator = preferredAccelerator,
    ): Boolean = synchronized(interpreterLock) {
        val desired = normalizeMogeAccelerator(targetAccelerator)
        if (interpreter != null && isReady && loadedRequestedAccelerator == desired) {
            return true
        }
        val buf = mappedModelBuffer ?: return false
        val t0 = System.currentTimeMillis()
        val ok = configureLoadedInterpreter(buf, targetAccelerator)
        if (!ok) {
            isReady = false
            return false
        }
        val interp = interpreter ?: run {
            isReady = false
            return false
        }
        modelArch = detectModelArch(interp)
        isReady = true
        loadError = null
        val elapsed = System.currentTimeMillis() - t0
        Log.i(TAG, "Reloaded MoGe interpreter in ${elapsed}ms ($activeAccelerator)")
        true
    }

    fun switchAccelerator(targetAccelerator: InferenceAccelerator): Boolean {
        preferredAccelerator = targetAccelerator
        return ensureInterpreterLoaded(targetAccelerator)
    }

    private fun downloadModelFromHuggingFace(
        sourceUrl: String,
        targetFile: File,
        minValidBytes: Long,
        label: String,
    ) {
        val partFile = File(targetFile.parentFile, "${targetFile.name}.part")
        if (partFile.exists()) partFile.delete()

        onStatusUpdate?.invoke("Connecting to Hugging Face for $label...")
        var currentUrl = URL(sourceUrl)
        var connection: HttpURLConnection? = null
        var redirects = 0

        while (redirects < 6) {
            val conn = (currentUrl.openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 60_000
                setRequestProperty("User-Agent", "VisLocMoGe3DScanner/3.0 Android")
            }
            val code = conn.responseCode
            if (code in listOf(301, 302, 303, 307, 308)) {
                val location = conn.getHeaderField("Location")
                    ?: throw IllegalStateException("Redirect $code missing Location header")
                conn.disconnect()
                currentUrl = URL(currentUrl, location)
                redirects++
            } else {
                connection = conn
                break
            }
        }

        val activeConn = connection ?: throw IllegalStateException("Too many redirects downloading $label")
        try {
            val responseCode = activeConn.responseCode
            if (responseCode != HttpURLConnection.HTTP_OK) {
                throw IllegalStateException("HTTP $responseCode downloading $label")
            }

            val totalBytes = activeConn.contentLengthLong
            var downloadedBytes = 0L
            var lastReportTime = System.currentTimeMillis()
            var lastReportedBytes = 0L

            activeConn.inputStream.buffered(64 * 1024).use { input ->
                FileOutputStream(partFile).use { output ->
                    val buffer = ByteArray(64 * 1024)
                    while (true) {
                        val read = input.read(buffer)
                        if (read == -1) break
                        output.write(buffer, 0, read)
                        downloadedBytes += read

                        val now = System.currentTimeMillis()
                        val elapsedSec = (now - lastReportTime) / 1000.0
                        if (elapsedSec >= 0.35 || (totalBytes > 0 && downloadedBytes == totalBytes)) {
                            val mbLoaded = downloadedBytes / (1024.0 * 1024.0)
                            val speedMb = if (elapsedSec > 0) {
                                ((downloadedBytes - lastReportedBytes) / (1024.0 * 1024.0)) / elapsedSec
                            } else 0.0
                            val msg = if (totalBytes > 0) {
                                val pct = (downloadedBytes * 100.0 / totalBytes).coerceIn(0.0, 100.0)
                                val mbTotal = totalBytes / (1024.0 * 1024.0)
                                String.format(
                                    Locale.US,
                                    "Downloading %s: %.0f%% (%.0f/%.0f MB • %.1f MB/s)",
                                    label, pct, mbLoaded, mbTotal, speedMb
                                )
                            } else {
                                String.format(
                                    Locale.US,
                                    "Downloading %s: %.1f MB (%.1f MB/s)",
                                    label, mbLoaded, speedMb
                                )
                            }
                            onStatusUpdate?.invoke(msg)
                            lastReportTime = now
                            lastReportedBytes = downloadedBytes
                        }
                    }
                    output.flush()
                }
            }

            if (partFile.length() < minValidBytes) {
                val got = partFile.length()
                partFile.delete()
                throw IllegalStateException("Downloaded $label incomplete ($got bytes)")
            }

            if (targetFile.exists()) targetFile.delete()
            if (!partFile.renameTo(targetFile)) {
                partFile.copyTo(targetFile, overwrite = true)
                partFile.delete()
            }
            Log.i(TAG, "Downloaded $label to ${targetFile.absolutePath} (${targetFile.length()} bytes)")
        } finally {
            activeConn.disconnect()
        }
    }

    private fun loadAssetModelFile(context: Context, modelName: String): MappedByteBuffer {
        context.assets.openFd(modelName).use { fileDescriptor ->
            FileInputStream(fileDescriptor.fileDescriptor).use { inputStream ->
                return inputStream.channel.map(
                    FileChannel.MapMode.READ_ONLY,
                    fileDescriptor.startOffset,
                    fileDescriptor.declaredLength
                )
            }
        }
    }

    private fun mapFileReadOnly(file: File): MappedByteBuffer {
        FileInputStream(file).use { inputStream ->
            return inputStream.channel.map(FileChannel.MapMode.READ_ONLY, 0, file.length())
        }
    }

    /**
     * Runs dense depth/geometry inference on a calibrated landscape RGB bitmap (`640x480` 4:3 preferred).
     * Automatically retries once on CPU XNNPACK if the GPU or NNAPI delegate fails or emits non-finite
     * outputs during the run.
     */
    fun runDenseInference(orientedLandscapeRgb: Bitmap): MogeDenseOutput? = synchronized(interpreterLock) {
        if (!isReady || interpreter == null) return@synchronized null
        val t0 = System.currentTimeMillis()
        try {
            val out = executeDenseInference(orientedLandscapeRgb)
            val usingHwDelegate = gpuDelegate != null || nnapiDelegate != null
            val delegateErrored = nnapiDelegate?.hasErrors() == true
            if (!usingHwDelegate || (!delegateErrored && isDenseOutputValid(out))) {
                Log.i(TAG, "runDenseInference ($activeAccelerator) completed in ${System.currentTimeMillis() - t0} ms")
                return@synchronized out
            }
            if (fallbackToCpu()) {
                val tRetry = System.currentTimeMillis()
                val cpuOut = executeDenseInference(orientedLandscapeRgb)
                Log.i(TAG, "runDenseInference ($activeAccelerator fallback) completed in ${System.currentTimeMillis() - tRetry} ms")
                return@synchronized cpuOut
            }
            Log.w(TAG, "runDenseInference produced invalid output on $activeAccelerator")
            out
        } catch (t: Throwable) {
            if ((gpuDelegate != null || nnapiDelegate != null) && fallbackToCpu()) {
                val tRetry = System.currentTimeMillis()
                val out = executeDenseInference(orientedLandscapeRgb)
                Log.i(TAG, "runDenseInference ($activeAccelerator fallback) completed in ${System.currentTimeMillis() - tRetry} ms")
                out
            } else {
                Log.e(TAG, "Dense MoGe inference failed", t)
                null
            }
        }
    }

    private fun isDenseOutputValid(out: MogeDenseOutput?): Boolean {
        if (out == null || !out.metricScale.isFinite()) return false
        val pts = out.pointsRaw
        if (pts.size < 3) return false
        val nPix = pts.size / 3
        val step = (nPix / 512).coerceAtLeast(1)
        var sampled = 0
        var finite = 0
        var nonZero = 0
        var i = 0
        while (i < nPix) {
            val px = pts[3 * i]
            val py = pts[3 * i + 1]
            val pz = pts[3 * i + 2]
            sampled++
            if (px.isFinite() && py.isFinite() && pz.isFinite()) {
                finite++
                if (abs(px) > 1e-6f || abs(py) > 1e-6f || abs(pz) > 1e-6f) {
                    nonZero++
                }
            }
            i += step
        }
        return sampled > 0 && finite * 10 >= sampled * 9 && nonZero > 0
    }

    private fun executeDenseInference(orientedLandscapeRgb: Bitmap): MogeDenseOutput? {
        val interp = interpreter ?: return null
        return when (modelArch) {
            MogeModelArch.MOGE2_VITS_480X640 -> {
                val inW = ThermalGeometryEngine.MOGE_IN_W
                val inH = ThermalGeometryEngine.MOGE_IN_H
                val outW = ThermalGeometryEngine.MOGE_OUT_W
                val outH = ThermalGeometryEngine.MOGE_OUT_H
                val scaledIn = cropResizeToExactSize(orientedLandscapeRgb, inW, inH)
                scaledIn.getPixels(mogeVitsPixels, 0, inW, 0, 0, inW, inH)

                mogeVitsInputFloatBuffer.rewind()
                for (pixel in mogeVitsPixels) {
                    mogeVitsInputFloatBuffer.put(((pixel shr 16) and 0xFF) / 255.0f)
                    mogeVitsInputFloatBuffer.put(((pixel shr 8) and 0xFF) / 255.0f)
                    mogeVitsInputFloatBuffer.put((pixel and 0xFF) / 255.0f)
                }

                mogeVitsInputBuffer.rewind()
                mogeVitsPointsBuffer.rewind()
                mogeVitsNormalsBuffer.rewind()
                mogeVitsMaskBuffer.rewind()
                mogeVitsScaleBuffer.rewind()

                val sigKeys = try { interp.signatureKeys?.toSet() ?: emptySet() } catch (_: Throwable) { emptySet() }
                if (sigKeys.contains("serving_default")) {
                    val sigIn = try { interp.getSignatureInputs("serving_default")?.toSet() ?: emptySet() } catch (_: Throwable) { emptySet() }
                    val sigOut = try { interp.getSignatureOutputs("serving_default")?.toSet() ?: emptySet() } catch (_: Throwable) { emptySet() }
                    if (sigIn.contains("image") && sigOut.containsAll(listOf("points", "normal", "mask", "metric_scale"))) {
                        val inMap = mapOf<String, Any>("image" to mogeVitsInputBuffer)
                        val outMap = mapOf<String, Any>(
                            "points" to mogeVitsPointsBuffer,
                            "normal" to mogeVitsNormalsBuffer,
                            "mask" to mogeVitsMaskBuffer,
                            "metric_scale" to mogeVitsScaleBuffer,
                        )
                        interp.runSignature(inMap, outMap, "serving_default")
                        val pts = FloatArray(outH * outW * 3)
                        mogeVitsPointsBuffer.rewind()
                        mogeVitsPointsBuffer.asFloatBuffer().get(pts)
                        val nrm = FloatArray(outH * outW * 3)
                        mogeVitsNormalsBuffer.rewind()
                        mogeVitsNormalsBuffer.asFloatBuffer().get(nrm)
                        val msk = FloatArray(outH * outW)
                        mogeVitsMaskBuffer.rewind()
                        mogeVitsMaskBuffer.asFloatBuffer().get(msk)
                        mogeVitsScaleBuffer.rewind()
                        val metricScale = mogeVitsScaleBuffer.asFloatBuffer().get(0)
                        val rgbU8 = bitmapToRgbU8(orientedLandscapeRgb, outW, outH)
                        return MogeDenseOutput(pts, nrm, msk, metricScale, false, rgbU8, outW, outH, modelArch)
                    }
                }

                // Positional fallback with output disambiguation
                val nPix = outH * outW
                val outCount = interp.outputTensorCount
                val outBufs = ArrayList<ByteBuffer>(outCount)
                val outMap = HashMap<Int, Any>(outCount)
                for (i in 0 until outCount) {
                    val shape = interp.getOutputTensor(i).shape()
                    val numEl = shape.fold(1) { acc, d -> acc * d }
                    val bb = ByteBuffer.allocateDirect(numEl * 4).order(ByteOrder.nativeOrder())
                    outBufs.add(bb)
                    outMap[i] = bb
                }
                interp.runForMultipleInputsOutputs(arrayOf<Any>(mogeVitsInputBuffer), outMap)
                val vec3Arrays = ArrayList<FloatArray>(2)
                var maskArr: FloatArray? = null
                var scaleVal = 1.0f
                for (bb in outBufs) {
                    bb.rewind()
                    val fb = bb.asFloatBuffer()
                    val arr = FloatArray(fb.remaining())
                    fb.get(arr)
                    when (arr.size) {
                        nPix * 3 -> vec3Arrays.add(arr)
                        nPix -> maskArr = arr
                        1 -> scaleVal = arr[0]
                    }
                }
                if (vec3Arrays.size < 2) {
                    throw IllegalStateException("Unexpected MoGe-2 480x640 output shapes")
                }
                val dev0 = ThermalGeometryEngine.unitVectorNormDeviation(vec3Arrays[0], 4)
                val dev1 = ThermalGeometryEngine.unitVectorNormDeviation(vec3Arrays[1], 4)
                val nrmArr = if (dev0 <= dev1) vec3Arrays[0] else vec3Arrays[1]
                val ptsArr = if (dev0 <= dev1) vec3Arrays[1] else vec3Arrays[0]
                val rgbU8 = bitmapToRgbU8(orientedLandscapeRgb, outW, outH)
                MogeDenseOutput(ptsArr, nrmArr, maskArr, scaleVal, false, rgbU8, outW, outH, modelArch)
            }

            MogeModelArch.MOGE3_672 -> {
                val scaled = cropResizeToExactSize(orientedLandscapeRgb, 518, 518)
                scaled.getPixels(pixels518, 0, 518, 0, 0, 518, 518)
                inputFloatBuffer518.rewind()
                val totalPixels = 518 * 518
                for (i in 0 until totalPixels) inputFloatBuffer518.put(((pixels518[i] shr 16) and 0xFF) / 255.0f)
                for (i in 0 until totalPixels) inputFloatBuffer518.put(((pixels518[i] shr 8) and 0xFF) / 255.0f)
                for (i in 0 until totalPixels) inputFloatBuffer518.put((pixels518[i] and 0xFF) / 255.0f)

                inputBuffer518.rewind()
                moge3PointsBuffer.rewind()
                moge3NormalsBuffer.rewind()
                moge3MaskBuffer.rewind()
                moge3FeaturesBuffer.rewind()
                val outputs = mutableMapOf<Int, Any>(
                    0 to moge3PointsBuffer,
                    1 to moge3NormalsBuffer,
                    2 to moge3MaskBuffer,
                    3 to moge3ScaleArray,
                    4 to moge3FeaturesBuffer,
                )
                interp.runForMultipleInputsOutputs(arrayOf<Any>(inputBuffer518), outputs)

                val metricScale = exp(moge3ScaleArray[0].toDouble()).toFloat()
                val outDim = 672
                val planeSize = outDim * outDim
                moge3PointsFloatBuffer.rewind()
                val pts = FloatArray(planeSize * 3)
                for (p in 0 until planeSize) {
                    val xOverZ = moge3PointsFloatBuffer.get(p)
                    val yOverZ = moge3PointsFloatBuffer.get(planeSize + p)
                    val logZ = moge3PointsFloatBuffer.get(planeSize * 2 + p)
                    val z = exp(logZ.toDouble()).toFloat() * metricScale
                    pts[3 * p] = xOverZ * z
                    pts[3 * p + 1] = yOverZ * z
                    pts[3 * p + 2] = z
                }
                moge3MaskBuffer.rewind()
                val msk = FloatArray(planeSize)
                moge3MaskBuffer.asFloatBuffer().get(msk)
                val rgbU8 = bitmapToRgbU8(orientedLandscapeRgb, outDim, outDim)
                MogeDenseOutput(pts, null, msk, metricScale, true, rgbU8, outDim, outDim, modelArch)
            }

            MogeModelArch.MOGE2_LEGACY_518 -> {
                val scaled = cropResizeToExactSize(orientedLandscapeRgb, 518, 518)
                scaled.getPixels(pixels518, 0, 518, 0, 0, 518, 518)
                inputFloatBuffer518.rewind()
                for (pixel in pixels518) {
                    inputFloatBuffer518.put(((pixel shr 16) and 0xFF) / 255.0f)
                    inputFloatBuffer518.put(((pixel shr 8) and 0xFF) / 255.0f)
                    inputFloatBuffer518.put((pixel and 0xFF) / 255.0f)
                }
                inputBuffer518.rewind()
                mogeV2OutputBuffer.rewind()
                val scaleArr = FloatArray(1)
                val outputs = mutableMapOf<Int, Any>(
                    0 to scaleArr,
                    1 to mogeV2OutputBuffer,
                )
                interp.runForMultipleInputsOutputs(arrayOf<Any>(inputBuffer518), outputs)
                val scale = if (scaleArr[0] > 0f) scaleArr[0] else 1.0f
                val outDim = 518
                val nPix = outDim * outDim
                mogeV2OutputFloatBuffer.rewind()
                val pts = FloatArray(nPix * 3)
                for (i in 0 until nPix * 3) {
                    pts[i] = mogeV2OutputFloatBuffer.get(i) * scale
                }
                val rgbU8 = bitmapToRgbU8(orientedLandscapeRgb, outDim, outDim)
                MogeDenseOutput(pts, null, null, scale, true, rgbU8, outDim, outDim, modelArch)
            }
        }
    }

    fun runInference(bitmap: Bitmap, stride: Int): Pair<FloatArray, FloatArray>? = synchronized(interpreterLock) {
        runInferenceWithColor(bitmap, bitmap, stride)
    }

    fun runInferenceWithColor(depthBitmap: Bitmap, colorBitmap: Bitmap, stride: Int): Pair<FloatArray, FloatArray>? =
        synchronized(interpreterLock) {
            val dense = runDenseInference(depthBitmap) ?: return@synchronized null
            val unproj = ThermalGeometryEngine.safeUnprojectMoGeGltf(
                points = dense.pointsRaw,
                normal = dense.normals,
                mask = dense.mask,
                metricScale = dense.metricScale,
                rgbU8 = dense.rgbU8,
                h = dense.outHeight,
                w = dense.outWidth,
                alreadyMetric = dense.alreadyMetric,
            )
            val colorU8 = bitmapToRgbU8(colorBitmap, dense.outWidth, dense.outHeight)
            val stepsX = (dense.outWidth + stride - 1) / stride
            val stepsY = (dense.outHeight + stride - 1) / stride
            val count = stepsX * stepsY
            val positions = FloatArray(count * 3)
            val colors = FloatArray(count * 3)
            var idx = 0
            var y = 0
            while (y < dense.outHeight) {
                var x = 0
                while (x < dense.outWidth) {
                    val p = y * dense.outWidth + x
                    positions[idx * 3] = unproj.ptsGridCv[3 * p]
                    positions[idx * 3 + 1] = unproj.ptsGridCv[3 * p + 1]
                    positions[idx * 3 + 2] = unproj.ptsGridCv[3 * p + 2]
                    colors[idx * 3] = (colorU8[3 * p].toInt() and 0xFF) / 255.0f
                    colors[idx * 3 + 1] = (colorU8[3 * p + 1].toInt() and 0xFF) / 255.0f
                    colors[idx * 3 + 2] = (colorU8[3 * p + 2].toInt() and 0xFF) / 255.0f
                    idx++
                    x += stride
                }
                y += stride
            }
            Pair(positions, colors)
        }

    fun sampleColors(bitmap: Bitmap, stride: Int = 4): FloatArray {
        val outW = outputWidth
        val outH = outputHeight
        val scaled = cropResizeToExactSize(bitmap, outW, outH)
        val pixels = IntArray(outW * outH)
        scaled.getPixels(pixels, 0, outW, 0, 0, outW, outH)

        val stepsX = (outW + stride - 1) / stride
        val stepsY = (outH + stride - 1) / stride
        val colors = FloatArray(stepsX * stepsY * 3)

        var idx = 0
        var y = 0
        while (y < outH) {
            var x = 0
            while (x < outW) {
                val pixel = pixels[y * outW + x]
                colors[idx * 3] = ((pixel shr 16) and 0xFF) / 255.0f
                colors[idx * 3 + 1] = ((pixel shr 8) and 0xFF) / 255.0f
                colors[idx * 3 + 2] = (pixel and 0xFF) / 255.0f
                idx++
                x += stride
            }
            y += stride
        }
        return colors
    }

    fun close() {
        synchronized(interpreterLock) {
            closeDelegateAndInterpreterOnly()
            isReady = false
        }
    }
}
