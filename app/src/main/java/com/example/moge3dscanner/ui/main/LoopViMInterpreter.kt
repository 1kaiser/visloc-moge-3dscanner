package com.example.moge3dscanner.ui.main

import android.content.Context
import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import android.graphics.Bitmap
import android.util.Log
import org.json.JSONObject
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
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.util.Locale
import kotlin.math.abs

enum class LoopViMShardKind {
    ENCODER_INT8,
    STEP_INT8,
    RAY_HEAD_FP16,
    DEPTH_HEAD_FP16,
}

data class LoopViMHostParams(
    val h: Int,
    val w: Int,
    val nPatches: Int,
    val nTokens: Int,
    val embedDim: Int,
    val memoryTokensPerView: Int,
    val cameraTokenRef: FloatArray,
    val cameraTokenOther: FloatArray,
    val registerTokens: Array<FloatArray>,
)

data class LoopViMInferenceResult(
    val poseViews: List<ThermalGeometryEngine.LoopViMPoseView>,
    val encodeMs: Long,
    val stepMs: Long,
    val decodeMs: Long,
    val acceleratorUsed: String,
)

/**
 * Sequential 5-shard on-device LoopViM LiteRT runner (`378x504`, `S=4` fast & `S=16` panoramic).
 * Downloads shards on-demand from `1kaiser/loopvim-moge3-thermal-webgpu` into `noBackupFilesDir`,
 * loads and executes **one shard at a time** (Encoder -> Step -> RayHead -> DepthHead),
 * and closes each shard immediately to keep peak mobile RAM within Redmi 13C 5G limits.
 */
object LoopViMInterpreter {

    private const val TAG = "LoopViMInterpreter"
    private const val HF_BASE_URL =
        "https://huggingface.co/1kaiser/loopvim-moge3-thermal-webgpu/resolve/main/litert/loopvim_378x504/"

    private const val FILE_HOST_PARAMS = "loopvim_host_params.json"
    private const val FILE_ENCODER = "loopvim_encoder_378x504_int8.tflite"
    private const val FILE_STEP_4 = "loopvim_step_4x378x504_int8.tflite"
    private const val FILE_STEP_16 = "loopvim_step_16x378x504_int8.tflite"
    private const val FILE_RAY_HEAD = "loopvim_ray_head_378x504_fp16.tflite"
    private const val FILE_DEPTH_HEAD = "loopvim_depth_head_378x504_fp16.tflite"

    private const val MIN_HOST_PARAMS_BYTES = 50L * 1024L
    private const val MIN_ENCODER_BYTES = 50L * 1024L * 1024L
    private const val MIN_STEP4_BYTES = 10L * 1024L * 1024L
    private const val MIN_STEP16_BYTES = 20L * 1024L * 1024L
    private const val MIN_RAY_BYTES = 5L * 1024L * 1024L
    private const val MIN_DEPTH_BYTES = 15L * 1024L * 1024L

    private fun modelsDir(context: Context): File =
        File(context.noBackupFilesDir, "models/loopvim").apply { mkdirs() }

    fun areShardsCached(context: Context, use16Views: Boolean): Boolean {
        val dir = modelsDir(context)
        val stepFile = if (use16Views) FILE_STEP_16 else FILE_STEP_4
        val minStep = if (use16Views) MIN_STEP16_BYTES else MIN_STEP4_BYTES
        return File(dir, FILE_HOST_PARAMS).length() >= MIN_HOST_PARAMS_BYTES &&
            File(dir, FILE_ENCODER).length() >= MIN_ENCODER_BYTES &&
            File(dir, stepFile).length() >= minStep &&
            File(dir, FILE_RAY_HEAD).length() >= MIN_RAY_BYTES &&
            File(dir, FILE_DEPTH_HEAD).length() >= MIN_DEPTH_BYTES
    }

    fun clearCache(context: Context): Boolean {
        return try {
            modelsDir(context).deleteRecursively()
        } catch (e: Exception) {
            Log.w(TAG, "Failed to clear LoopViM cache: ${e.message}")
            false
        }
    }

    /**
     * Runs the complete LoopViM pipeline across [orientedLandscapeFrames] (count must be 4 or 16).
     * Automatically downloads missing shards with progress updates, then executes sequentially.
     */
    fun runMultiViewPoses(
        context: Context,
        orientedLandscapeFrames: List<Bitmap>,
        numSteps: Int = 16,
        preferredAccelerator: InferenceAccelerator = ThermalCalibrationManager.getPreferredAccelerator(context),
        onProgress: (status: String, fraction: Float) -> Unit = { _, _ -> },
    ): LoopViMInferenceResult {
        val sCount = orientedLandscapeFrames.size
        require(sCount == 4 || sCount == 16) {
            "LoopViM supports fixed batch S=4 or S=16 views (got $sCount)"
        }
        val stepFile = if (sCount == 16) FILE_STEP_16 else FILE_STEP_4
        val minStepBytes = if (sCount == 16) MIN_STEP16_BYTES else MIN_STEP4_BYTES

        val dir = modelsDir(context)
        val requiredFiles = listOf(
            Triple(FILE_HOST_PARAMS, MIN_HOST_PARAMS_BYTES, "LoopViM Host Params"),
            Triple(FILE_ENCODER, MIN_ENCODER_BYTES, "LoopViM Encoder INT8"),
            Triple(stepFile, minStepBytes, "LoopViM Step S=$sCount INT8"),
            Triple(FILE_RAY_HEAD, MIN_RAY_BYTES, "LoopViM Ray Head FP16"),
            Triple(FILE_DEPTH_HEAD, MIN_DEPTH_BYTES, "LoopViM Depth Head FP16"),
        )

        for ((idx, spec) in requiredFiles.withIndex()) {
            val (fname, minBytes, label) = spec
            val target = File(dir, fname)
            if (!target.exists() || target.length() < minBytes) {
                val baseFrac = idx.toFloat() / requiredFiles.size
                val spanFrac = 0.40f / requiredFiles.size
                downloadFile(
                    sourceUrl = "$HF_BASE_URL$fname",
                    targetFile = target,
                    minValidBytes = minBytes,
                    label = label,
                ) { msg, dlFrac ->
                    onProgress(msg, (baseFrac * 0.40f + dlFrac * spanFrac).coerceIn(0f, 0.40f))
                }
            }
        }

        val hostParams = parseHostParams(File(dir, FILE_HOST_PARAMS))
        val h = hostParams.h
        val w = hostParams.w
        val nPatches = hostParams.nPatches
        val nTokens = hostParams.nTokens
        val dim = hostParams.embedDim
        val memLen = sCount * hostParams.memoryTokensPerView

        // Prepare NHWC float32 [1, 378, 504, 3] buffers
        onProgress("Preparing $sCount views (${w}x${h}) for LoopViM...", 0.42f)
        val framesNhwc = Array<FloatArray?>(sCount) { s ->
            val src = orientedLandscapeFrames[s]
            val bmp = MogeInterpreter.cropResizeToExactSize(src, w, h)
            val px = IntArray(h * w)
            bmp.getPixels(px, 0, w, 0, 0, w, h)
            if (bmp !== src && !bmp.isRecycled) bmp.recycle()
            val arr = FloatArray(h * w * 3)
            for (i in px.indices) {
                val p = px[i]
                arr[3 * i] = ((p shr 16) and 0xFF) / 255.0f
                arr[3 * i + 1] = ((p shr 8) and 0xFF) / 255.0f
                arr[3 * i + 2] = (p and 0xFF) / 255.0f
            }
            arr
        }

        // ---------------------------------------------------------------------
        // Phase 1: Shared DINOv2-B/14 Encoder Shard (one view at a time)
        // ---------------------------------------------------------------------
        val tEnc0 = System.currentTimeMillis()
        var x0: FloatArray? = FloatArray(sCount * nTokens * dim)
        val encAccel = runWithShardInterpreter(
            modelFile = File(dir, FILE_ENCODER),
            shardKind = LoopViMShardKind.ENCODER_INT8,
            preferredAccelerator = preferredAccelerator,
            context = context,
            validateResult = { isFloatArrayValid(x0!!) },
        ) { interp, _ ->
            val imgBuf = ByteBuffer.allocateDirect(h * w * 3 * 4).order(ByteOrder.nativeOrder())
            val outBuf = ByteBuffer.allocateDirect(nPatches * dim * 4).order(ByteOrder.nativeOrder())
            val patchTokens = FloatArray(nPatches * dim)
            val useSig = hasSignature(interp, "serving_default", listOf("image"), listOf("patch_tokens"))
            val x0Target = x0!!

            for (s in 0 until sCount) {
                onProgress("LoopViM Encoder: view ${s + 1}/$sCount...", 0.44f + 0.14f * ((s + 1f) / sCount))
                imgBuf.rewind()
                imgBuf.asFloatBuffer().put(framesNhwc[s]!!)
                imgBuf.rewind()
                outBuf.rewind()

                if (useSig) {
                    interp.runSignature(mapOf("image" to imgBuf), mapOf("patch_tokens" to outBuf), "serving_default")
                } else {
                    interp.runForMultipleInputsOutputs(arrayOf<Any>(imgBuf), mutableMapOf<Int, Any>(0 to outBuf))
                }
                outBuf.rewind()
                outBuf.asFloatBuffer().get(patchTokens)

                val baseOff = s * nTokens * dim
                val camTok = if (s == 0) hostParams.cameraTokenRef else hostParams.cameraTokenOther
                camTok.copyInto(x0Target, baseOff)
                for (r in 0 until hostParams.registerTokens.size.coerceAtMost(4)) {
                    hostParams.registerTokens[r].copyInto(x0Target, baseOff + (1 + r) * dim)
                }
                patchTokens.copyInto(x0Target, baseOff + 5 * dim)
            }
        }
        framesNhwc.fill(null)
        val encodeMs = System.currentTimeMillis() - tEnc0

        // ---------------------------------------------------------------------
        // Phase 2: Persistent-Memory Recurrent Step Shard (ping-pong buffers)
        // ---------------------------------------------------------------------
        val tStep0 = System.currentTimeMillis()
        val zFinal = FloatArray(sCount * nTokens * dim)
        val stepAccel = runWithShardInterpreter(
            modelFile = File(dir, stepFile),
            shardKind = LoopViMShardKind.STEP_INT8,
            preferredAccelerator = preferredAccelerator,
            context = context,
            validateResult = { isFloatArrayValid(zFinal) },
        ) { interp, _ ->
            val tokBytes = sCount * nTokens * dim * 4
            val memBytes = memLen * dim * 4

            var tokIn = ByteBuffer.allocateDirect(tokBytes).order(ByteOrder.nativeOrder())
            var tokOut = ByteBuffer.allocateDirect(tokBytes).order(ByteOrder.nativeOrder())
            var memIn = ByteBuffer.allocateDirect(memBytes).order(ByteOrder.nativeOrder())
            var memOut = ByteBuffer.allocateDirect(memBytes).order(ByteOrder.nativeOrder())
            val tPairBuf = ByteBuffer.allocateDirect(2 * 4).order(ByteOrder.nativeOrder())
            val useInitBuf = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())

            tokIn.rewind()
            tokIn.asFloatBuffer().put(x0!!)
            memIn.rewind()
            val zerosMem = FloatArray(memLen * dim)
            memIn.asFloatBuffer().put(zerosMem)

            val useSig = hasSignature(
                interp,
                "serving_default",
                listOf("tokens", "memory", "t_pair", "use_init"),
                listOf("tokens_out", "memory_out"),
            )

            // Resolve positional fallback mapping once if needed
            val inNameToIdx = if (!useSig) mapTensorNamesByIndex(interp, isInput = true) else emptyMap()
            val outNameToIdx = if (!useSig) mapTensorNamesByIndex(interp, isInput = false) else emptyMap()

            val ts = FloatArray(numSteps) { idx ->
                if (numSteps > 1) idx.toFloat() / (numSteps - 1).toFloat() else 0.0f
            }

            for (i in 0 until numSteps) {
                onProgress("LoopViM Persistent Memory: step ${i + 1}/$numSteps (S=$sCount)...", 0.58f + 0.24f * ((i + 1f) / numSteps))
                val t0 = ts[i]
                val t1 = if (i + 1 < numSteps) ts[i + 1] else 1.0f

                tPairBuf.rewind()
                tPairBuf.asFloatBuffer().put(floatArrayOf(t0, t1))
                tPairBuf.rewind()

                useInitBuf.rewind()
                useInitBuf.asFloatBuffer().put(floatArrayOf(if (i == 0) 1.0f else 0.0f))
                useInitBuf.rewind()

                tokIn.rewind()
                memIn.rewind()
                tokOut.rewind()
                memOut.rewind()

                if (useSig) {
                    val inMap = mapOf<String, Any>(
                        "tokens" to tokIn,
                        "memory" to memIn,
                        "t_pair" to tPairBuf,
                        "use_init" to useInitBuf,
                    )
                    val outMap = mapOf<String, Any>(
                        "tokens_out" to tokOut,
                        "memory_out" to memOut,
                    )
                    interp.runSignature(inMap, outMap, "serving_default")
                } else {
                    val inArr = Array<Any>(4) { ByteBuffer.allocate(0) }
                    inArr[inNameToIdx["tokens"] ?: 0] = tokIn
                    inArr[inNameToIdx["memory"] ?: 1] = memIn
                    inArr[inNameToIdx["t_pair"] ?: 2] = tPairBuf
                    inArr[inNameToIdx["use_init"] ?: 3] = useInitBuf
                    val outMap = mutableMapOf<Int, Any>(
                        (outNameToIdx["tokens_out"] ?: 1) to tokOut,
                        (outNameToIdx["memory_out"] ?: 0) to memOut,
                    )
                    interp.runForMultipleInputsOutputs(inArr, outMap)
                }

                // Swap ping-pong buffers without extra copies
                val tmpTok = tokIn; tokIn = tokOut; tokOut = tmpTok
                val tmpMem = memIn; memIn = memOut; memOut = tmpMem
            }

            tokIn.rewind()
            tokIn.asFloatBuffer().get(zFinal)
        }
        x0 = null
        val stepMs = System.currentTimeMillis() - tStep0

        // ---------------------------------------------------------------------
        // Phase 3: Ray & Pose Head Shard -> pose_enc [S, 9]
        // ---------------------------------------------------------------------
        val tDec0 = System.currentTimeMillis()
        val tRay0 = tDec0
        val poses = Array(sCount) { FloatArray(9) }
        val rayAccel = runWithShardInterpreter(
            modelFile = File(dir, FILE_RAY_HEAD),
            shardKind = LoopViMShardKind.RAY_HEAD_FP16,
            preferredAccelerator = preferredAccelerator,
            context = context,
            validateResult = {
                poses.all { p ->
                    p.all { it.isFinite() } &&
                        (p[3] * p[3] + p[4] * p[4] + p[5] * p[5] + p[6] * p[6]) > 1e-6f
                }
            },
        ) { interp, _ ->
            val zBuf = ByteBuffer.allocateDirect(nTokens * dim * 4).order(ByteOrder.nativeOrder())
            val raysBuf = ByteBuffer.allocateDirect(h * w * 6 * 4).order(ByteOrder.nativeOrder())
            val poseBuf = ByteBuffer.allocateDirect(9 * 4).order(ByteOrder.nativeOrder())
            val useSig = hasSignature(interp, "serving_default", listOf("tokens"), listOf("rays", "pose_enc"))
            val outIdxMap = if (!useSig) {
                var rIdx = 0; var pIdx = 1
                for (oi in 0 until interp.outputTensorCount) {
                    val el = interp.getOutputTensor(oi).numElements()
                    if (el == 9) pIdx = oi else rIdx = oi
                }
                Pair(rIdx, pIdx)
            } else {
                Pair(0, 1)
            }

            for (s in 0 until sCount) {
                onProgress("LoopViM Ray/Pose Head: view ${s + 1}/$sCount...", 0.82f + 0.08f * ((s + 1f) / sCount))
                zBuf.rewind()
                zBuf.asFloatBuffer().put(zFinal, s * nTokens * dim, nTokens * dim)
                zBuf.rewind()
                raysBuf.rewind()
                poseBuf.rewind()

                if (useSig) {
                    interp.runSignature(
                        mapOf("tokens" to zBuf),
                        mapOf("rays" to raysBuf, "pose_enc" to poseBuf),
                        "serving_default",
                    )
                } else {
                    interp.runForMultipleInputsOutputs(
                        arrayOf<Any>(zBuf),
                        mutableMapOf<Int, Any>(outIdxMap.first to raysBuf, outIdxMap.second to poseBuf),
                    )
                }
                poseBuf.rewind()
                poseBuf.asFloatBuffer().get(poses[s])
            }
        }
        val rayMs = System.currentTimeMillis() - tRay0

        // ---------------------------------------------------------------------
        // Phase 4: ConvStack Depth Head Shard -> depth [S, 378, 504], depth_conf
        // ---------------------------------------------------------------------
        val tDepth0 = System.currentTimeMillis()
        val nPix = h * w
        val depths = Array(sCount) { FloatArray(0) }
        val confs = Array(sCount) { FloatArray(0) }
        val depthAccel = runWithShardInterpreter(
            modelFile = File(dir, FILE_DEPTH_HEAD),
            shardKind = LoopViMShardKind.DEPTH_HEAD_FP16,
            preferredAccelerator = preferredAccelerator,
            context = context,
            validateResult = { isDepthHeadOutputsValid(depths, confs, sCount, nPix) },
        ) { interp, _ ->
            val zBuf = ByteBuffer.allocateDirect(nTokens * dim * 4).order(ByteOrder.nativeOrder())
            val depthBuf = ByteBuffer.allocateDirect(nPix * 4).order(ByteOrder.nativeOrder())
            val confBuf = ByteBuffer.allocateDirect(nPix * 4).order(ByteOrder.nativeOrder())
            val useSig = hasSignature(interp, "serving_default", listOf("tokens"), listOf("depth", "depth_conf"))
            val (depthIdx, confIdx) = if (!useSig) {
                val names = mapTensorNamesByIndex(interp, isInput = false)
                Pair(names["depth"] ?: 0, names["depth_conf"] ?: 1)
            } else {
                Pair(0, 1)
            }

            for (s in 0 until sCount) {
                onProgress("LoopViM Depth Head: view ${s + 1}/$sCount...", 0.90f + 0.08f * ((s + 1f) / sCount))
                zBuf.rewind()
                zBuf.asFloatBuffer().put(zFinal, s * nTokens * dim, nTokens * dim)
                zBuf.rewind()
                depthBuf.rewind()
                confBuf.rewind()

                if (useSig) {
                    interp.runSignature(
                        mapOf("tokens" to zBuf),
                        mapOf("depth" to depthBuf, "depth_conf" to confBuf),
                        "serving_default",
                    )
                } else {
                    interp.runForMultipleInputsOutputs(
                        arrayOf<Any>(zBuf),
                        mutableMapOf<Int, Any>(depthIdx to depthBuf, confIdx to confBuf),
                    )
                }

                val depthArr = FloatArray(nPix)
                val confArr = FloatArray(nPix)
                depthBuf.rewind()
                depthBuf.asFloatBuffer().get(depthArr)
                confBuf.rewind()
                confBuf.asFloatBuffer().get(confArr)
                depths[s] = depthArr
                confs[s] = confArr
            }
        }

        val poseViews = ArrayList<ThermalGeometryEngine.LoopViMPoseView>(sCount)
        for (s in 0 until sCount) {
            val worldPtsGl = ThermalGeometryEngine.unprojectLoopViMViewGltf(depths[s], poses[s], h, w)
            poseViews.add(
                ThermalGeometryEngine.LoopViMPoseView(
                    depth = depths[s],
                    conf = confs[s],
                    poseEnc = poses[s],
                    worldPtsGl = worldPtsGl,
                )
            )
        }
        val depthMs = System.currentTimeMillis() - tDepth0
        val decodeMs = System.currentTimeMillis() - tDec0

        Log.i(
            TAG,
            "LoopViM shard timings (S=$sCount, R=$numSteps): encode=${encodeMs}ms [$encAccel], " +
                "step=${stepMs}ms [$stepAccel], ray=${rayMs}ms [$rayAccel], depth=${depthMs}ms [$depthAccel]"
        )

        val accelSummary = if (
            encAccel == stepAccel &&
            stepAccel == rayAccel &&
            rayAccel == depthAccel
        ) {
            encAccel
        } else {
            "${shortAccelTag(encAccel)}/${shortAccelTag(stepAccel)}/${shortAccelTag(rayAccel)}/${shortAccelTag(depthAccel)}"
        }

        onProgress("LoopViM pose extraction complete.", 0.99f)
        return LoopViMInferenceResult(
            poseViews = poseViews,
            encodeMs = encodeMs,
            stepMs = stepMs,
            decodeMs = decodeMs,
            acceleratorUsed = accelSummary,
        )
    }

    private fun shortAccelTag(accel: String): String = when {
        accel.startsWith("CPU") -> "CPU"
        accel.startsWith("GPU") -> "GPU"
        accel.startsWith("NPU") -> "NPU"
        else -> accel
    }

    private fun isFloatArrayValid(arr: FloatArray): Boolean {
        if (arr.isEmpty()) return false
        val step = (arr.size / 1024).coerceAtLeast(1)
        var nonZero = false
        var i = 0
        while (i < arr.size) {
            val v = arr[i]
            if (!v.isFinite()) return false
            if (abs(v) > 1e-6f) nonZero = true
            i += step
        }
        return nonZero
    }

    private fun isDepthHeadOutputsValid(
        depths: Array<FloatArray>,
        confs: Array<FloatArray>,
        sCount: Int,
        nPix: Int,
    ): Boolean {
        if (depths.size != sCount || confs.size != sCount) return false
        for (s in 0 until sCount) {
            val depthArr = depths[s]
            val confArr = confs[s]
            if (depthArr.size != nPix || confArr.size != nPix) return false

            var finiteDepths = 0
            var finiteConfs = 0
            val sampleStep = 4
            val sampleCap = (nPix + sampleStep - 1) / sampleStep
            val sampled = FloatArray(sampleCap)
            var sampledCount = 0

            for (i in 0 until nPix) {
                val d = depthArr[i]
                if (d.isFinite()) {
                    finiteDepths++
                    if (i % sampleStep == 0 && d > 0f) {
                        sampled[sampledCount++] = d
                    }
                }
                if (confArr[i].isFinite()) {
                    finiteConfs++
                }
            }
            if (finiteDepths * 100 < nPix * 95) return false
            if (finiteConfs * 100 < nPix * 90) return false
            if (sampledCount < 16) return false

            sampled.sort(0, sampledCount)
            val medianDepth = sampled[sampledCount / 2]
            if (!medianDepth.isFinite() || medianDepth !in 0.05f..50.0f) return false
        }
        return true
    }

    private fun runWithShardInterpreter(
        modelFile: File,
        shardKind: LoopViMShardKind,
        preferredAccelerator: InferenceAccelerator = InferenceAccelerator.CPU_XNNPACK,
        context: Context,
        validateResult: (() -> Boolean)? = null,
        block: (Interpreter, String) -> Unit,
    ): String {
        val buf = mapFileReadOnly(modelFile)
        val tryGpu = preferredAccelerator == InferenceAccelerator.GPU_OPENCL ||
            (preferredAccelerator == InferenceAccelerator.HYBRID_AUTO &&
                (shardKind == LoopViMShardKind.RAY_HEAD_FP16 || shardKind == LoopViMShardKind.DEPTH_HEAD_FP16))
        val tryNnapi = preferredAccelerator == InferenceAccelerator.NNAPI_NPU

        if (tryGpu) {
            var gpuSupported = false
            var bestOpts: GpuDelegate.Options? = null
            try {
                CompatibilityList().use { compat ->
                    gpuSupported = compat.isDelegateSupportedOnThisDevice
                    if (gpuSupported) bestOpts = compat.bestOptionsForThisDevice
                }
            } catch (_: Throwable) {}

            if (gpuSupported) {
                var delegate: GpuDelegate? = null
                var interp: Interpreter? = null
                try {
                    delegate = if (bestOpts != null) GpuDelegate(bestOpts) else GpuDelegate()
                    val opts = Interpreter.Options().apply { addDelegate(delegate) }
                    buf.rewind()
                    interp = Interpreter(buf, opts)
                    block(interp, "GPU")
                    if (validateResult != null && !validateResult.invoke()) {
                        throw IllegalStateException("GPU output validation failed on ${modelFile.name}")
                    }
                    return "GPU"
                } catch (t: Throwable) {
                    Log.w(TAG, "GPU execution failed on ${modelFile.name}; falling back to CPU (${t.message})")
                } finally {
                    try { interp?.close() } catch (_: Throwable) {}
                    try { delegate?.close() } catch (_: Throwable) {}
                }
            }
        } else if (tryNnapi) {
            var delegate: NnApiDelegate? = null
            var interp: Interpreter? = null
            try {
                val nnapiOpts = NnApiDelegate.Options().apply {
                    setExecutionPreference(NnApiDelegate.Options.EXECUTION_PREFERENCE_SUSTAINED_SPEED)
                    setUseNnapiCpu(false)
                    setAllowFp16(true)
                    setCacheDir(context.codeCacheDir.absolutePath)
                    setModelToken(modelFile.name)
                }
                delegate = NnApiDelegate(nnapiOpts)
                val opts = Interpreter.Options().apply { addDelegate(delegate) }
                buf.rewind()
                interp = Interpreter(buf, opts)
                if (delegate.hasErrors()) {
                    throw IllegalStateException("NNAPI init error errno=${delegate.getNnapiErrno()}")
                }
                block(interp, "NPU (NNAPI)")
                if (delegate.hasErrors()) {
                    throw IllegalStateException("NNAPI runtime error errno=${delegate.getNnapiErrno()}")
                }
                if (validateResult != null && !validateResult.invoke()) {
                    throw IllegalStateException("NNAPI output validation failed on ${modelFile.name}")
                }
                return "NPU (NNAPI)"
            } catch (t: Throwable) {
                Log.w(TAG, "NNAPI execution failed on ${modelFile.name}; falling back to CPU (${t.message})")
            } finally {
                try { interp?.close() } catch (_: Throwable) {}
                try { delegate?.close() } catch (_: Throwable) {}
            }
        }

        buf.rewind()
        val numThreads = Runtime.getRuntime().availableProcessors().coerceIn(4, 6)
        val cpuOpts = Interpreter.Options().apply {
            setNumThreads(numThreads)
            setUseXNNPACK(true)
        }
        val cpuInterp = Interpreter(buf, cpuOpts)
        try {
            block(cpuInterp, "CPU (${numThreads}T XNNPACK)")
            return "CPU (${numThreads}T XNNPACK)"
        } finally {
            try { cpuInterp.close() } catch (_: Throwable) {}
        }
    }

    private fun hasSignature(
        interp: Interpreter,
        key: String,
        requiredInputs: List<String>,
        requiredOutputs: List<String>,
    ): Boolean {
        return try {
            val keys = interp.signatureKeys?.toSet() ?: return false
            if (!keys.contains(key)) return false
            val ins = interp.getSignatureInputs(key)?.toSet() ?: emptySet()
            val outs = interp.getSignatureOutputs(key)?.toSet() ?: emptySet()
            ins.containsAll(requiredInputs) && outs.containsAll(requiredOutputs)
        } catch (_: Throwable) {
            false
        }
    }

    private fun mapTensorNamesByIndex(interp: Interpreter, isInput: Boolean): Map<String, Int> {
        val count = if (isInput) interp.inputTensorCount else interp.outputTensorCount
        val out = HashMap<String, Int>(count)
        for (i in 0 until count) {
            val rawName = (if (isInput) interp.getInputTensor(i).name() else interp.getOutputTensor(i).name()) ?: ""
            val clean = rawName.substringBefore(":").removePrefix("serving_default_").removePrefix("StatefulPartitionedCall_")
            if (clean.isNotEmpty()) out[clean] = i
        }
        return out
    }

    private fun parseHostParams(file: File): LoopViMHostParams {
        val json = JSONObject(file.readText(Charsets.UTF_8))
        val camRefArr = json.getJSONArray("camera_token_ref")
        val camOtherArr = json.getJSONArray("camera_token_other")
        val regOuter = json.getJSONArray("register_token")

        val camRef = FloatArray(camRefArr.length()) { i -> camRefArr.getDouble(i).toFloat() }
        val camOther = FloatArray(camOtherArr.length()) { i -> camOtherArr.getDouble(i).toFloat() }
        val regTokens = Array(regOuter.length()) { r ->
            val inner = regOuter.getJSONArray(r)
            FloatArray(inner.length()) { c -> inner.getDouble(c).toFloat() }
        }

        return LoopViMHostParams(
            h = json.optInt("H", ThermalGeometryEngine.SOLV_H),
            w = json.optInt("W", ThermalGeometryEngine.SOLV_W),
            nPatches = json.optInt("n_patches", 972),
            nTokens = json.optInt("n_tokens", 977),
            embedDim = json.optInt("embed_dim", 768),
            memoryTokensPerView = json.optInt("memory_tokens_per_view", 69),
            cameraTokenRef = camRef,
            cameraTokenOther = camOther,
            registerTokens = regTokens,
        )
    }

    private fun mapFileReadOnly(file: File): MappedByteBuffer {
        FileInputStream(file).use { inputStream ->
            return inputStream.channel.map(FileChannel.MapMode.READ_ONLY, 0, file.length())
        }
    }

    private fun downloadFile(
        sourceUrl: String,
        targetFile: File,
        minValidBytes: Long,
        label: String,
        onProgress: (String, Float) -> Unit,
    ) {
        val partFile = File(targetFile.parentFile, "${targetFile.name}.part")
        if (partFile.exists()) partFile.delete()

        onProgress("Connecting to Hugging Face for $label...", 0f)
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
                            val frac = if (totalBytes > 0) {
                                (downloadedBytes.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f)
                            } else 0.5f
                            val msg = if (totalBytes > 0) {
                                val pct = frac * 100.0
                                val mbTotal = totalBytes / (1024.0 * 1024.0)
                                String.format(
                                    Locale.US,
                                    "Downloading %s: %.0f%% (%.0f/%.0f MB • %.1f MB/s)",
                                    label, pct, mbLoaded, mbTotal, speedMb
                                )
                            } else {
                                String.format(Locale.US, "Downloading %s: %.1f MB", label, mbLoaded)
                            }
                            onProgress(msg, frac)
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
            Log.i(TAG, "Cached $label (${targetFile.length()} bytes)")
        } finally {
            activeConn.disconnect()
        }
    }
}
