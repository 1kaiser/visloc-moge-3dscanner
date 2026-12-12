package com.example.moge3dscanner.ui.main

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import com.example.moge3dscanner.geometry.ThermalAlignmentTxt
import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class DatasetFrameSpec(
    val rgbFile: File,
    val prefix: String,
    val rawFile: File?,
    val thermalPngFile: File?,
    val matFile: File?,
)

data class DatasetAlignmentResult(
    val records: List<ThermalAlignmentTxt.FrameAlignmentRecord>,
    val summaryFile: File,
    val alignDir: File,
    val elapsedMs: Long,
    val backendUsed: String,
    val cachedHits: Int,
    val computedCount: Int,
)

/**
 * Parallel 4-thread Stage-1 RGB <-> HT-203U Raw Thermal pre-alignment engine that computes
 * per-frame sharpness, IMU inter-frame delta, CSV sync skew, and 2D structural-edge calibration,
 * persists one `align/<prefix>_align.txt` sidecar per frame, and writes `<dataset>/alignment_summary.txt`.
 */
object ParallelThermalAligner {

    private const val TAG = "ParallelThermalAligner"
    internal const val WORK_W = 160
    internal const val WORK_H = 120
    private const val WORKER_THREADS = 4

    fun discoverDatasetFrames(dir: File): List<DatasetFrameSpec> {
        val files = dir.listFiles() ?: return emptyList()
        val rgbFiles = files.filter { f ->
            if (!f.isFile) return@filter false
            val lower = f.name.lowercase(Locale.US)
            val isImg = lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".png")
            isImg &&
                !lower.contains("_thermal.") &&
                !lower.contains("_fused.") &&
                !lower.startsWith("moge_thermal_") &&
                !lower.startsWith("moge_fused_")
        }.sortedBy { it.name }

        return rgbFiles.map { rgb ->
            val name = rgb.name
            val stem = name.substringBeforeLast(".")
            val rawCand: File?
            val pngCand: File?
            val matCand: File?
            val prefix: String
            if (name.startsWith("moge_rgb_")) {
                val ts = stem.removePrefix("moge_rgb_")
                prefix = ts
                rawCand = listOf(
                    File(dir, "moge_thermal_${ts}.raw"),
                    File(dir, "${ts}_thermal.raw"),
                ).firstOrNull { it.exists() }
                pngCand = listOf(
                    File(dir, "moge_thermal_${ts}.png"),
                    File(dir, "moge_thermal_${ts}.jpg"),
                    File(dir, "${ts}_thermal.png"),
                ).firstOrNull { it.exists() }
                matCand = File(dir, "$ts.mat").takeIf { it.exists() }
            } else {
                prefix = stem.removeSuffix("_rgb")
                rawCand = listOf(
                    File(dir, "${prefix}_thermal.raw"),
                    File(dir, "${stem}_thermal.raw"),
                ).firstOrNull { it.exists() }
                pngCand = listOf(
                    File(dir, "${prefix}_thermal.png"),
                    File(dir, "${prefix}_thermal.jpg"),
                    File(dir, "${stem}_thermal.png"),
                ).firstOrNull { it.exists() }
                matCand = File(dir, "$prefix.mat").takeIf { it.exists() }
            }
            DatasetFrameSpec(rgb, prefix, rawCand, pngCand, matCand)
        }
    }

    fun countAlignedTxtFiles(datasetDir: File): Pair<Int, Boolean> {
        val alignDir = File(datasetDir, "align")
        val txtCount = alignDir.listFiles { f ->
            f.isFile && f.name.endsWith("_align.txt")
        }?.size ?: 0
        val hasSummary = File(datasetDir, "alignment_summary.txt").exists()
        return Pair(txtCount, hasSummary)
    }

    fun parseFramesCsvSkewMap(framesCsvFile: File): Map<String, Long> {
        if (!framesCsvFile.exists() || !framesCsvFile.isFile) return emptyMap()
        val lines = framesCsvFile.readLines()
        if (lines.isEmpty()) return emptyMap()

        var idxCol = 0
        var skewCol = 3
        var rgbCol = 4
        var startLine = 0

        val headerCols = lines[0].split(',').map { it.trim().lowercase(Locale.US) }
        if (headerCols.contains("sync_skew_ms")) {
            idxCol = headerCols.indexOf("frame_idx")
            skewCol = headerCols.indexOf("sync_skew_ms")
            rgbCol = headerCols.indexOf("rgb_file")
            startLine = 1
        }

        val skewMap = HashMap<String, Long>()
        for (i in startLine until lines.size) {
            val line = lines[i].trim()
            if (line.isEmpty()) continue
            val cols = line.split(',')
            if (skewCol !in cols.indices) continue
            val skew = cols[skewCol].trim().toLongOrNull() ?: continue
            if (skew < 0L) continue

            if (rgbCol in cols.indices) {
                val rgbName = cols[rgbCol].trim()
                if (rgbName.isNotEmpty()) {
                    skewMap[rgbName] = skew
                    val stem = rgbName.substringBeforeLast('.')
                    skewMap[stem] = skew
                    if (rgbName.startsWith("moge_rgb_")) {
                        skewMap[stem.removePrefix("moge_rgb_")] = skew
                    } else if (stem.endsWith("_rgb")) {
                        skewMap[stem.removeSuffix("_rgb")] = skew
                    }
                }
            }
            if (idxCol in cols.indices) {
                val rawIdx = cols[idxCol].trim()
                if (rawIdx.isNotEmpty()) {
                    skewMap[rawIdx] = skew
                    rawIdx.toIntOrNull()?.let { idxInt ->
                        skewMap[String.format(Locale.US, "%08d", idxInt)] = skew
                    }
                }
            }
        }
        return skewMap
    }

    fun parseMatFile3x3(matFile: File): FloatArray? {
        if (!matFile.exists() || !matFile.isFile) return null
        return try {
            val lines = matFile.readLines().map { it.trim() }.filter { it.isNotEmpty() }
            if (lines.size < 3) return null
            val row0 = lines[0].split(Regex("\\s+")).mapNotNull { it.toFloatOrNull() }
            val row1 = lines[1].split(Regex("\\s+")).mapNotNull { it.toFloatOrNull() }
            val row2 = lines[2].split(Regex("\\s+")).mapNotNull { it.toFloatOrNull() }
            if (row0.size < 3 || row1.size < 3 || row2.size < 3) return null
            val mat = floatArrayOf(
                row0[0], -row0[1], -row0[2],
                row1[0], -row1[1], -row1[2],
                row2[0], -row2[1], -row2[2],
            )
            if (mat.all { it.isFinite() }) mat else null
        } catch (e: Exception) {
            Log.w(TAG, "Could not parse .mat file ${matFile.name}", e)
            null
        }
    }

    suspend fun alignDatasetToTxt(
        datasetDir: File,
        frameSpecs: List<DatasetFrameSpec> = discoverDatasetFrames(datasetDir),
        radioSettings: RadiometricAlignmentSettings,
        rotatePortraitRgbCcw: Boolean = true,
        forceRecompute: Boolean = false,
        recommendedKeyframeCount: Int = 10,
        onProgress: (current: Int, total: Int, status: String) -> Unit = { _, _, _ -> },
    ): DatasetAlignmentResult = alignDatasetWithLoaderToTxt(
        datasetDir = datasetDir,
        frameSpecs = frameSpecs,
        radioSettings = radioSettings,
        rotatePortraitRgbCcw = rotatePortraitRgbCcw,
        forceRecompute = forceRecompute,
        recommendedKeyframeCount = recommendedKeyframeCount,
        enableGles = true,
        rgbLoader = { spec, rotCcw -> decodeRgbToWorkingGrid(spec.rgbFile, rotCcw, WORK_W, WORK_H) },
        onProgress = onProgress,
    )

    internal suspend fun alignDatasetWithLoaderToTxt(
        datasetDir: File,
        frameSpecs: List<DatasetFrameSpec>,
        radioSettings: RadiometricAlignmentSettings,
        rotatePortraitRgbCcw: Boolean = true,
        forceRecompute: Boolean = false,
        recommendedKeyframeCount: Int = 10,
        enableGles: Boolean = true,
        rgbLoader: (DatasetFrameSpec, Boolean) -> ByteArray?,
        onProgress: (current: Int, total: Int, status: String) -> Unit = { _, _, _ -> },
    ): DatasetAlignmentResult {
        val tStartMs = System.currentTimeMillis()
        val alignDir = File(datasetDir, "align").apply { mkdirs() }
        val total = frameSpecs.size

        if (total == 0) {
            val summaryFile = writeAlignmentSummaryTxt(datasetDir, emptyList(), IntArray(0))
            onProgress(1, 1, "No frames found in ${datasetDir.name}")
            return DatasetAlignmentResult(
                records = emptyList(),
                summaryFile = summaryFile,
                alignDir = alignDir,
                elapsedMs = System.currentTimeMillis() - tStartMs,
                backendUsed = "CPU_PARALLEL_4T",
                cachedHits = 0,
                computedCount = 0,
            )
        }

        val skewMap = parseFramesCsvSkewMap(File(datasetDir, "frames.csv"))
        val imuDeltas = DoubleArray(total)
        var prevValidRot: FloatArray? = null
        for (i in 0 until total) {
            val curRot = frameSpecs[i].matFile?.let { parseMatFile3x3(it) }
            imuDeltas[i] = if (i == 0 || prevValidRot == null || curRot == null) {
                0.0
            } else {
                ThermalAlignmentTxt.computeImuRotationDeltaDeg(prevValidRot, curRot)
            }
            if (curRot != null) {
                prevValidRot = curRot
            }
        }

        val gles = if (enableGles) GlesComputeEdgeAccelerator() else null
        val backendUsed = if (gles?.isAvailable == true) "GLES31_COMPUTE" else "CPU_PARALLEL_4T"
        val cachedHits = AtomicInteger(0)
        val computedCount = AtomicInteger(0)
        val completed = AtomicInteger(0)

        val executor = Executors.newFixedThreadPool(WORKER_THREADS) { runnable ->
            Thread(runnable, "ParallelThermalAligner").apply { isDaemon = true }
        }
        val dispatcher = executor.asCoroutineDispatcher()

        try {
            val initialRecords = withContext(dispatcher) {
                coroutineScope {
                    frameSpecs.mapIndexed { idx, spec ->
                        async {
                            val alignFile = File(alignDir, "${spec.prefix}_align.txt")
                            val skew = skewMap[spec.rgbFile.name]
                                ?: skewMap[spec.prefix]
                                ?: skewMap[idx.toString()]
                            val imuDelta = imuDeltas[idx]

                            var record: ThermalAlignmentTxt.FrameAlignmentRecord? = null
                            if (!forceRecompute && alignFile.exists()) {
                                val parsed = runCatching {
                                    ThermalAlignmentTxt.parseFrameAlignmentTxt(alignFile.readText())
                                }.getOrNull()
                                if (parsed != null && parsed.frameStem == spec.prefix) {
                                    record = parsed.copy(
                                        syncSkewMs = parsed.syncSkewMs ?: skew,
                                        imuDeltaDeg = if (parsed.imuDeltaDeg > 0.0) parsed.imuDeltaDeg else imuDelta,
                                    )
                                    cachedHits.incrementAndGet()
                                }
                            }

                            if (record == null) {
                                computedCount.incrementAndGet()
                                val rgbU8 = rgbLoader(spec, rotatePortraitRgbCcw)
                                val rawTempC = spec.rawFile?.let { rf ->
                                    runCatching { ThermalGeometryEngine.parseRawThermalU16(rf.readBytes()).tempC }.getOrNull()
                                }
                                val sharpness = if (rgbU8 != null && rgbU8.size >= WORK_W * WORK_H * 3) {
                                    ThermalAlignmentTxt.computeRgbSharpness(rgbU8, WORK_H, WORK_W, stride = 1)
                                } else {
                                    0.0
                                }

                                val stage1 = if (rgbU8 != null && rgbU8.size >= WORK_W * WORK_H * 3 && rawTempC != null) {
                                    if (gles?.isAvailable == true) {
                                        val preRgb = computeRawRgbEdges(gles, rgbU8, WORK_H, WORK_W)
                                        val preTh = computeRawThermalEdges(gles, rawTempC, radioSettings.invertThermal180)
                                        ThermalAlignmentTxt.estimateStage1Alignment2D(
                                            rgbU8 = rgbU8,
                                            rawTempC = rawTempC,
                                            h = WORK_H,
                                            w = WORK_W,
                                            rgbCalib = radioSettings.rgbCalib,
                                            baseCalib = radioSettings.depthF2,
                                            invert180 = radioSettings.invertThermal180,
                                            stride = 1,
                                            precomputedRgbEdges = preRgb,
                                            precomputedThermalEdges = preTh,
                                        )
                                    } else {
                                        ThermalAlignmentTxt.estimateStage1Alignment2D(
                                            rgbU8 = rgbU8,
                                            rawTempC = rawTempC,
                                            h = WORK_H,
                                            w = WORK_W,
                                            rgbCalib = radioSettings.rgbCalib,
                                            baseCalib = radioSettings.depthF2,
                                            invert180 = radioSettings.invertThermal180,
                                            stride = 1,
                                        )
                                    }
                                } else {
                                    fallbackStage1(radioSettings.depthF2, rawTempC, radioSettings.invertThermal180)
                                }

                                val tentativeScore = ThermalAlignmentTxt.computeKeyframeScore(
                                    rgbSharpness = sharpness,
                                    medianSharpness = sharpness.coerceAtLeast(1.0),
                                    edgeScore2d = stage1.edgeScore2d,
                                    syncSkewMs = skew,
                                    hasRaw = spec.rawFile != null && rawTempC != null,
                                )

                                val fresh = ThermalAlignmentTxt.FrameAlignmentRecord(
                                    frameStem = spec.prefix,
                                    rgbFileName = spec.rgbFile.name,
                                    rawFileName = spec.rawFile?.name,
                                    matFileName = spec.matFile?.name,
                                    syncSkewMs = skew,
                                    imuDeltaDeg = imuDelta,
                                    rgbSharpness = sharpness,
                                    thermalInvert180 = radioSettings.invertThermal180,
                                    keyframeScore = tentativeScore,
                                    stage1 = stage1,
                                    stage2F3 = null,
                                )
                                writeTextAtomic(
                                    alignFile,
                                    ThermalAlignmentTxt.serializeFrameAlignmentTxt(
                                        fresh,
                                        radioSettings.rgbCalib,
                                        radioSettings.depthF2,
                                    ),
                                )
                                record = fresh
                            }

                            val doneCount = completed.incrementAndGet()
                            if (doneCount == total || doneCount % 4 == 0 || total <= 12) {
                                onProgress(
                                    doneCount,
                                    total,
                                    "Aligning $doneCount/$total → .txt ($backendUsed)...",
                                )
                            }
                            record
                        }
                    }.awaitAll()
                }
            }

            val sharpnessValues = FloatArray(initialRecords.size) { initialRecords[it].rgbSharpness.toFloat() }
            val medianSharpness = ThermalGeometryEngine.percentileOf(sharpnessValues, 50.0).toDouble()

            val updatedRecords = initialRecords.map { rec ->
                val newScore = ThermalAlignmentTxt.computeKeyframeScore(
                    rgbSharpness = rec.rgbSharpness,
                    medianSharpness = medianSharpness,
                    edgeScore2d = rec.stage1.edgeScore2d,
                    syncSkewMs = rec.syncSkewMs,
                    hasRaw = rec.rawFileName != null,
                )
                val updated = rec.copy(keyframeScore = newScore)
                val alignFile = File(alignDir, "${rec.frameStem}_align.txt")
                if (!alignFile.exists() || abs(newScore - rec.keyframeScore) > 1e-6) {
                    writeTextAtomic(
                        alignFile,
                        ThermalAlignmentTxt.serializeFrameAlignmentTxt(
                            updated,
                            radioSettings.rgbCalib,
                            radioSettings.depthF2,
                        ),
                    )
                }
                updated
            }

            val kfCount = min(updatedRecords.size, recommendedKeyframeCount.coerceAtLeast(1))
            val selectedKeyframes = ThermalAlignmentTxt.selectSmartKeyframeIndices(
                records = updatedRecords,
                targetViews = kfCount,
            )
            val summaryFile = writeAlignmentSummaryTxt(datasetDir, updatedRecords, selectedKeyframes)
            val elapsedMs = System.currentTimeMillis() - tStartMs
            onProgress(total, total, "Aligned ${updatedRecords.size} frames in ${elapsedMs}ms ($backendUsed)")

            return DatasetAlignmentResult(
                records = updatedRecords,
                summaryFile = summaryFile,
                alignDir = alignDir,
                elapsedMs = elapsedMs,
                backendUsed = backendUsed,
                cachedHits = cachedHits.get(),
                computedCount = computedCount.get(),
            )
        } finally {
            runCatching { gles?.close() }
            runCatching { dispatcher.close() }
            runCatching { executor.shutdownNow() }
        }
    }

    fun updateFrameAlignTxtWithF3(
        datasetDir: File,
        frameStem: String,
        rgbCalib: ThermalGeometryEngine.RgbCalibration,
        baseCalib: ThermalGeometryEngine.DepthF2Calibration,
        f3: ThermalAlignmentTxt.Stage2Alignment3DF3,
    ): ThermalAlignmentTxt.FrameAlignmentRecord? {
        val alignFile = File(File(datasetDir, "align"), "${frameStem}_align.txt")
        if (!alignFile.exists() || !alignFile.isFile) return null
        val existing = runCatching {
            ThermalAlignmentTxt.parseFrameAlignmentTxt(alignFile.readText())
        }.getOrNull() ?: return null
        val updated = existing.copy(stage2F3 = f3)
        writeTextAtomic(
            alignFile,
            ThermalAlignmentTxt.serializeFrameAlignmentTxt(updated, rgbCalib, baseCalib),
        )
        return updated
    }

    fun writeAlignmentSummaryTxt(
        datasetDir: File,
        records: List<ThermalAlignmentTxt.FrameAlignmentRecord>,
        selectedKeyframeIndices: IntArray,
    ): File {
        val summaryFile = File(datasetDir, "alignment_summary.txt")
        val content = ThermalAlignmentTxt.serializeAlignmentSummaryTxt(records, selectedKeyframeIndices)
        writeTextAtomic(summaryFile, content)
        return summaryFile
    }

    fun exportAlignmentSummaryToDownloads(
        context: Context,
        summaryFile: File,
        exportName: String,
    ): Boolean {
        if (!summaryFile.exists() || !summaryFile.isFile) return false
        val bytes = runCatching { summaryFile.readBytes() }.getOrNull() ?: return false
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val resolver = context.contentResolver
            val contentValues = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, exportName)
                put(MediaStore.MediaColumns.MIME_TYPE, "text/plain")
                put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues) ?: return false
            try {
                val out = resolver.openOutputStream(uri)
                if (out == null) {
                    resolver.delete(uri, null, null)
                    return false
                }
                out.use { it.write(bytes) }
                resolver.update(
                    uri,
                    ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) },
                    null,
                    null,
                )
                true
            } catch (e: Exception) {
                Log.e(TAG, "Failed to export $exportName to Downloads", e)
                runCatching { resolver.delete(uri, null, null) }
                false
            }
        } else {
            try {
                @Suppress("DEPRECATION")
                val downloadsDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
                downloadsDir.mkdirs()
                File(downloadsDir, exportName).writeBytes(bytes)
                true
            } catch (e: Exception) {
                Log.e(TAG, "Failed to export legacy $exportName to Downloads", e)
                false
            }
        }
    }

    private fun decodeRgbToWorkingGrid(
        rgbFile: File,
        rotatePortraitRgbCcw: Boolean,
        targetW: Int,
        targetH: Int,
    ): ByteArray? {
        val opts = BitmapFactory.Options().apply {
            inSampleSize = 2
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val rawBmp = BitmapFactory.decodeFile(rgbFile.absolutePath, opts) ?: return null
        var oriented: Bitmap? = null
        var scaled: Bitmap? = null
        return try {
            oriented = MogeInterpreter.orientRgbToCalibratedLandscape(rawBmp, rotatePortraitRgbCcw)
            if (oriented !== rawBmp && !rawBmp.isRecycled) rawBmp.recycle()
            scaled = MogeInterpreter.cropResizeToExactSize(oriented, targetW, targetH)
            if (scaled !== oriented && !oriented.isRecycled) oriented.recycle()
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
            out
        } finally {
            runCatching { if (scaled != null && !scaled.isRecycled) scaled.recycle() }
            runCatching { if (oriented != null && !oriented.isRecycled) oriented.recycle() }
            runCatching { if (!rawBmp.isRecycled) rawBmp.recycle() }
        }
    }

    private fun computeRawRgbEdges(
        gles: GlesComputeEdgeAccelerator,
        rgbU8: ByteArray,
        h: Int,
        w: Int,
    ): FloatArray {
        val n = h * w
        val gray = FloatArray(n)
        for (i in 0 until n) {
            val r = (rgbU8[3 * i].toInt() and 0xFF).toFloat()
            val g = (rgbU8[3 * i + 1].toInt() and 0xFF).toFloat()
            val b = (rgbU8[3 * i + 2].toInt() and 0xFF).toFloat()
            gray[i] = 0.299f * r + 0.587f * g + 0.114f * b
        }
        return gles.computeSmoothedSobelEdges(gray, h, w)
    }

    private fun computeRawThermalEdges(
        gles: GlesComputeEdgeAccelerator,
        rawTempC: FloatArray,
        invert180: Boolean,
    ): FloatArray {
        val oriented = ThermalGeometryEngine.orientRawThermalTempC(rawTempC, invert180)
        val finiteTemps = FloatArray(oriented.size)
        var finiteCount = 0
        for (t in oriented) {
            if (t.isFinite()) finiteTemps[finiteCount++] = t
        }
        val sliced = if (finiteCount > 0) finiteTemps.copyOf(finiteCount) else floatArrayOf(20f)
        val t1 = ThermalGeometryEngine.percentileOf(sliced, 1.0)
        val t99 = ThermalGeometryEngine.percentileOf(sliced, 99.0)
        val tSpan = max(t99 - t1, 0.5f)
        val thNorm = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { i ->
            val v = oriented[i]
            if (v.isFinite()) (((v - t1) / tSpan) * 255f).coerceIn(0f, 255f) else 0f
        }
        return gles.computeSmoothedSobelEdges(
            thNorm,
            ThermalGeometryEngine.RAW_H,
            ThermalGeometryEngine.RAW_W,
        )
    }

    private fun fallbackStage1(
        baseCalib: ThermalGeometryEngine.DepthF2Calibration,
        rawTempC: FloatArray?,
        invert180: Boolean,
    ): ThermalAlignmentTxt.Stage1Alignment2D {
        val p9 = baseCalib.params9
        var tMin = 0.0
        var tP02 = 0.0
        var tP98 = 0.0
        var tMax = 0.0
        if (rawTempC != null && rawTempC.isNotEmpty()) {
            val oriented = ThermalGeometryEngine.orientRawThermalTempC(rawTempC, invert180)
            tMin = (oriented.minOrNull() ?: 0f).toDouble()
            tP02 = ThermalGeometryEngine.percentileOf(oriented, 2.0).toDouble()
            tP98 = ThermalGeometryEngine.percentileOf(oriented, 98.0).toDouble()
            tMax = (oriented.maxOrNull() ?: 0f).toDouble()
        }
        return ThermalAlignmentTxt.Stage1Alignment2D(
            rx = p9[3],
            ry = p9[4],
            rz = p9[5],
            duPx = 0.0,
            dvPx = 0.0,
            edgeScore2d = 0.0,
            coveragePct = 0.0,
            tMinC = tMin,
            tP02C = tP02,
            tP98C = tP98,
            tMaxC = tMax,
            accepted = false,
        )
    }

    private fun writeTextAtomic(target: File, content: String) {
        target.parentFile?.mkdirs()
        val tmp = File(target.parentFile, ".${target.name}.tmp.${Thread.currentThread().id}")
        tmp.writeText(content)
        if (!tmp.renameTo(target)) {
            target.writeText(content)
            tmp.delete()
        }
    }
}
