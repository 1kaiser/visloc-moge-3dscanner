package com.example.moge3dscanner.ui.main

import android.content.ContentValues
import com.example.moge3dscanner.geometry.OutOfCoreFusion
import com.example.moge3dscanner.geometry.ThermalAlignmentTxt
import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Debug
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

enum class BatchMergeEngine {
    LOOPVIM_MOGE2,
    VISLOC_IMU,
}

data class BatchProcessingOptions(
    val engine: BatchMergeEngine = BatchMergeEngine.LOOPVIM_MOGE2,
    val targetViews: Int = 4,
    val loopSteps: Int = 16,
    val enableF3: Boolean = true,
    val rotatePortraitRgbCcw: Boolean = true,
    val preferredAccelerator: InferenceAccelerator? = null,
    val useParallelPreAlignTxt: Boolean = true,
)

/**
 * Data class representing a recorded dataset folder.
 */
data class DatasetItem(
    val directory: File,
    val name: String,
    val frameCount: Int,
    val timestamp: Long,
    val rawThermalCount: Int = 0,
    val alignedTxtCount: Int = 0,
    val hasAlignmentSummary: Boolean = false,
    val cachedMogeCount: Int = 0,
    val cacheSizeMb: Float = 0f,
)

/**
 * Result bundle containing Fused, Pure RGB, and Pure Thermal (0%-grey) 3D models,
 * plus optional pre-built unlit GLB meshes and binary Radiometric PLY (`temperature_c`)
 * either inline in memory (live captures) or disk-backed via `work_cache/exports/` (batch runs).
 */
data class TripleReconstructionResult(
    val fused: Pair<FloatArray, FloatArray>,
    val rgb: Pair<FloatArray, FloatArray>,
    val thermal: Pair<FloatArray, FloatArray>,
    val fusedGlb: ByteArray? = null,
    val rgbGlb: ByteArray? = null,
    val thermalGlb: ByteArray? = null,
    val radiometricPly: ByteArray? = null,
    val fusedGlbFile: File? = null,
    val rgbGlbFile: File? = null,
    val thermalGlbFile: File? = null,
    val radiometricPlyFile: File? = null,
    val summaryText: String? = null,
) {
    fun readGlbBytes(mode: PointCloudColorMode): ByteArray? = when (mode) {
        PointCloudColorMode.FUSED ->
            fusedGlb ?: fusedGlbFile?.takeIf { it.isFile }?.readBytes()
        PointCloudColorMode.RGB ->
            rgbGlb ?: rgbGlbFile?.takeIf { it.isFile }?.readBytes()
        PointCloudColorMode.THERMAL ->
            thermalGlb ?: thermalGlbFile?.takeIf { it.isFile }?.readBytes()
    }

    fun readRadiometricPlyBytes(): ByteArray? =
        radiometricPly ?: radiometricPlyFile?.takeIf { it.isFile }?.readBytes()
}

/**
 * Post-Processing Engine for recorded RGB + HT-203U Raw Thermal datasets and Live Multi-Scan buffers.
 * Supports:
 * 1. **3-Phase Memory-Efficient LoopViM + MoGe-2 Multi-View Merging (`BatchMergeEngine.LOOPVIM_MOGE2`)**:
 *    Phase A parallel `.txt` pre-alignment & smart keyframe selection -> Phase B1 bounded sliding-window
 *    or fixed `S=4`/`S=16` LoopViM with `MogeInterpreter` released -> Phase B2 streamed MoGe-2 depth ->
 *    Phase C warm-started `DEPTH_F2_13DOF` + `F3` thermal fusion, `.txt` write-back, and GLB/PLY export.
 * 2. **Sequential IMU + MoGe-2 Fusion (`BatchMergeEngine.VISLOC_IMU`)**:
 *    Uses recorded `.mat` IMU rotations with calibrated `DEPTH_F2_13DOF` (+ optional `F3`) projection
 *    for `.raw` thermal buffers (falling back to 4-corner homography for PNG-only thermal datasets).
 */
object DatasetBatchProcessor {

    private const val TAG = "DatasetBatchProcessor"

    fun listDatasets(context: Context): List<DatasetItem> {
        val baseDir = context.getExternalFilesDir("datasets") ?: return emptyList()
        val dirs = baseDir.listFiles { file -> file.isDirectory } ?: return emptyList()

        return dirs.map { dir ->
            val frames = ParallelThermalAligner.discoverDatasetFrames(dir)
            val rawCount = frames.count { it.rawFile != null }
            val (alignedTxtCount, hasSummary) = ParallelThermalAligner.countAlignedTxtFiles(dir)
            val cacheStats = DiskWorkCache.getCacheStats(dir)
            DatasetItem(
                directory = dir,
                name = dir.name,
                frameCount = frames.size,
                timestamp = dir.lastModified(),
                rawThermalCount = rawCount,
                alignedTxtCount = alignedTxtCount,
                hasAlignmentSummary = hasSummary,
                cachedMogeCount = cacheStats.mogeCachedCount,
                cacheSizeMb = cacheStats.totalBytes / (1024f * 1024f),
            )
        }.sortedByDescending { it.timestamp }
    }

    suspend fun processDataset(
        context: Context,
        datasetItem: DatasetItem,
        interpreter: MogeInterpreter,
        options: BatchProcessingOptions = BatchProcessingOptions(),
        latitude: Double? = null,
        longitude: Double? = null,
        onProgress: (current: Int, total: Int, status: String) -> Unit,
    ): TripleReconstructionResult? = withContext(Dispatchers.Default) {
        try {
            val dir = datasetItem.directory
            val frameSpecs = ParallelThermalAligner.discoverDatasetFrames(dir)
            if (frameSpecs.isEmpty()) return@withContext null

            val radioSettings = ThermalCalibrationManager.getRadiometricSettings(context)

            if (options.engine == BatchMergeEngine.LOOPVIM_MOGE2 && frameSpecs.size >= 2) {
                return@withContext processLoopViMDatasetThreePhase(
                    context = context,
                    dir = dir,
                    datasetName = datasetItem.name,
                    frameSpecs = frameSpecs,
                    interpreter = interpreter,
                    options = options,
                    radioSettings = radioSettings,
                    latitude = latitude,
                    longitude = longitude,
                    onProgress = onProgress,
                )
            }

            // Fallback / Sequential IMU Path (`VISLOC_IMU` or 1-frame dataset)
            options.preferredAccelerator?.let { targetAccel ->
                interpreter.ensureInterpreterLoaded(targetAccel)
            }
            val calFile = File(dir, "calibration.json")
            val legacyCal = if (calFile.exists()) {
                ThermalCalibration.fromJson(calFile.readText()) ?: ThermalCalibration()
            } else {
                ThermalCalibrationManager.getActiveCalibration(context)
            }

            val totalFrames = frameSpecs.size
            if (totalFrames == 1) {
                val spec = frameSpecs[0]
                withContext(Dispatchers.Main) {
                    onProgress(1, 1, "Running calibrated MoGe-2 + Raw Thermal reconstruction...")
                }
                val rawBmp = BitmapFactory.decodeFile(spec.rgbFile.absolutePath) ?: return@withContext null
                var oriented: Bitmap? = null
                try {
                    oriented = MogeInterpreter.orientRgbToCalibratedLandscape(rawBmp, options.rotatePortraitRgbCcw)
                    if (oriented !== rawBmp && !rawBmp.isRecycled) rawBmp.recycle()
                    val dense = interpreter.runDenseInference(oriented) ?: return@withContext null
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
                    val rawTempC = spec.rawFile?.let { rf ->
                        runCatching { ThermalGeometryEngine.parseRawThermalU16(rf.readBytes()).tempC }.getOrNull()
                    }
                    if (rawTempC != null) {
                        val sv = ThermalGeometryEngine.projectSingleViewThermal(
                            view = unproj,
                            rawTempC = rawTempC,
                            stride = 2,
                            enableF3 = options.enableF3,
                            rgbCalib = radioSettings.rgbCalib,
                            baseCalib = radioSettings.depthF2,
                            invertThermal180 = radioSettings.invertThermal180,
                        )
                        val m = sv.mesh
                        val ts = System.currentTimeMillis()
                        val rgbGlb = ThermalGeometryEngine.exportMeshToGlb(
                            m.positions, m.colorsRgbU8, m.indicesRgb, m.normals,
                            nodeName = "MoGe2RgbMesh", latitude = latitude, longitude = longitude,
                        )
                        val fusedGlb = ThermalGeometryEngine.exportMeshToGlb(
                            m.positions, m.colorsFusedU8, m.indicesRgb, m.normals,
                            nodeName = "MoGe2FusedMesh", latitude = latitude, longitude = longitude,
                        )
                        val thermalGlb = if (m.thOnlyIndices.isNotEmpty()) {
                            ThermalGeometryEngine.exportMeshToGlb(
                                m.thOnlyPositions, m.thOnlyColorsU8, m.thOnlyIndices, m.thOnlyNormals,
                                nodeName = "MoGe2ThermalOnlyMesh", latitude = latitude, longitude = longitude,
                            )
                        } else null
                        val plyBytes = ThermalGeometryEngine.exportRadiometricPly(
                            m.positions, m.colorsThermalU8, m.tempC, latitude = latitude, longitude = longitude,
                        )
                        saveFileToDownloads(context, "moge_batch_${datasetItem.name}_${ts}_fused.glb", "model/gltf-binary", fusedGlb)
                        saveFileToDownloads(context, "moge_batch_${datasetItem.name}_${ts}_rgb.glb", "model/gltf-binary", rgbGlb)
                        if (thermalGlb != null) {
                            saveFileToDownloads(context, "moge_batch_${datasetItem.name}_${ts}_thermal.glb", "model/gltf-binary", thermalGlb)
                        }
                        saveFileToDownloads(context, "moge_batch_${datasetItem.name}_${ts}_radiometric.ply", "application/octet-stream", plyBytes)

                        val summary = "Cov ${m.stats.coveragePct}% • ${m.stats.tLo}..${m.stats.tHi}°C • ${m.stats.triCountThOnly} ThTris"
                        return@withContext TripleReconstructionResult(
                            fused = Pair(sv.glPositions, sv.fusedColorsFloat),
                            rgb = Pair(sv.glPositions, sv.rgbColorsFloat),
                            thermal = Pair(sv.thermalOnlyPositions, sv.thermalOnlyColorsFloat),
                            fusedGlb = fusedGlb,
                            rgbGlb = rgbGlb,
                            thermalGlb = thermalGlb,
                            radiometricPly = plyBytes,
                            summaryText = summary,
                        )
                    }
                } finally {
                    if (oriented != null && !oriented.isRecycled) oriented.recycle()
                    if (!rawBmp.isRecycled) rawBmp.recycle()
                }
            }

            // Multi-frame sequential IMU path
            val fusedAccumulator = PointCloudAccumulator()
            val rgbAccumulator = PointCloudAccumulator()
            val thermalAccumulator = PointCloudAccumulator()

            for ((index, spec) in frameSpecs.withIndex()) {
                withContext(Dispatchers.Main) {
                    onProgress(index + 1, totalFrames, "IMU Frame ${index + 1}/$totalFrames (MoGe-2 + Thermal)...")
                }

                val rgbBitmap = BitmapFactory.decodeFile(spec.rgbFile.absolutePath) ?: continue
                var oriented: Bitmap? = null
                var thermalBitmap: Bitmap? = null
                var fusedBmpRaw: Bitmap? = null
                var pureThermalBmpRaw: Bitmap? = null
                var fusedBmp: Bitmap? = null
                var pureThermalBmp: Bitmap? = null
                try {
                    oriented = MogeInterpreter.orientRgbToCalibratedLandscape(rgbBitmap, options.rotatePortraitRgbCcw)

                    val rRel = FloatArray(9).apply { this[0] = 1f; this[4] = 1f; this[8] = 1f }
                    if (spec.matFile != null) {
                        val parsedRot = ParallelThermalAligner.parseMatFile3x3(spec.matFile)
                        if (parsedRot != null) {
                            System.arraycopy(parsedRot, 0, rRel, 0, 9)
                        }
                    }

                    val rawTempC = spec.rawFile?.let { rf ->
                        runCatching { ThermalGeometryEngine.parseRawThermalU16(rf.readBytes()).tempC }.getOrNull()
                    }

                    if (rawTempC != null) {
                        val dense = interpreter.runDenseInference(oriented) ?: continue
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
                        val sv = ThermalGeometryEngine.projectSingleViewThermal(
                            view = unproj,
                            rawTempC = rawTempC,
                            stride = 4,
                            enableF3 = options.enableF3,
                            rgbCalib = radioSettings.rgbCalib,
                            baseCalib = radioSettings.depthF2,
                            invertThermal180 = radioSettings.invertThermal180,
                        )
                        val rotatedAll = sv.glPositions.clone()
                        for (j in 0 until rotatedAll.size / 3) rotatePoint3x3(rotatedAll, j * 3, rRel)
                        val rotatedTh = sv.thermalOnlyPositions.clone()
                        for (j in 0 until rotatedTh.size / 3) rotatePoint3x3(rotatedTh, j * 3, rRel)

                        fusedAccumulator.addFrame(rotatedAll, sv.fusedColorsFloat, accumulate = true)
                        rgbAccumulator.addFrame(rotatedAll, sv.rgbColorsFloat, accumulate = true)
                        if (rotatedTh.isNotEmpty()) {
                            thermalAccumulator.addFrame(rotatedTh, sv.thermalOnlyColorsFloat, accumulate = true)
                        }
                    } else {
                        // Legacy PNG-only thermal fallback
                        thermalBitmap = spec.thermalPngFile?.let { BitmapFactory.decodeFile(it.absolutePath) }
                        fusedBmpRaw = if (thermalBitmap != null) {
                            ThermalCalibrationManager.createFusedColorBitmap(rgbBitmap, thermalBitmap, legacyCal, 1.0f)
                        } else rgbBitmap
                        pureThermalBmpRaw = if (thermalBitmap != null) {
                            ThermalCalibrationManager.createPureThermalColorBitmap(rgbBitmap.width, rgbBitmap.height, thermalBitmap, legacyCal)
                        } else rgbBitmap
                        val wasRotatedCcw = oriented !== rgbBitmap
                        fusedBmp = if (wasRotatedCcw) MogeInterpreter.orientRgbToCalibratedLandscape(fusedBmpRaw, true) else fusedBmpRaw
                        pureThermalBmp = if (wasRotatedCcw) MogeInterpreter.orientRgbToCalibratedLandscape(pureThermalBmpRaw, true) else pureThermalBmpRaw
                        val effectiveCal = if (wasRotatedCcw) ThermalCalibrationManager.rotateQuadCcw90(legacyCal) else legacyCal

                        val result = interpreter.runInferenceWithColor(oriented, oriented, stride = 4) ?: continue
                        val positions = result.first
                        val rgbColors = result.second
                        val fusedColors = interpreter.sampleColors(fusedBmp, stride = 4)
                        val thermalColors = interpreter.sampleColors(pureThermalBmp, stride = 4)

                        val numPoints = positions.size / 3
                        val glPositions = FloatArray(positions.size)
                        for (j in 0 until numPoints) {
                            glPositions[j * 3] = positions[j * 3]
                            glPositions[j * 3 + 1] = -positions[j * 3 + 1]
                            glPositions[j * 3 + 2] = -positions[j * 3 + 2]
                            rotatePoint3x3(glPositions, j * 3, rRel)
                        }
                        val (prunedThermPos, prunedThermCol) = ThermalCalibrationManager.filterPointsInsideQuad(
                            positions = glPositions,
                            colors = thermalColors,
                            stride = 4,
                            isMoge3 = interpreter.isMoge3,
                            calibration = effectiveCal,
                            outW = interpreter.outputWidth,
                            outH = interpreter.outputHeight,
                        )
                        fusedAccumulator.addFrame(glPositions, fusedColors, accumulate = true)
                        rgbAccumulator.addFrame(glPositions, rgbColors, accumulate = true)
                        thermalAccumulator.addFrame(prunedThermPos, prunedThermCol, accumulate = true)
                    }
                } finally {
                    val toRecycle = listOfNotNull(
                        fusedBmp,
                        pureThermalBmp,
                        fusedBmpRaw,
                        pureThermalBmpRaw,
                        thermalBitmap,
                        oriented,
                        rgbBitmap,
                    ).distinctBy { System.identityHashCode(it) }
                    for (b in toRecycle) {
                        if (!b.isRecycled) b.recycle()
                    }
                }
            }

            withContext(Dispatchers.Main) {
                onProgress(totalFrames, totalFrames, "Exporting sequential 3D models (Fused, RGB, Thermal)...")
            }

            val fusedData = fusedAccumulator.getPositionsAndColors()
            val rgbData = rgbAccumulator.getPositionsAndColors()
            val thermalData = thermalAccumulator.getPositionsAndColors()

            val ts = System.currentTimeMillis()
            val fusedGlb = exportGlb(fusedData.first, fusedData.second, latitude, longitude)
            val rgbGlb = exportGlb(rgbData.first, rgbData.second, latitude, longitude)
            val thermalGlb = if (thermalData.first.isNotEmpty()) exportGlb(thermalData.first, thermalData.second, latitude, longitude) else null
            saveFileToDownloads(context, "moge_batch_${datasetItem.name}_${ts}_fused.glb", "model/gltf-binary", fusedGlb)
            saveFileToDownloads(context, "moge_batch_${datasetItem.name}_${ts}_rgb.glb", "model/gltf-binary", rgbGlb)
            if (thermalGlb != null) {
                saveFileToDownloads(context, "moge_batch_${datasetItem.name}_${ts}_thermal.glb", "model/gltf-binary", thermalGlb)
            }

            TripleReconstructionResult(
                fused = fusedData,
                rgb = rgbData,
                thermal = thermalData,
                fusedGlb = fusedGlb,
                rgbGlb = rgbGlb,
                thermalGlb = thermalGlb,
                summaryText = "IMU sequential ($totalFrames frames)",
            )
        } catch (e: Exception) {
            Log.e(TAG, "Batch processing failed for dataset ${datasetItem.name}", e)
            null
        }
    }

    private suspend fun processLoopViMDatasetThreePhase(
        context: Context,
        dir: File,
        datasetName: String,
        frameSpecs: List<DatasetFrameSpec>,
        interpreter: MogeInterpreter,
        options: BatchProcessingOptions,
        radioSettings: RadiometricAlignmentSettings,
        latitude: Double?,
        longitude: Double?,
        onProgress: (current: Int, total: Int, status: String) -> Unit,
    ): TripleReconstructionResult {
        val effAccel = options.preferredAccelerator ?: interpreter.preferredAccelerator
        val isSlidingMode = (options.targetViews == 0 || options.targetViews == 20)
        val targetS = if (options.targetViews == 16) 16 else 4
        val desiredCount = when (options.targetViews) {
            0 -> min(frameSpecs.size, 10)
            20 -> min(frameSpecs.size, 20)
            else -> min(frameSpecs.size, targetS)
        }

        // Phase A (0-15%): Parallel .txt pre-alignment & smart keyframe selection
        var alignRes: DatasetAlignmentResult? = null
        var selectedSlotIndices: IntArray
        if (options.useParallelPreAlignTxt) {
            alignRes = ParallelThermalAligner.alignDatasetToTxt(
                datasetDir = dir,
                frameSpecs = frameSpecs,
                radioSettings = radioSettings,
                rotatePortraitRgbCcw = options.rotatePortraitRgbCcw,
                forceRecompute = false,
                recommendedKeyframeCount = desiredCount,
            ) { cur, tot, msg ->
                val pct = ((cur * 15f) / tot.coerceAtLeast(1)).toInt().coerceIn(1, 15)
                onProgress(pct, 100, msg)
            }
            val smart = ThermalAlignmentTxt.selectSmartKeyframeIndices(
                records = alignRes.records,
                targetViews = desiredCount,
            )
            selectedSlotIndices = if (smart.isNotEmpty()) {
                smart
            } else {
                ThermalGeometryEngine.selectLoopViMViewIndices(frameSpecs.size, targetS)
            }
        } else {
            selectedSlotIndices = ThermalGeometryEngine.selectLoopViMViewIndices(frameSpecs.size, targetS)
        }

        val padTarget = if (isSlidingMode) {
            if (selectedSlotIndices.size < 4) 4 else selectedSlotIndices.size
        } else {
            targetS
        }
        if (selectedSlotIndices.size < padTarget && selectedSlotIndices.isNotEmpty()) {
            val padded = IntArray(padTarget)
            for (i in 0 until padTarget) {
                padded[i] = if (i < selectedSlotIndices.size) selectedSlotIndices[i] else selectedSlotIndices.last()
            }
            selectedSlotIndices = padded
        }

        val uniqueIdxList = selectedSlotIndices.distinct()
        val uniqueCount = uniqueIdxList.size
        val idxToUniquePos = HashMap<Int, Int>(uniqueCount)
        uniqueIdxList.forEachIndexed { pos, frameIdx -> idxToUniquePos[frameIdx] = pos }
        val uniqueStems = uniqueIdxList.map { frameSpecs[it].prefix }
        val isSliding = isSlidingMode && uniqueCount > 4
        val runKey = DiskWorkCache.computeRunKey(uniqueStems, options.loopSteps, options.targetViews)

        var interpreterReleased = false
        fun ensureInterpreterReleased() {
            if (!interpreterReleased) {
                logMemoryStats("before-phaseB1-release")
                interpreter.releaseForExternalInference()
                System.gc()
                logMemoryStats("after-phaseB1-release")
                interpreterReleased = true
            }
        }

        try {
            // Phase B1 (15-60%): Resumable disk-checkpointed LoopViM + incremental Sim(3) window stitching
            val activeAccelLabel = ensureLoopViMPosesCached(
                dir = dir,
                runKey = runKey,
                frameSpecs = frameSpecs,
                uniqueIdxList = uniqueIdxList,
                selectedSlotIndices = selectedSlotIndices,
                idxToUniquePos = idxToUniquePos,
                isSliding = isSliding,
                preferredAccelerator = effAccel,
                ensureReleased = ::ensureInterpreterReleased,
                runWindowPoses = { decodeIndices, slotOrder, accel, onSubProgress ->
                    val decoded = ArrayList<Bitmap>(decodeIndices.size)
                    try {
                        for (frameIdx in decodeIndices) {
                            decoded.add(decodeOrientedRgb(frameSpecs[frameIdx].rgbFile, options.rotatePortraitRgbCcw))
                        }
                        val inputs = slotOrder.map { decoded[it] }
                        LoopViMInterpreter.runMultiViewPoses(
                            context = context,
                            orientedLandscapeFrames = inputs,
                            numSteps = options.loopSteps,
                            preferredAccelerator = accel,
                            onProgress = onSubProgress,
                        )
                    } finally {
                        for (bmp in decoded) {
                            if (!bmp.isRecycled) bmp.recycle()
                        }
                    }
                },
                onProgress = onProgress,
            )

            // Phase B2 (60-82%): Resumable streamed MoGe-2 depth (one UnprojectedView at a time to disk)
            ensureMogeViewsCached(
                dir = dir,
                frameSpecs = frameSpecs,
                uniqueIdxList = uniqueIdxList,
                modelName = interpreter.activeModelName,
                rotatePortraitRgbCcw = options.rotatePortraitRgbCcw,
                ensureLoaded = {
                    val ok = interpreter.ensureInterpreterLoaded(effAccel)
                    if (ok) {
                        interpreterReleased = false
                        logMemoryStats("phaseB2-moge-reloaded")
                    }
                    ok
                },
                inferView = { spec ->
                    inferAndUnprojectStreamed(interpreter, spec, options.rotatePortraitRgbCcw)
                },
                onProgress = onProgress,
            )

            // Phase C (82-100%): Release MoGe-2, run out-of-core Sim(3)+warp + 2-pass thermal + streaming GLB/PLY
            ensureInterpreterReleased()
            logMemoryStats("phaseC-before-fusion")

            val rawTempsUnique = ArrayList<FloatArray?>(uniqueCount)
            for (u in 0 until uniqueCount) {
                val rf = frameSpecs[uniqueIdxList[u]].rawFile
                rawTempsUnique.add(
                    rf?.let { runCatching { ThermalGeometryEngine.parseRawThermalU16(it.readBytes()).tempC }.getOrNull() },
                )
            }

            val initialPerViewP9: Array<DoubleArray>? = alignRes?.let { res ->
                Array(uniqueCount) { u ->
                    val rec = res.records.getOrNull(uniqueIdxList[u])
                    ThermalAlignmentTxt.buildWarmStartParams9(radioSettings.depthF2, rec)
                }
            }
            val meshStride = when {
                uniqueCount > 10 -> 4
                uniqueCount > 6 -> 3
                else -> 2
            }

            val result = runOutOfCoreFusionAndExport(
                datasetDir = dir,
                uniqueStems = uniqueStems,
                runKey = runKey,
                rawTemps = rawTempsUnique,
                radioSettings = radioSettings,
                meshStride = meshStride,
                enableF3 = options.enableF3,
                initialPerViewP9 = initialPerViewP9,
                exportTag = datasetName,
                acceleratorUsed = activeAccelLabel,
                latitude = latitude,
                longitude = longitude,
                copyToDownloads = { outFile, mimeType ->
                    StreamingMeshExporter.copyFileToDownloads(context, outFile, outFile.name, mimeType)
                },
                onF3MetaReady = { zbufMetas, coveragePct, _, exportTs ->
                    if (alignRes != null) {
                        val updatedRecords = alignRes.records.toMutableList()
                        for (u in 0 until uniqueCount) {
                            val frameIdx = uniqueIdxList[u]
                            val prefix = frameSpecs[frameIdx].prefix
                            val meta = zbufMetas.getOrNull(u)
                            val p9 = meta?.perViewP9
                            if (p9 != null && p9.size == 9) {
                                val stage2 = ThermalAlignmentTxt.Stage2Alignment3DF3(
                                    params9 = p9,
                                    f3Score = meta.f3Score,
                                    accepted = meta.f3Accepted,
                                    coveragePct = coveragePct,
                                )
                                val updatedRec = ParallelThermalAligner.updateFrameAlignTxtWithF3(
                                    datasetDir = dir,
                                    frameStem = prefix,
                                    rgbCalib = radioSettings.rgbCalib,
                                    baseCalib = radioSettings.depthF2,
                                    f3 = stage2,
                                )
                                if (updatedRec != null && frameIdx in updatedRecords.indices) {
                                    updatedRecords[frameIdx] = updatedRec
                                }
                            }
                        }
                        val summaryFile = ParallelThermalAligner.writeAlignmentSummaryTxt(
                            datasetDir = dir,
                            records = updatedRecords,
                            selectedKeyframeIndices = uniqueIdxList.toIntArray(),
                        )
                        ParallelThermalAligner.exportAlignmentSummaryToDownloads(
                            context = context,
                            summaryFile = summaryFile,
                            exportName = "moge_loopvim_${datasetName}_${exportTs}_alignment_summary.txt",
                        )
                    }
                },
                onProgress = onProgress,
            )
            rawTempsUnique.clear()
            logMemoryStats("phaseC-after-export")
            return result
        } finally {
            interpreter.ensureInterpreterLoaded(effAccel)
        }
    }

    internal fun ensureLoopViMPosesCached(
        dir: File,
        runKey: String,
        frameSpecs: List<DatasetFrameSpec>,
        uniqueIdxList: List<Int>,
        selectedSlotIndices: IntArray,
        idxToUniquePos: Map<Int, Int>,
        isSliding: Boolean,
        preferredAccelerator: InferenceAccelerator,
        ensureReleased: () -> Unit,
        runWindowPoses: (
            decodeUniqueIndices: List<Int>,
            slotOrder: List<Int>,
            accel: InferenceAccelerator,
            onSubProgress: (String, Float) -> Unit,
        ) -> LoopViMInferenceResult,
        onProgress: (current: Int, total: Int, status: String) -> Unit,
    ): String {
        val uniqueCount = uniqueIdxList.size
        val allStitchedCached = uniqueIdxList.all { kfIdx ->
            DiskWorkCache.loadStitchedPose(dir, runKey, frameSpecs[kfIdx].prefix) != null
        }
        if (allStitchedCached) {
            onProgress(60, 100, "Loaded cached LoopViM poses for $uniqueCount keyframes...")
            return preferredAccelerator.shortLabel
        }

        var releasedOnce = false
        val triggerRelease = {
            if (!releasedOnce) {
                releasedOnce = true
                ensureReleased()
            }
        }
        var activeAccelLabel = preferredAccelerator.shortLabel
        if (isSliding) {
            val chunks = ThermalAlignmentTxt.buildSlidingWindowChunks(
                keyframeIndices = uniqueIdxList.toIntArray(),
                windowSize = 4,
                overlap = 2,
            )
            for ((cIdx, chunk) in chunks.withIndex()) {
                val chunkAllCached = chunk.all { kfIdx ->
                    DiskWorkCache.loadStitchedPose(dir, runKey, frameSpecs[kfIdx].prefix) != null
                }
                if (chunkAllCached) {
                    val pct = 15 + ((cIdx + 1) * 45) / chunks.size.coerceAtLeast(1)
                    onProgress(pct, 100, "Window ${cIdx + 1}/${chunks.size}: cached on disk")
                    continue
                }

                val basePct = 15f + (45f * cIdx) / chunks.size.coerceAtLeast(1)
                val spanPct = 45f / chunks.size.coerceAtLeast(1)
                val (windowPoses, accelUsed) = loadOrRunWindowPoses(
                    dir = dir,
                    runKey = runKey,
                    windowIdx = cIdx,
                    decodeUniqueIndices = chunk.toList(),
                    slotOrder = chunk.indices.toList(),
                    preferredAccelerator = preferredAccelerator,
                    ensureReleased = triggerRelease,
                    runWindowPoses = runWindowPoses,
                ) { status, frac ->
                    val pct = (basePct + frac * spanPct).toInt().coerceIn(15, 60)
                    onProgress(pct, 100, "Window ${cIdx + 1}/${chunks.size}: $status")
                }
                if (accelUsed != null) activeAccelLabel = accelUsed

                val existingAnchors = HashMap<Int, ThermalGeometryEngine.LoopViMPoseView>()
                for (kfIdx in chunk) {
                    val anchor = DiskWorkCache.loadStitchedPose(dir, runKey, frameSpecs[kfIdx].prefix)
                    if (anchor != null) existingAnchors[kfIdx] = anchor
                }
                val newlyStitched = OutOfCoreFusion.stitchWindowIntoAnchors(
                    chunk = chunk,
                    windowPoses = windowPoses,
                    existingAnchors = existingAnchors,
                )
                for ((kfIdx, poseView) in newlyStitched) {
                    DiskWorkCache.saveStitchedPose(dir, runKey, frameSpecs[kfIdx].prefix, poseView)
                }
            }
        } else {
            val slotOrder = selectedSlotIndices.map { idxToUniquePos.getValue(it) }
            val (windowPoses, accelUsed) = loadOrRunWindowPoses(
                dir = dir,
                runKey = runKey,
                windowIdx = 0,
                decodeUniqueIndices = uniqueIdxList,
                slotOrder = slotOrder,
                preferredAccelerator = preferredAccelerator,
                ensureReleased = triggerRelease,
                runWindowPoses = runWindowPoses,
            ) { status, frac ->
                val pct = (15f + frac * 45f).toInt().coerceIn(15, 60)
                onProgress(pct, 100, status)
            }
            if (accelUsed != null) activeAccelLabel = accelUsed

            val firstSlotForUnique = IntArray(uniqueCount) { -1 }
            selectedSlotIndices.forEachIndexed { slotIdx, origIdx ->
                val uPos = idxToUniquePos.getValue(origIdx)
                if (firstSlotForUnique[uPos] < 0) firstSlotForUnique[uPos] = slotIdx
            }
            for (u in 0 until uniqueCount) {
                val kfIdx = uniqueIdxList[u]
                val stem = frameSpecs[kfIdx].prefix
                if (DiskWorkCache.loadStitchedPose(dir, runKey, stem) == null) {
                    DiskWorkCache.saveStitchedPose(dir, runKey, stem, windowPoses[firstSlotForUnique[u]])
                }
            }
        }
        return activeAccelLabel
    }

    private fun loadOrRunWindowPoses(
        dir: File,
        runKey: String,
        windowIdx: Int,
        decodeUniqueIndices: List<Int>,
        slotOrder: List<Int>,
        preferredAccelerator: InferenceAccelerator,
        ensureReleased: () -> Unit,
        runWindowPoses: (
            decodeUniqueIndices: List<Int>,
            slotOrder: List<Int>,
            accel: InferenceAccelerator,
            onSubProgress: (String, Float) -> Unit,
        ) -> LoopViMInferenceResult,
        onSubProgress: (String, Float) -> Unit,
    ): Pair<List<ThermalGeometryEngine.LoopViMPoseView>, String?> {
        DiskWorkCache.loadPoseWindow(dir, runKey, windowIdx)?.let { cached ->
            return Pair(cached, null)
        }
        ensureReleased()
        val loopRes = runWindowPoses(decodeUniqueIndices, slotOrder, preferredAccelerator, onSubProgress)
        DiskWorkCache.savePoseWindow(dir, runKey, windowIdx, loopRes.poseViews)
        return Pair(loopRes.poseViews, loopRes.acceleratorUsed)
    }

    internal fun ensureMogeViewsCached(
        dir: File,
        frameSpecs: List<DatasetFrameSpec>,
        uniqueIdxList: List<Int>,
        modelName: String,
        rotatePortraitRgbCcw: Boolean,
        ensureLoaded: () -> Boolean,
        inferView: (DatasetFrameSpec) -> ThermalGeometryEngine.UnprojectedView,
        onProgress: (current: Int, total: Int, status: String) -> Unit,
    ) {
        DiskWorkCache.ensureMogeCacheCompatible(dir, modelName, rotatePortraitRgbCcw)
        val uniqueCount = uniqueIdxList.size
        var reloaded = false
        for (u in 0 until uniqueCount) {
            val spec = frameSpecs[uniqueIdxList[u]]
            val pct = 60 + ((u + 1) * 22) / uniqueCount.coerceAtLeast(1)
            if (DiskWorkCache.hasMogeView(dir, spec.prefix)) {
                onProgress(pct, 100, "Cached MoGe-2 depth ${u + 1}/$uniqueCount...")
                continue
            }
            if (!reloaded) {
                onProgress(60, 100, "Reloading MoGe-2 depth engine...")
                if (!ensureLoaded()) {
                    throw IllegalStateException("Failed to reload MoGe-2 interpreter")
                }
                reloaded = true
            }
            onProgress(pct, 100, "Running MoGe-2 depth on view ${u + 1}/$uniqueCount...")
            val unproj = inferView(spec)
            DiskWorkCache.saveMogeView(dir, spec.prefix, unproj)
        }
    }

    internal fun runOutOfCoreFusionAndExport(
        datasetDir: File,
        uniqueStems: List<String>,
        runKey: String,
        rawTemps: List<FloatArray?>,
        radioSettings: RadiometricAlignmentSettings,
        meshStride: Int,
        enableF3: Boolean,
        initialPerViewP9: Array<DoubleArray>?,
        exportTag: String,
        acceleratorUsed: String,
        latitude: Double? = null,
        longitude: Double? = null,
        copyToDownloads: ((file: File, mimeType: String) -> Unit)? = null,
        onF3MetaReady: ((zbufMetas: List<OutOfCoreFusion.ViewThermalZbufMeta>, coveragePct: Double, thTriCount: Int, exportTs: Long) -> Unit)? = null,
        onProgress: (current: Int, total: Int, status: String) -> Unit = { _, _, _ -> },
    ): TripleReconstructionResult {
        val uniqueCount = uniqueStems.size
        require(uniqueCount > 0) { "uniqueStems must not be empty" }

        onProgress(82, 100, "Aligning ${uniqueCount}-view Sim(3) + 18x24 grid warp...")
        val fusionRes = OutOfCoreFusion.runMultiViewFusionStreamed(
            sCount = uniqueCount,
            loadSimPair = { s ->
                val stem = uniqueStems[s]
                val uv = DiskWorkCache.loadMogeView(datasetDir, stem)
                    ?: throw IllegalStateException("Missing cached MoGe view for $stem")
                val sv = DiskWorkCache.loadStitchedPose(datasetDir, runKey, stem)
                    ?: throw IllegalStateException("Missing cached LoopViM pose for $stem")
                Pair(uv, sv)
            },
            loadCloudView = { s ->
                val stem = uniqueStems[s]
                DiskWorkCache.loadMogeView(datasetDir, stem)
                    ?: throw IllegalStateException("Missing cached MoGe view for $stem")
            },
        )

        val hasAllRaw = rawTemps.size == uniqueCount &&
            rawTemps.all { it != null && it.size >= ThermalGeometryEngine.RAW_PIXELS }
        val rawList: List<FloatArray>? = if (hasAllRaw) {
            rawTemps.map { temp ->
                ThermalGeometryEngine.orientRawThermalTempC(temp!!, radioSettings.invertThermal180)
            }
        } else {
            null
        }

        DiskWorkCache.clearMeshTmp(datasetDir)
        val tmpDir = DiskWorkCache.meshTmpDir(datasetDir)
        val exportsDir = DiskWorkCache.exportsDir(datasetDir)
        val exportTs = System.currentTimeMillis()

        try {
            // Pass 1 (87-91%): Per-view mesh chunk + Tier-1 Z-buffered thermal assignment
            val zbufMetas = ArrayList<OutOfCoreFusion.ViewThermalZbufMeta>(uniqueCount)
            var totalVerts = 0
            for (u in 0 until uniqueCount) {
                val pct = 87 + ((u + 1) * 4) / uniqueCount.coerceAtLeast(1)
                onProgress(pct, 100, "Mesh + thermal Z-buffer ${u + 1}/$uniqueCount...")
                val uv = DiskWorkCache.loadMogeView(datasetDir, uniqueStems[u])
                    ?: throw IllegalStateException("Missing cached MoGe view for ${uniqueStems[u]}")
                val (chunk, meta) = OutOfCoreFusion.prepareSingleViewMeshAndThermal(
                    viewIdx = u,
                    view = uv,
                    viewTransform = fusionRes.viewTransforms[u],
                    effCvXform = fusionRes.effCvXforms[u],
                    rawTempC = rawList?.getOrNull(u),
                    vertOffset = totalVerts,
                    meshStride = meshStride,
                    enableF3 = enableF3,
                    panoCrop = true,
                    rgbCalib = radioSettings.rgbCalib,
                    baseCalib = radioSettings.depthF2,
                    initialP9 = initialPerViewP9?.getOrNull(u),
                )
                totalVerts += chunk.positions.size / 3
                DiskWorkCache.saveMeshChunk(tmpDir, chunk)
                zbufMetas.add(meta)
            }

            // Pass 2 (91-95%): Cross-view Tier-2 thermal blending + percentiles + preview clouds
            var coveragePct = 0.0
            var tLo = 20.0
            var tHi = 45.0
            var thTotalVerts = 0
            var thTotalTris = 0

            if (hasAllRaw && rawList != null) {
                val validTemps = FloatArray(totalVerts)
                var validCnt = 0
                for (v in 0 until uniqueCount) {
                    val pct = 91 + ((v + 1) * 4) / uniqueCount.coerceAtLeast(1)
                    onProgress(pct, 100, "Cross-view thermal blending ${v + 1}/$uniqueCount...")
                    val chunk = DiskWorkCache.loadMeshChunk(tmpDir, v)
                    val (blended, _) = OutOfCoreFusion.blendCrossViewThermalForChunk(
                        viewIdx = v,
                        positions = chunk.positions,
                        ownTempC = chunk.ownTempC,
                        effCvXforms = fusionRes.effCvXforms,
                        zbufMetas = zbufMetas,
                        rawTempsAll = rawList,
                        dist4 = radioSettings.depthF2.dist4,
                    )
                    DiskWorkCache.saveChunkBlendedTemps(tmpDir, v, blended)
                    for (t in blended) {
                        if (t.isFinite()) validTemps[validCnt++] = t
                    }
                    val (cThV, cThT) = countThermalChunkStats(chunk, blended)
                    thTotalVerts += cThV
                    thTotalTris += cThT
                }
                coveragePct = (((validCnt.toDouble() / max(totalVerts, 1).toDouble()) * 100.0) * 100.0).roundToInt() / 100.0
                if (validCnt > 0) {
                    val sliced = validTemps.copyOf(validCnt)
                    tLo = ThermalGeometryEngine.percentileOf(sliced, 2.0).toDouble()
                    tHi = ThermalGeometryEngine.percentileOf(sliced, 98.0).toDouble()
                    if (tHi <= tLo + 0.2) tHi = tLo + 0.5
                }
            }

            val (fusedCloud, rgbCloud, thCloud) = buildStreamedPreviewClouds(
                tmpDir = tmpDir,
                chunkCount = uniqueCount,
                totalVerts = totalVerts,
                thTotalVerts = thTotalVerts,
                hasAllRaw = hasAllRaw,
                tLo = tLo,
                tHi = tHi,
            )

            // Pass 3 (95-100%): F3 .txt write-back + streaming GLB & Radiometric PLY exports
            onF3MetaReady?.invoke(zbufMetas, coveragePct, thTotalTris, exportTs)
            onProgress(95, 100, "Streaming unlit GLBs (RGB, Fused, Thermal) & Radiometric PLY...")

            val loadChunk: (Int) -> OutOfCoreFusion.StreamedViewMeshChunk = { idx ->
                DiskWorkCache.loadMeshChunk(tmpDir, idx)
            }
            val loadBlendedNullable: (Int) -> FloatArray? = { idx ->
                if (hasAllRaw) DiskWorkCache.loadChunkBlendedTemps(tmpDir, idx) else null
            }

            val fileTag = "moge_loopvim_${exportTag}_${exportTs}"
            val fusedGlbFile = File(exportsDir, "${fileTag}_fused.glb")
            StreamingMeshExporter.streamMeshChunksToGlbFile(
                outFile = fusedGlbFile,
                chunkCount = uniqueCount,
                loadChunk = loadChunk,
                loadBlendedTemp = loadBlendedNullable,
                colorKind = StreamingMeshExporter.GlbColorKind.FUSED,
                tLo = tLo,
                tHi = tHi,
                nodeName = "LoopViMFusedMesh",
                latitude = latitude,
                longitude = longitude,
            )

            val rgbGlbFile = File(exportsDir, "${fileTag}_rgb.glb")
            StreamingMeshExporter.streamMeshChunksToGlbFile(
                outFile = rgbGlbFile,
                chunkCount = uniqueCount,
                loadChunk = loadChunk,
                loadBlendedTemp = loadBlendedNullable,
                colorKind = StreamingMeshExporter.GlbColorKind.RGB,
                tLo = tLo,
                tHi = tHi,
                nodeName = "LoopViMRgbMesh",
                latitude = latitude,
                longitude = longitude,
            )

            val thermalGlbFile: File? = if (hasAllRaw && thTotalTris > 0) {
                val thFile = File(exportsDir, "${fileTag}_thermal.glb")
                val thStats = StreamingMeshExporter.streamMeshChunksToGlbFile(
                    outFile = thFile,
                    chunkCount = uniqueCount,
                    loadChunk = loadChunk,
                    loadBlendedTemp = loadBlendedNullable,
                    colorKind = StreamingMeshExporter.GlbColorKind.THERMAL_ONLY,
                    tLo = tLo,
                    tHi = tHi,
                    nodeName = "LoopViMThermalOnlyMesh",
                    latitude = latitude,
                    longitude = longitude,
                )
                if (thStats.triangleCount > 0) thFile else { thFile.delete(); null }
            } else {
                null
            }

            val radiometricPlyFile: File? = if (hasAllRaw) {
                val plyFile = File(exportsDir, "${fileTag}_radiometric.ply")
                StreamingMeshExporter.streamMeshChunksToRadiometricPlyFile(
                    outFile = plyFile,
                    chunkCount = uniqueCount,
                    loadChunk = loadChunk,
                    loadBlendedTemp = { idx -> DiskWorkCache.loadChunkBlendedTemps(tmpDir, idx) },
                    tLo = tLo,
                    tHi = tHi,
                    latitude = latitude,
                    longitude = longitude,
                )
                plyFile
            } else {
                null
            }

            val keepNames = buildSet {
                add(fusedGlbFile.name)
                add(rgbGlbFile.name)
                thermalGlbFile?.let { add(it.name) }
                radiometricPlyFile?.let { add(it.name) }
            }
            exportsDir.listFiles()?.forEach { stale ->
                if (stale.isFile && stale.name !in keepNames) {
                    runCatching { stale.delete() }
                }
            }

            copyToDownloads?.let { copier ->
                copier(fusedGlbFile, "model/gltf-binary")
                copier(rgbGlbFile, "model/gltf-binary")
                thermalGlbFile?.let { copier(it, "model/gltf-binary") }
                radiometricPlyFile?.let { copier(it, "application/octet-stream") }
            }

            val summary = String.format(
                Locale.US,
                "LoopViM %dV (%s) • Yaw %.1f° • Err %.1f→%.1f cm • Th %.1f%% (%d tris)",
                uniqueCount,
                acceleratorUsed,
                fusionRes.yawSpanDeg,
                fusionRes.stageAMedianCm,
                fusionRes.stageCMedianCm,
                coveragePct,
                thTotalTris,
            )
            onProgress(100, 100, summary)

            return TripleReconstructionResult(
                fused = fusedCloud,
                rgb = rgbCloud,
                thermal = thCloud,
                fusedGlbFile = fusedGlbFile,
                rgbGlbFile = rgbGlbFile,
                thermalGlbFile = thermalGlbFile,
                radiometricPlyFile = radiometricPlyFile,
                summaryText = summary,
            )
        } finally {
            DiskWorkCache.clearMeshTmp(datasetDir)
        }
    }

    private fun countThermalChunkStats(
        chunk: OutOfCoreFusion.StreamedViewMeshChunk,
        tempC: FloatArray,
    ): Pair<Int, Int> {
        val localVerts = chunk.positions.size / 3
        val used = BooleanArray(localVerts)
        var triCount = 0
        var vertCount = 0
        val indices = chunk.indices
        var tIdx = 0
        while (tIdx + 2 < indices.size) {
            val a = indices[tIdx] - chunk.vertOffset
            val b = indices[tIdx + 1] - chunk.vertOffset
            val c = indices[tIdx + 2] - chunk.vertOffset
            if (a in 0 until localVerts &&
                b in 0 until localVerts &&
                c in 0 until localVerts &&
                tempC[a].isFinite() && tempC[b].isFinite() && tempC[c].isFinite()
            ) {
                triCount++
                if (!used[a]) { used[a] = true; vertCount++ }
                if (!used[b]) { used[b] = true; vertCount++ }
                if (!used[c]) { used[c] = true; vertCount++ }
            }
            tIdx += 3
        }
        return Pair(vertCount, triCount)
    }

    private fun buildStreamedPreviewClouds(
        tmpDir: File,
        chunkCount: Int,
        totalVerts: Int,
        thTotalVerts: Int,
        hasAllRaw: Boolean,
        tLo: Double,
        tHi: Double,
        maxPoints: Int = 120_000,
    ): Triple<Pair<FloatArray, FloatArray>, Pair<FloatArray, FloatArray>, Pair<FloatArray, FloatArray>> {
        if (totalVerts == 0) {
            val empty = Pair(FloatArray(0), FloatArray(0))
            return Triple(empty, empty, empty)
        }
        val mainStep = max(1, (totalVerts + maxPoints - 1) / maxPoints)
        val mainOutCount = (totalVerts + mainStep - 1) / mainStep
        val rgbPos = FloatArray(mainOutCount * 3)
        val fusedPos = FloatArray(mainOutCount * 3)
        val rgbCol = FloatArray(mainOutCount * 3)
        val fusedCol = FloatArray(mainOutCount * 3)

        val thStep = if (thTotalVerts > 0) max(1, (thTotalVerts + maxPoints - 1) / maxPoints) else 1
        val thOutCount = if (thTotalVerts > 0) (thTotalVerts + thStep - 1) / thStep else 0
        val thPos = FloatArray(thOutCount * 3)
        val thCol = FloatArray(thOutCount * 3)

        var mainOutIdx = 0
        var mainCursor = 0
        var thOutIdx = 0
        var thGlobalVertCursor = 0
        var thVertOffset = 0

        for (v in 0 until chunkCount) {
            val chunk = DiskWorkCache.loadMeshChunk(tmpDir, v)
            val localVerts = chunk.positions.size / 3
            val tempC = if (hasAllRaw) DiskWorkCache.loadChunkBlendedTemps(tmpDir, v) else chunk.ownTempC
            val thColors = if (hasAllRaw) ThermalGeometryEngine.applyIronbowWhiteBg(tempC, tLo, tHi) else null

            for (i in 0 until localVerts) {
                if (mainCursor % mainStep == 0 && mainOutIdx < mainOutCount) {
                    val dst3 = 3 * mainOutIdx
                    val src3 = 3 * i
                    val px = chunk.positions[src3]
                    val py = chunk.positions[src3 + 1]
                    val pz = chunk.positions[src3 + 2]
                    rgbPos[dst3] = px; rgbPos[dst3 + 1] = py; rgbPos[dst3 + 2] = pz
                    fusedPos[dst3] = px; fusedPos[dst3 + 1] = py; fusedPos[dst3 + 2] = pz

                    val rr = (chunk.colorsRgbU8[src3].toInt() and 0xFF) / 255.0f
                    val rg = (chunk.colorsRgbU8[src3 + 1].toInt() and 0xFF) / 255.0f
                    val rb = (chunk.colorsRgbU8[src3 + 2].toInt() and 0xFF) / 255.0f
                    rgbCol[dst3] = rr; rgbCol[dst3 + 1] = rg; rgbCol[dst3 + 2] = rb
                    if (thColors != null && i < tempC.size && tempC[i].isFinite()) {
                        fusedCol[dst3] = (thColors[src3].toInt() and 0xFF) / 255.0f
                        fusedCol[dst3 + 1] = (thColors[src3 + 1].toInt() and 0xFF) / 255.0f
                        fusedCol[dst3 + 2] = (thColors[src3 + 2].toInt() and 0xFF) / 255.0f
                    } else {
                        fusedCol[dst3] = rr; fusedCol[dst3 + 1] = rg; fusedCol[dst3 + 2] = rb
                    }
                    mainOutIdx++
                }
                mainCursor++
            }

            if (hasAllRaw && thOutCount > 0 && thColors != null) {
                val sub = OutOfCoreFusion.extractThermalChunkSubmesh(
                    positions = chunk.positions,
                    normals = chunk.normals,
                    colorsThermalU8 = thColors,
                    globalIndices = chunk.indices,
                    viewVertOffset = chunk.vertOffset,
                    tempC = tempC,
                    thVertOffset = thVertOffset,
                )
                val subVerts = sub.positions.size / 3
                for (svIdx in 0 until subVerts) {
                    if (thGlobalVertCursor % thStep == 0 && thOutIdx < thOutCount) {
                        val dst3 = 3 * thOutIdx
                        val src3 = 3 * svIdx
                        thPos[dst3] = sub.positions[src3]
                        thPos[dst3 + 1] = sub.positions[src3 + 1]
                        thPos[dst3 + 2] = sub.positions[src3 + 2]
                        thCol[dst3] = (sub.colorsU8[src3].toInt() and 0xFF) / 255.0f
                        thCol[dst3 + 1] = (sub.colorsU8[src3 + 1].toInt() and 0xFF) / 255.0f
                        thCol[dst3 + 2] = (sub.colorsU8[src3 + 2].toInt() and 0xFF) / 255.0f
                        thOutIdx++
                    }
                    thGlobalVertCursor++
                }
                thVertOffset += subVerts
            }
        }

        return Triple(
            Pair(fusedPos, fusedCol),
            Pair(rgbPos, rgbCol),
            Pair(thPos, thCol),
        )
    }

    /**
     * Reusable LoopViM (`S=4` or `S=16`) + MoGe-2 `480x640` + Greedy Max-Overlap Sim(3) + 18x24
     * Grid Warp + Dual-Tier `DEPTH_F2_13DOF` (+ optional `F3`) Raw Thermal Merge used by live
     * Multi-Scan merging (`ownsBitmaps = false`, never recycles caller-owned bitmaps).
     */
    suspend fun runLoopViMLiveMerge(
        context: Context,
        orientedFrames: List<Bitmap>,
        rawTempsC: List<FloatArray?>,
        interpreter: MogeInterpreter,
        targetViews: Int = 4,
        loopSteps: Int = 16,
        enableF3: Boolean = true,
        exportTag: String = "live",
        latitude: Double? = null,
        longitude: Double? = null,
        onProgress: (current: Int, total: Int, status: String) -> Unit,
    ): TripleReconstructionResult? = withContext(Dispatchers.Default) {
        try {
            if (orientedFrames.size < 2) return@withContext null
            val targetS = if (targetViews == 16) 16 else 4
            val selectedIndices = ThermalGeometryEngine.selectLoopViMViewIndices(orientedFrames.size, targetS)
            val uniqueIdxList = selectedIndices.distinct()
            val uniqueCount = uniqueIdxList.size
            val idxToUniquePos = HashMap<Int, Int>(uniqueCount)
            uniqueIdxList.forEachIndexed { pos, frameIdx -> idxToUniquePos[frameIdx] = pos }

            val uniqueFrames = uniqueIdxList.map { orientedFrames[it] }
            val uniqueRawTemps = uniqueIdxList.mapTo(ArrayList(uniqueCount)) { rawTempsC.getOrNull(it) }
            val loopInputFrames = selectedIndices.map { orientedFrames[it] }
            val radioSettings = ThermalCalibrationManager.getRadiometricSettings(context)
            val effAccel = ThermalCalibrationManager.getPreferredAccelerator(context)

            try {
                interpreter.releaseForExternalInference()
                System.gc()

                val loopRes = LoopViMInterpreter.runMultiViewPoses(
                    context = context,
                    orientedLandscapeFrames = loopInputFrames,
                    numSteps = loopSteps,
                    preferredAccelerator = effAccel,
                ) { status, frac ->
                    val pct = (frac * 65f).toInt().coerceIn(1, 65)
                    onProgress(pct, 100, status)
                }

                val firstSlotForUnique = IntArray(uniqueCount) { -1 }
                selectedIndices.forEachIndexed { slotIdx, origIdx ->
                    val uPos = idxToUniquePos.getValue(origIdx)
                    if (firstSlotForUnique[uPos] < 0) firstSlotForUnique[uPos] = slotIdx
                }

                if (!interpreter.ensureInterpreterLoaded(effAccel)) {
                    throw IllegalStateException("Failed to reload MoGe-2 interpreter")
                }

                val activePoses = ArrayList<ThermalGeometryEngine.LoopViMPoseView>(uniqueCount)
                val unprojViews = ArrayList<ThermalGeometryEngine.UnprojectedView>(uniqueCount)
                for (u in 0 until uniqueCount) {
                    val pct = 65 + ((u + 1) * 18) / uniqueCount.coerceAtLeast(1)
                    withContext(Dispatchers.Main) {
                        onProgress(pct, 100, "Running MoGe-2 depth on view ${u + 1}/$uniqueCount...")
                    }
                    val unproj = inferAndUnprojectBitmap(interpreter, uniqueFrames[u], "view $u")
                    unprojViews.add(unproj)
                    activePoses.add(loopRes.poseViews[firstSlotForUnique[u]])
                }

                interpreter.releaseForExternalInference()
                System.gc()

                val meshStride = if (uniqueCount > 6) 3 else 2
                return@withContext finalizeAndExportLoopViMResult(
                    context = context,
                    unprojViews = unprojViews,
                    activePoses = activePoses,
                    rawTempsUnique = uniqueRawTemps,
                    acceleratorUsed = loopRes.acceleratorUsed,
                    meshStride = meshStride,
                    enableF3 = enableF3,
                    radioSettings = radioSettings,
                    initialPerViewP9 = null,
                    exportTag = exportTag,
                    latitude = latitude,
                    longitude = longitude,
                    onF3MeshReady = null,
                    onProgress = onProgress,
                )
            } finally {
                interpreter.ensureInterpreterLoaded(effAccel)
            }
        } catch (e: Exception) {
            Log.e(TAG, "LoopViM multi-view merge failed", e)
            null
        }
    }

    private suspend fun finalizeAndExportLoopViMResult(
        context: Context,
        unprojViews: MutableList<ThermalGeometryEngine.UnprojectedView>,
        activePoses: MutableList<ThermalGeometryEngine.LoopViMPoseView>,
        rawTempsUnique: MutableList<FloatArray?>,
        acceleratorUsed: String,
        meshStride: Int,
        enableF3: Boolean,
        radioSettings: RadiometricAlignmentSettings,
        initialPerViewP9: Array<DoubleArray>?,
        exportTag: String,
        latitude: Double?,
        longitude: Double?,
        onF3MeshReady: ((ThermalGeometryEngine.FusedThermalMeshResult, Long) -> Unit)?,
        onProgress: (current: Int, total: Int, status: String) -> Unit,
    ): TripleReconstructionResult {
        val uniqueCount = unprojViews.size
        withContext(Dispatchers.Main) {
            onProgress(85, 100, "Fusing Sim(3) + 18x24 grid warp + Dual-Tier Raw Thermal...")
        }
        val fusionRes = ThermalGeometryEngine.runMultiViewFusionPanoramic(
            unprojViews = unprojViews,
            poseViews = activePoses,
        )
        val hasAllRaw = rawTempsUnique.all { it != null && it.size >= ThermalGeometryEngine.RAW_PIXELS }
        val rawList = if (hasAllRaw) {
            rawTempsUnique.map { temp ->
                ThermalGeometryEngine.orientRawThermalTempC(temp!!, radioSettings.invertThermal180)
            }
        } else {
            null
        }

        val fusedMesh = ThermalGeometryEngine.fuseDualTierThermalMesh(
            unprojViews = unprojViews,
            fusionRes = fusionRes,
            rawTempsAll = rawList,
            meshStride = meshStride,
            enableF3 = enableF3,
            panoCrop = true,
            rgbCalib = radioSettings.rgbCalib,
            baseCalib = radioSettings.depthF2,
            initialPerViewP9 = initialPerViewP9,
        )

        // Release large per-view depth/point buffers before GLB/PLY binary export
        unprojViews.clear()
        activePoses.clear()
        rawTempsUnique.clear()

        val ts = System.currentTimeMillis()
        onF3MeshReady?.invoke(fusedMesh, ts)

        withContext(Dispatchers.Main) {
            onProgress(93, 100, "Exporting unlit GLBs (RGB, Fused, Thermal) & Radiometric PLY...")
        }

        val rgbGlb = ThermalGeometryEngine.exportMeshToGlb(
            positions = fusedMesh.positions,
            colorsU8 = fusedMesh.colorsRgbU8,
            indices = fusedMesh.indicesRgb,
            normals = fusedMesh.normals,
            nodeName = "LoopViMRgbMesh",
            latitude = latitude,
            longitude = longitude,
        )
        val fusedGlb = ThermalGeometryEngine.exportMeshToGlb(
            positions = fusedMesh.positions,
            colorsU8 = fusedMesh.colorsFusedU8,
            indices = fusedMesh.indicesRgb,
            normals = fusedMesh.normals,
            nodeName = "LoopViMFusedMesh",
            latitude = latitude,
            longitude = longitude,
        )
        val thermalGlb = if (fusedMesh.thOnlyIndices.isNotEmpty()) {
            ThermalGeometryEngine.exportMeshToGlb(
                positions = fusedMesh.thOnlyPositions,
                colorsU8 = fusedMesh.thOnlyColorsU8,
                indices = fusedMesh.thOnlyIndices,
                normals = fusedMesh.thOnlyNormals,
                nodeName = "LoopViMThermalOnlyMesh",
                latitude = latitude,
                longitude = longitude,
            )
        } else null
        val plyBytes = if (hasAllRaw) {
            ThermalGeometryEngine.exportRadiometricPly(
                positions = fusedMesh.positions,
                colorsU8 = fusedMesh.colorsThermalU8,
                tempC = fusedMesh.tempC,
                latitude = latitude,
                longitude = longitude,
            )
        } else null

        saveFileToDownloads(context, "moge_loopvim_${exportTag}_${ts}_fused.glb", "model/gltf-binary", fusedGlb)
        saveFileToDownloads(context, "moge_loopvim_${exportTag}_${ts}_rgb.glb", "model/gltf-binary", rgbGlb)
        if (thermalGlb != null) {
            saveFileToDownloads(context, "moge_loopvim_${exportTag}_${ts}_thermal.glb", "model/gltf-binary", thermalGlb)
        }
        if (plyBytes != null) {
            saveFileToDownloads(context, "moge_loopvim_${exportTag}_${ts}_radiometric.ply", "application/octet-stream", plyBytes)
        }

        val fusedCloud = ThermalGeometryEngine.subsampleMeshToPointCloud(fusedMesh.positions, fusedMesh.colorsFusedU8)
        val rgbCloud = ThermalGeometryEngine.subsampleMeshToPointCloud(fusedMesh.positions, fusedMesh.colorsRgbU8)
        val thCloud = ThermalGeometryEngine.subsampleMeshToPointCloud(fusedMesh.thOnlyPositions, fusedMesh.thOnlyColorsU8)

        val st = fusedMesh.stats
        val summary = String.format(
            Locale.US,
            "LoopViM %dV (%s) • Yaw %.1f° • Err %.1f→%.1f cm • Th %.1f%% (%d tris)",
            uniqueCount,
            acceleratorUsed,
            fusionRes.yawSpanDeg,
            fusionRes.stageAMedianCm,
            fusionRes.stageCMedianCm,
            st.coveragePct,
            st.triCountThOnly,
        )

        withContext(Dispatchers.Main) {
            onProgress(100, 100, summary)
        }

        return TripleReconstructionResult(
            fused = fusedCloud,
            rgb = rgbCloud,
            thermal = thCloud,
            fusedGlb = fusedGlb,
            rgbGlb = rgbGlb,
            thermalGlb = thermalGlb,
            radiometricPly = plyBytes,
            summaryText = summary,
        )
    }

    private fun inferAndUnprojectStreamed(
        interpreter: MogeInterpreter,
        spec: DatasetFrameSpec,
        rotatePortraitRgbCcw: Boolean,
    ): ThermalGeometryEngine.UnprojectedView {
        val oriented = decodeOrientedRgb(spec.rgbFile, rotatePortraitRgbCcw)
        return try {
            inferAndUnprojectBitmap(interpreter, oriented, spec.rgbFile.name)
        } finally {
            if (!oriented.isRecycled) oriented.recycle()
        }
    }

    private fun inferAndUnprojectBitmap(
        interpreter: MogeInterpreter,
        orientedBitmap: Bitmap,
        label: String,
    ): ThermalGeometryEngine.UnprojectedView {
        val dense = interpreter.runDenseInference(orientedBitmap)
            ?: throw IllegalStateException("MoGe-2 inference failed on $label")
        return ThermalGeometryEngine.safeUnprojectMoGeGltf(
            points = dense.pointsRaw,
            normal = dense.normals,
            mask = dense.mask,
            metricScale = dense.metricScale,
            rgbU8 = dense.rgbU8,
            h = dense.outHeight,
            w = dense.outWidth,
            alreadyMetric = dense.alreadyMetric,
            includeColorFloats = false,
        )
    }

    private fun decodeOrientedRgb(rgbFile: File, rotatePortraitRgbCcw: Boolean): Bitmap {
        val rawBmp = BitmapFactory.decodeFile(rgbFile.absolutePath)
            ?: throw IllegalStateException("Failed to decode ${rgbFile.name}")
        val oriented = MogeInterpreter.orientRgbToCalibratedLandscape(
            rawBmp,
            rotatePortraitCcw = rotatePortraitRgbCcw,
        )
        if (oriented !== rawBmp && !rawBmp.isRecycled) {
            rawBmp.recycle()
        }
        return oriented
    }

    private fun logMemoryStats(stage: String) {
        val rt = Runtime.getRuntime()
        val jvmUsedMb = (rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)
        val nativeMb = runCatching { Debug.getNativeHeapAllocatedSize() / (1024L * 1024L) }.getOrDefault(-1L)
        Log.i(TAG, "Memory [$stage]: jvmUsed=${jvmUsedMb}MB, nativeHeap=${nativeMb}MB")
    }

    private fun saveFileToDownloads(context: Context, fileName: String, mimeType: String, bytes: ByteArray) {
        try {
            val contentValues = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
                put(MediaStore.MediaColumns.MIME_TYPE, mimeType)
                put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues)
            if (uri != null) {
                resolver.openOutputStream(uri)?.use { out ->
                    out.write(bytes)
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to save $fileName", e)
        }
    }
}
