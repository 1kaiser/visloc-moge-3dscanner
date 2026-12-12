package com.example.moge3dscanner.ui.main

import android.content.ContentValues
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
import kotlin.math.min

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
)

/**
 * Result bundle containing Fused, Pure RGB, and Pure Thermal (0%-grey) 3D models,
 * plus optional pre-built unlit GLB meshes and binary Radiometric PLY (`temperature_c`).
 */
data class TripleReconstructionResult(
    val fused: Pair<FloatArray, FloatArray>,
    val rgb: Pair<FloatArray, FloatArray>,
    val thermal: Pair<FloatArray, FloatArray>,
    val fusedGlb: ByteArray? = null,
    val rgbGlb: ByteArray? = null,
    val thermalGlb: ByteArray? = null,
    val radiometricPly: ByteArray? = null,
    val summaryText: String? = null,
)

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
            DatasetItem(
                directory = dir,
                name = dir.name,
                frameCount = frames.size,
                timestamp = dir.lastModified(),
                rawThermalCount = rawCount,
                alignedTxtCount = alignedTxtCount,
                hasAlignmentSummary = hasSummary,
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
        val isSlidingAllKf = (options.targetViews == 0)
        val targetS = if (options.targetViews == 16) 16 else 4
        val desiredCount = if (isSlidingAllKf) min(frameSpecs.size, 10) else min(frameSpecs.size, targetS)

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

        val padTarget = if (isSlidingAllKf) {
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

        var activeAccelLabel = effAccel.shortLabel
        val activePoses = ArrayList<ThermalGeometryEngine.LoopViMPoseView>(uniqueCount)
        val unprojViews = ArrayList<ThermalGeometryEngine.UnprojectedView>(uniqueCount)
        val rawTempsUnique = ArrayList<FloatArray?>(uniqueCount)

        try {
            // Phase B1 (15-60%): LoopViM with MoGeInterpreter native memory released
            logMemoryStats("before-phaseB1-release")
            interpreter.releaseForExternalInference()
            System.gc()
            logMemoryStats("after-phaseB1-release")

            if (isSlidingAllKf && uniqueCount > 4) {
                val chunks = ThermalAlignmentTxt.buildSlidingWindowChunks(
                    keyframeIndices = uniqueIdxList.toIntArray(),
                    windowSize = 4,
                    overlap = 2,
                )
                val windowOutputs = ArrayList<List<ThermalGeometryEngine.LoopViMPoseView>>(chunks.size)
                for ((cIdx, chunk) in chunks.withIndex()) {
                    val chunkBitmaps = ArrayList<Bitmap>(chunk.size)
                    try {
                        for (frameIdx in chunk) {
                            chunkBitmaps.add(decodeOrientedRgb(frameSpecs[frameIdx].rgbFile, options.rotatePortraitRgbCcw))
                        }
                        val basePct = 15f + (45f * cIdx) / chunks.size.coerceAtLeast(1)
                        val spanPct = 45f / chunks.size.coerceAtLeast(1)
                        val loopRes = LoopViMInterpreter.runMultiViewPoses(
                            context = context,
                            orientedLandscapeFrames = chunkBitmaps,
                            numSteps = options.loopSteps,
                            preferredAccelerator = effAccel,
                        ) { status, frac ->
                            val pct = (basePct + frac * spanPct).toInt().coerceIn(15, 60)
                            onProgress(pct, 100, "Window ${cIdx + 1}/${chunks.size}: $status")
                        }
                        activeAccelLabel = loopRes.acceleratorUsed
                        windowOutputs.add(loopRes.poseViews)
                    } finally {
                        for (bmp in chunkBitmaps) {
                            if (!bmp.isRecycled) bmp.recycle()
                        }
                    }
                }
                val stitchedMap = ThermalAlignmentTxt.stitchSlidingWindowPoses(
                    windowChunks = chunks,
                    windowOutputs = windowOutputs,
                )
                windowOutputs.clear()
                for (kfIdx in uniqueIdxList) {
                    activePoses.add(
                        stitchedMap[kfIdx]
                            ?: throw IllegalStateException("Missing stitched pose for keyframe $kfIdx")
                    )
                }
            } else {
                val uniqueBitmaps = ArrayList<Bitmap>(uniqueCount)
                try {
                    for (uIdx in uniqueIdxList) {
                        uniqueBitmaps.add(decodeOrientedRgb(frameSpecs[uIdx].rgbFile, options.rotatePortraitRgbCcw))
                    }
                    val loopInputs = selectedSlotIndices.map { uniqueBitmaps[idxToUniquePos.getValue(it)] }
                    val loopRes = LoopViMInterpreter.runMultiViewPoses(
                        context = context,
                        orientedLandscapeFrames = loopInputs,
                        numSteps = options.loopSteps,
                        preferredAccelerator = effAccel,
                    ) { status, frac ->
                        val pct = (15f + frac * 45f).toInt().coerceIn(15, 60)
                        onProgress(pct, 100, status)
                    }
                    activeAccelLabel = loopRes.acceleratorUsed
                    val firstSlotForUnique = IntArray(uniqueCount) { -1 }
                    selectedSlotIndices.forEachIndexed { slotIdx, origIdx ->
                        val uPos = idxToUniquePos.getValue(origIdx)
                        if (firstSlotForUnique[uPos] < 0) firstSlotForUnique[uPos] = slotIdx
                    }
                    for (u in 0 until uniqueCount) {
                        activePoses.add(loopRes.poseViews[firstSlotForUnique[u]])
                    }
                } finally {
                    for (bmp in uniqueBitmaps) {
                        if (!bmp.isRecycled) bmp.recycle()
                    }
                }
            }

            // Phase B2 (60-82%): Streamed MoGe-2 depth (decode & recycle one frame at a time)
            withContext(Dispatchers.Main) {
                onProgress(60, 100, "Reloading MoGe-2 depth engine...")
            }
            if (!interpreter.ensureInterpreterLoaded()) {
                throw IllegalStateException("Failed to reload MoGe-2 interpreter")
            }
            logMemoryStats("phaseB2-moge-reloaded")

            for (u in 0 until uniqueCount) {
                val pct = 60 + ((u + 1) * 22) / uniqueCount.coerceAtLeast(1)
                withContext(Dispatchers.Main) {
                    onProgress(pct, 100, "Running MoGe-2 depth on view ${u + 1}/$uniqueCount...")
                }
                val spec = frameSpecs[uniqueIdxList[u]]
                val unproj = inferAndUnprojectStreamed(interpreter, spec, options.rotatePortraitRgbCcw)
                unprojViews.add(unproj)
                val tempC = spec.rawFile?.let { rf ->
                    runCatching { ThermalGeometryEngine.parseRawThermalU16(rf.readBytes()).tempC }.getOrNull()
                }
                rawTempsUnique.add(tempC)
            }

            // Phase C (82-100%): Release MoGe-2, run warm-started F3 + .txt write-back + low-RAM GLB/PLY export
            interpreter.releaseForExternalInference()
            System.gc()
            logMemoryStats("phaseC-before-fusion")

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

            val result = finalizeAndExportLoopViMResult(
                context = context,
                unprojViews = unprojViews,
                activePoses = activePoses,
                rawTempsUnique = rawTempsUnique,
                acceleratorUsed = activeAccelLabel,
                meshStride = meshStride,
                enableF3 = options.enableF3,
                radioSettings = radioSettings,
                initialPerViewP9 = initialPerViewP9,
                exportTag = datasetName,
                latitude = latitude,
                longitude = longitude,
                onF3MeshReady = { fusedMesh, ts ->
                    if (alignRes != null) {
                        val f3P9 = fusedMesh.perViewF3P9
                        val f3Acc = fusedMesh.perViewF3Accepted
                        val f3Scores = fusedMesh.perViewF3Scores
                        val updatedRecords = alignRes.records.toMutableList()
                        for (u in 0 until uniqueCount) {
                            val frameIdx = uniqueIdxList[u]
                            val prefix = frameSpecs[frameIdx].prefix
                            val p9 = f3P9?.getOrNull(u)
                            val acc = f3Acc?.getOrNull(u) ?: false
                            val sc = f3Scores?.getOrNull(u) ?: 0.0
                            if (p9 != null && p9.size == 9) {
                                val stage2 = ThermalAlignmentTxt.Stage2Alignment3DF3(
                                    params9 = p9,
                                    f3Score = sc,
                                    accepted = acc,
                                    coveragePct = fusedMesh.stats.coveragePct,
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
                            exportName = "moge_loopvim_${datasetName}_${ts}_alignment_summary.txt",
                        )
                    }
                },
                onProgress = onProgress,
            )
            logMemoryStats("phaseC-after-export")
            return result
        } finally {
            interpreter.ensureInterpreterLoaded()
        }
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

                if (!interpreter.ensureInterpreterLoaded()) {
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
                interpreter.ensureInterpreterLoaded()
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
