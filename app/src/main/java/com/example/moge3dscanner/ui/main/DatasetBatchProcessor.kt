package com.example.moge3dscanner.ui.main

import android.content.ContentValues
import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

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

private data class DatasetFrameFiles(
    val rgbFile: File,
    val prefix: String,
    val rawFile: File?,
    val thermalPngFile: File?,
    val matFile: File?,
)

/**
 * Post-Processing Engine for recorded RGB + HT-203U Raw Thermal datasets and Live Multi-Scan buffers.
 * Supports:
 * 1. **LoopViM + MoGe-2 Panoramic Multi-View Merging (`BatchMergeEngine.LOOPVIM_MOGE2`)**:
 *    Runs on-device LoopViM (`S=4` or `S=16`) + MoGe-2 `480x640` + Greedy Max-Overlap Sim(3) + 18x24
 *    Grid Warp + Dual-Tier `DEPTH_F2_13DOF` (+ optional `F3` Sobel-NCC) Raw Thermal Fusion.
 * 2. **Sequential IMU + MoGe-2 Fusion (`BatchMergeEngine.VISLOC_IMU`)**:
 *    Uses recorded `.mat` IMU rotations with calibrated `DEPTH_F2_13DOF` (+ optional `F3`) projection
 *    for `.raw` thermal buffers (falling back to 4-corner homography for PNG-only thermal datasets).
 */
object DatasetBatchProcessor {

    private const val TAG = "DatasetBatchProcessor"

    private fun discoverFrames(dir: File): List<DatasetFrameFiles> {
        val files = dir.listFiles() ?: return emptyList()
        val rgbFiles = files.filter { f ->
            if (!f.isFile) return@filter false
            val lower = f.name.lowercase(Locale.US)
            val isImg = lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".png")
            isImg && !lower.contains("_thermal.") && !lower.contains("_fused.") && !lower.startsWith("moge_thermal_") && !lower.startsWith("moge_fused_")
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
            DatasetFrameFiles(rgb, prefix, rawCand, pngCand, matCand)
        }
    }

    fun listDatasets(context: Context): List<DatasetItem> {
        val baseDir = context.getExternalFilesDir("datasets") ?: return emptyList()
        val dirs = baseDir.listFiles { file -> file.isDirectory } ?: return emptyList()

        return dirs.map { dir ->
            val frames = discoverFrames(dir)
            val rawCount = frames.count { it.rawFile != null }
            DatasetItem(
                directory = dir,
                name = dir.name,
                frameCount = frames.size,
                timestamp = dir.lastModified(),
                rawThermalCount = rawCount,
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
            val frameSpecs = discoverFrames(dir)
            if (frameSpecs.isEmpty()) return@withContext null

            val radioSettings = ThermalCalibrationManager.getRadiometricSettings(context)

            if (options.engine == BatchMergeEngine.LOOPVIM_MOGE2 && frameSpecs.size >= 2) {
                val targetS = if (options.targetViews == 16) 16 else 4
                val selectedIndices = ThermalGeometryEngine.selectLoopViMViewIndices(frameSpecs.size, targetS)
                val uniqueIdxList = selectedIndices.distinct()

                val orientedFrames = ArrayList<Bitmap>(uniqueIdxList.size)
                val rawTemps = ArrayList<FloatArray?>(uniqueIdxList.size)
                for (uIdx in uniqueIdxList) {
                    val spec = frameSpecs[uIdx]
                    val rawBmp = BitmapFactory.decodeFile(spec.rgbFile.absolutePath)
                        ?: throw IllegalStateException("Failed to decode ${spec.rgbFile.name}")
                    val oriented = MogeInterpreter.orientRgbToCalibratedLandscape(
                        rawBmp,
                        rotatePortraitCcw = options.rotatePortraitRgbCcw,
                    )
                    orientedFrames.add(oriented)
                    val tempC = spec.rawFile?.let { rf ->
                        runCatching { ThermalGeometryEngine.parseRawThermalU16(rf.readBytes()).tempC }.getOrNull()
                    }
                    rawTemps.add(tempC)
                }

                // Map LoopViM fixed-S positions back to unique frame indices
                val idxToUniquePos = HashMap<Int, Int>(uniqueIdxList.size)
                uniqueIdxList.forEachIndexed { pos, frameIdx -> idxToUniquePos[frameIdx] = pos }
                val loopInputs = selectedIndices.map { orientedFrames[idxToUniquePos.getValue(it)] }

                return@withContext runLoopViMMergeInternal(
                    context = context,
                    orientedUniqueFrames = orientedFrames,
                    rawTempsUnique = rawTemps,
                    loopViMInputFrames = loopInputs,
                    selectedSlotIndices = selectedIndices,
                    idxToUniquePos = idxToUniquePos,
                    interpreter = interpreter,
                    loopSteps = options.loopSteps,
                    enableF3 = options.enableF3,
                    radioSettings = radioSettings,
                    exportTag = datasetItem.name,
                    latitude = latitude,
                    longitude = longitude,
                    preferredAccelerator = options.preferredAccelerator ?: interpreter.preferredAccelerator,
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
                val oriented = MogeInterpreter.orientRgbToCalibratedLandscape(rawBmp, options.rotatePortraitRgbCcw)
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
                val oriented = MogeInterpreter.orientRgbToCalibratedLandscape(rgbBitmap, options.rotatePortraitRgbCcw)

                val rRel = FloatArray(9).apply { this[0] = 1f; this[4] = 1f; this[8] = 1f }
                if (spec.matFile != null) {
                    try {
                        val lines = spec.matFile.readLines().filter { it.isNotBlank() }
                        if (lines.size >= 3) {
                            val row0 = lines[0].trim().split(Regex("\\s+")).map { it.toFloat() }
                            val row1 = lines[1].trim().split(Regex("\\s+")).map { it.toFloat() }
                            val row2 = lines[2].trim().split(Regex("\\s+")).map { it.toFloat() }
                            rRel[0] = row0[0]; rRel[1] = -row0[1]; rRel[2] = -row0[2]
                            rRel[3] = row1[0]; rRel[4] = -row1[1]; rRel[5] = -row1[2]
                            rRel[6] = row2[0]; rRel[7] = -row2[1]; rRel[8] = -row2[2]
                        }
                    } catch (e: Exception) {
                        Log.w(TAG, "Could not parse .mat for ${spec.prefix}, using identity", e)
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
                    val thermalBitmap = spec.thermalPngFile?.let { BitmapFactory.decodeFile(it.absolutePath) }
                    val fusedBmpRaw = if (thermalBitmap != null) {
                        ThermalCalibrationManager.createFusedColorBitmap(rgbBitmap, thermalBitmap, legacyCal, 1.0f)
                    } else rgbBitmap
                    val pureThermalBmpRaw = if (thermalBitmap != null) {
                        ThermalCalibrationManager.createPureThermalColorBitmap(rgbBitmap.width, rgbBitmap.height, thermalBitmap, legacyCal)
                    } else rgbBitmap
                    val wasRotatedCcw = oriented !== rgbBitmap
                    val fusedBmp = if (wasRotatedCcw) MogeInterpreter.orientRgbToCalibratedLandscape(fusedBmpRaw, true) else fusedBmpRaw
                    val pureThermalBmp = if (wasRotatedCcw) MogeInterpreter.orientRgbToCalibratedLandscape(pureThermalBmpRaw, true) else pureThermalBmpRaw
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

    /**
     * Reusable LoopViM (`S=4` or `S=16`) + MoGe-2 `480x640` + Greedy Max-Overlap Sim(3) + 18x24
     * Grid Warp + Dual-Tier `DEPTH_F2_13DOF` (+ optional `F3`) Raw Thermal Merge used by both
     * offline dataset batch processing and live Multi-Scan merging.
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
            val idxToUniquePos = HashMap<Int, Int>(uniqueIdxList.size)
            uniqueIdxList.forEachIndexed { pos, frameIdx -> idxToUniquePos[frameIdx] = pos }

            val uniqueFrames = uniqueIdxList.map { orientedFrames[it] }
            val uniqueRawTemps = uniqueIdxList.map { rawTempsC.getOrNull(it) }
            val loopInputFrames = selectedIndices.map { orientedFrames[it] }
            val radioSettings = ThermalCalibrationManager.getRadiometricSettings(context)

            runLoopViMMergeInternal(
                context = context,
                orientedUniqueFrames = uniqueFrames,
                rawTempsUnique = uniqueRawTemps,
                loopViMInputFrames = loopInputFrames,
                selectedSlotIndices = selectedIndices,
                idxToUniquePos = idxToUniquePos,
                interpreter = interpreter,
                loopSteps = loopSteps,
                enableF3 = enableF3,
                radioSettings = radioSettings,
                exportTag = exportTag,
                latitude = latitude,
                longitude = longitude,
                onProgress = onProgress,
            )
        } catch (e: Exception) {
            Log.e(TAG, "LoopViM multi-view merge failed", e)
            null
        }
    }

    private suspend fun runLoopViMMergeInternal(
        context: Context,
        orientedUniqueFrames: List<Bitmap>,
        rawTempsUnique: List<FloatArray?>,
        loopViMInputFrames: List<Bitmap>,
        selectedSlotIndices: IntArray,
        idxToUniquePos: Map<Int, Int>,
        interpreter: MogeInterpreter,
        loopSteps: Int,
        enableF3: Boolean,
        radioSettings: RadiometricAlignmentSettings,
        exportTag: String,
        latitude: Double?,
        longitude: Double?,
        preferredAccelerator: InferenceAccelerator = ThermalCalibrationManager.getPreferredAccelerator(context),
        onProgress: (current: Int, total: Int, status: String) -> Unit,
    ): TripleReconstructionResult {
        val uniqueCount = orientedUniqueFrames.size
        val loopRes = LoopViMInterpreter.runMultiViewPoses(
            context = context,
            orientedLandscapeFrames = loopViMInputFrames,
            numSteps = loopSteps,
            preferredAccelerator = preferredAccelerator,
        ) { status, frac ->
            val pct = (frac * 65f).toInt().coerceIn(1, 65)
            onProgress(pct, 100, status)
        }

        // Map unique frame positions to their first occurrence slot in LoopViM output
        val firstSlotForUnique = IntArray(uniqueCount) { -1 }
        selectedSlotIndices.forEachIndexed { slotIdx, origIdx ->
            val uPos = idxToUniquePos.getValue(origIdx)
            if (firstSlotForUnique[uPos] < 0) firstSlotForUnique[uPos] = slotIdx
        }

        val activePoses = ArrayList<ThermalGeometryEngine.LoopViMPoseView>(uniqueCount)
        val unprojViews = ArrayList<ThermalGeometryEngine.UnprojectedView>(uniqueCount)
        for (u in 0 until uniqueCount) {
            val pct = 65 + ((u + 1) * 20) / uniqueCount
            withContext(Dispatchers.Main) {
                onProgress(pct, 100, "Running MoGe-2 depth on view ${u + 1}/$uniqueCount...")
            }
            val dense = interpreter.runDenseInference(orientedUniqueFrames[u])
                ?: throw IllegalStateException("MoGe-2 inference failed on view $u")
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
            unprojViews.add(unproj)
            activePoses.add(loopRes.poseViews[firstSlotForUnique[u]])
        }

        withContext(Dispatchers.Main) {
            onProgress(88, 100, "Fusing Sim(3) + 18x24 grid warp + Dual-Tier Raw Thermal...")
        }
        val fusionRes = ThermalGeometryEngine.runMultiViewFusionPanoramic(
            unprojViews = unprojViews,
            poseViews = activePoses,
        )
        val hasAllRaw = rawTempsUnique.all { it != null && it.size >= ThermalGeometryEngine.RAW_PIXELS }
        val rawList = if (hasAllRaw) rawTempsUnique.map { it!! } else null
        val meshStride = if (uniqueCount > 6) 3 else 2

        val fusedMesh = ThermalGeometryEngine.fuseDualTierThermalMesh(
            unprojViews = unprojViews,
            fusionRes = fusionRes,
            rawTempsAll = rawList,
            meshStride = meshStride,
            enableF3 = enableF3,
            panoCrop = true,
            rgbCalib = radioSettings.rgbCalib,
            baseCalib = radioSettings.depthF2,
        )

        withContext(Dispatchers.Main) {
            onProgress(95, 100, "Exporting unlit GLBs (RGB, Fused, Thermal) & Radiometric PLY...")
        }

        val ts = System.currentTimeMillis()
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
            loopRes.acceleratorUsed,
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
