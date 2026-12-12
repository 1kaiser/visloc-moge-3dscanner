package com.example.moge3dscanner.ui.main

import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

class DiskPipelineIntegrationTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun sixViewOutOfCorePipeline_streamsValidGlbAndPlyAndHitsCacheOnSecondPass() {
        val dir = tempFolder.newFolder("out_of_core_6v")
        val frameSpecs = createSixViewSyntheticDatasetDir(dir)
        val radioSettings = RadiometricAlignmentSettings()

        val selectedSlotIndices = intArrayOf(0, 1, 2, 3, 4, 5)
        val uniqueIdxList = selectedSlotIndices.toList()
        val idxToUniquePos = uniqueIdxList.withIndex().associate { (pos, idx) -> idx to pos }
        val uniqueStems = uniqueIdxList.map { frameSpecs[it].prefix }
        val runKey = DiskWorkCache.computeRunKey(uniqueStems, loopSteps = 8, targetViews = 20)

        var loopCallCount = 0
        var mogeCallCount = 0
        var releaseCount = 0
        var reloadCount = 0

        val activeAccel = DatasetBatchProcessor.ensureLoopViMPosesCached(
            dir = dir,
            runKey = runKey,
            frameSpecs = frameSpecs,
            uniqueIdxList = uniqueIdxList,
            selectedSlotIndices = selectedSlotIndices,
            idxToUniquePos = idxToUniquePos,
            isSliding = true,
            preferredAccelerator = InferenceAccelerator.CPU_XNNPACK,
            ensureReleased = { releaseCount++ },
            runWindowPoses = { decodeIndices, slotOrder, _, _ ->
                loopCallCount++
                val views = slotOrder.map { slot ->
                    buildSyntheticPoseView(decodeIndices[slot])
                }
                LoopViMInferenceResult(
                    poseViews = views,
                    encodeMs = 12L,
                    stepMs = 18L,
                    decodeMs = 10L,
                    acceleratorUsed = "CPU (XNNPACK)",
                )
            },
            onProgress = { _, _, _ -> },
        )
        assertEquals(2, loopCallCount) // Sliding windows: [0,1,2,3] and [2,3,4,5]
        assertEquals(1, releaseCount)

        DatasetBatchProcessor.ensureMogeViewsCached(
            dir = dir,
            frameSpecs = frameSpecs,
            uniqueIdxList = uniqueIdxList,
            modelName = "moge2_vits_test.tflite",
            rotatePortraitRgbCcw = true,
            ensureLoaded = {
                reloadCount++
                true
            },
            inferView = { spec ->
                mogeCallCount++
                val viewIdx = frameSpecs.indexOfFirst { it.prefix == spec.prefix }
                buildSyntheticUnprojectedView(viewIdx, radioSettings.rgbCalib)
            },
            onProgress = { _, _, _ -> },
        )
        assertEquals(6, mogeCallCount)
        assertEquals(1, reloadCount)

        val rawTempsPass1 = uniqueIdxList.map { idx ->
            ThermalGeometryEngine.parseRawThermalU16(frameSpecs[idx].rawFile!!.readBytes()).tempC
        }
        val resPass1 = DatasetBatchProcessor.runOutOfCoreFusionAndExport(
            datasetDir = dir,
            uniqueStems = uniqueStems,
            runKey = runKey,
            rawTemps = rawTempsPass1,
            radioSettings = radioSettings,
            meshStride = 3,
            enableF3 = true,
            initialPerViewP9 = null,
            exportTag = dir.name,
            acceleratorUsed = activeAccel,
        )

        // Verify disk-backed outputs & zero retained full-mesh ByteArrays
        assertNull(resPass1.fusedGlb)
        assertNull(resPass1.rgbGlb)
        assertNull(resPass1.thermalGlb)
        assertNull(resPass1.radiometricPly)
        assertNotNull(resPass1.fusedGlbFile)
        assertNotNull(resPass1.rgbGlbFile)
        assertNotNull(resPass1.thermalGlbFile)
        assertNotNull(resPass1.radiometricPlyFile)
        assertTrue(resPass1.fusedGlbFile!!.isFile)
        assertTrue(resPass1.rgbGlbFile!!.isFile)
        assertTrue(resPass1.thermalGlbFile!!.isFile)
        assertTrue(resPass1.radiometricPlyFile!!.isFile)

        // Verify preview point clouds are populated and capped <= 120,000 points
        val (fusedPos, fusedCol) = resPass1.fused
        val (rgbPos, rgbCol) = resPass1.rgb
        val (thPos, thCol) = resPass1.thermal
        assertTrue(fusedPos.isNotEmpty() && fusedPos.size == fusedCol.size)
        assertTrue(rgbPos.isNotEmpty() && rgbPos.size == rgbCol.size)
        assertTrue(thPos.isNotEmpty() && thPos.size == thCol.size)
        assertTrue(fusedPos.size / 3 <= 120_000)
        assertTrue(rgbPos.size / 3 <= 120_000)
        assertTrue(thPos.size / 3 <= 120_000)

        // Verify lazy GLB v2 readers
        verifyGlbV2(resPass1.readGlbBytes(PointCloudColorMode.FUSED), resPass1.fusedGlbFile.length())
        verifyGlbV2(resPass1.readGlbBytes(PointCloudColorMode.RGB), resPass1.rgbGlbFile.length())
        verifyGlbV2(resPass1.readGlbBytes(PointCloudColorMode.THERMAL), resPass1.thermalGlbFile.length())

        // Verify lazy binary little-endian Radiometric PLY with finite temperature_c
        verifyRadiometricPly(resPass1.readRadiometricPlyBytes(), expectedHotC = 39.5f, expectedCoolC = 24.0f)

        // Verify cache stats & temporary chunk cleanup
        assertFalse("mesh_tmp/ must be cleared after Phase C export", File(dir, "work_cache/mesh_tmp").exists())
        val statsAfterPass1 = DiskWorkCache.getCacheStats(dir)
        assertEquals(6, statsAfterPass1.mogeCachedCount)
        assertEquals(2, statsAfterPass1.poseWindowCount)
        assertTrue(statsAfterPass1.totalBytes > 0L)

        // Pass 2: 0 LoopViM and 0 MoGe-2 recomputations on identical cache
        loopCallCount = 0
        mogeCallCount = 0
        releaseCount = 0
        reloadCount = 0

        val accelPass2 = DatasetBatchProcessor.ensureLoopViMPosesCached(
            dir = dir,
            runKey = runKey,
            frameSpecs = frameSpecs,
            uniqueIdxList = uniqueIdxList,
            selectedSlotIndices = selectedSlotIndices,
            idxToUniquePos = idxToUniquePos,
            isSliding = true,
            preferredAccelerator = InferenceAccelerator.CPU_XNNPACK,
            ensureReleased = { releaseCount++ },
            runWindowPoses = { _, _, _, _ ->
                loopCallCount++
                throw AssertionError("LoopViM should not execute on cache hit")
            },
            onProgress = { _, _, _ -> },
        )
        DatasetBatchProcessor.ensureMogeViewsCached(
            dir = dir,
            frameSpecs = frameSpecs,
            uniqueIdxList = uniqueIdxList,
            modelName = "moge2_vits_test.tflite",
            rotatePortraitRgbCcw = true,
            ensureLoaded = {
                reloadCount++
                true
            },
            inferView = {
                mogeCallCount++
                throw AssertionError("MoGe-2 should not execute on cache hit")
            },
            onProgress = { _, _, _ -> },
        )
        assertEquals(0, loopCallCount)
        assertEquals(0, mogeCallCount)
        assertEquals(0, releaseCount)
        assertEquals(0, reloadCount)

        val resPass2 = DatasetBatchProcessor.runOutOfCoreFusionAndExport(
            datasetDir = dir,
            uniqueStems = uniqueStems,
            runKey = runKey,
            rawTemps = rawTempsPass1,
            radioSettings = radioSettings,
            meshStride = 3,
            enableF3 = true,
            initialPerViewP9 = null,
            exportTag = dir.name,
            acceleratorUsed = accelPass2,
        )
        verifyGlbV2(resPass2.readGlbBytes(PointCloudColorMode.FUSED), resPass2.fusedGlbFile!!.length())
        verifyRadiometricPly(resPass2.readRadiometricPlyBytes(), expectedHotC = 39.5f, expectedCoolC = 24.0f)
    }

    @Test
    fun normalizeMogeAccelerator_mapsHybridToCpuAndPreservesOtherModes() {
        assertEquals(
            InferenceAccelerator.CPU_XNNPACK,
            MogeInterpreter.normalizeMogeAccelerator(InferenceAccelerator.HYBRID_AUTO),
        )
        assertEquals(
            InferenceAccelerator.CPU_XNNPACK,
            MogeInterpreter.normalizeMogeAccelerator(InferenceAccelerator.CPU_XNNPACK),
        )
        assertEquals(
            InferenceAccelerator.NNAPI_NPU,
            MogeInterpreter.normalizeMogeAccelerator(InferenceAccelerator.NNAPI_NPU),
        )
        assertEquals(
            InferenceAccelerator.GPU_OPENCL,
            MogeInterpreter.normalizeMogeAccelerator(InferenceAccelerator.GPU_OPENCL),
        )
    }

    @Test
    fun partialCacheResume_runsOnlyMissingWindowAndMissingMogeViews() {
        val dir = tempFolder.newFolder("out_of_core_resume")
        val frameSpecs = createSixViewSyntheticDatasetDir(dir)
        val radioSettings = RadiometricAlignmentSettings()

        val selectedSlotIndices = intArrayOf(0, 1, 2, 3, 4, 5)
        val uniqueIdxList = selectedSlotIndices.toList()
        val idxToUniquePos = uniqueIdxList.withIndex().associate { (pos, idx) -> idx to pos }
        val uniqueStems = uniqueIdxList.map { frameSpecs[it].prefix }
        val runKey = DiskWorkCache.computeRunKey(uniqueStems, loopSteps = 8, targetViews = 20)

        // Simulate partial run interrupted after window 0 (frames 0..3) and first 4 MoGe views
        val win0Poses = (0..3).map { buildSyntheticPoseView(it) }
        DiskWorkCache.savePoseWindow(dir, runKey, 0, win0Poses)
        for (i in 0..3) {
            DiskWorkCache.saveStitchedPose(dir, runKey, frameSpecs[i].prefix, win0Poses[i])
        }
        DiskWorkCache.ensureMogeCacheCompatible(dir, "moge2_vits_test.tflite", rotatePortraitRgbCcw = true)
        for (i in 0..3) {
            DiskWorkCache.saveMogeView(dir, frameSpecs[i].prefix, buildSyntheticUnprojectedView(i, radioSettings.rgbCalib))
        }

        val resumedWindows = ArrayList<List<Int>>()
        val resumedMogeStems = ArrayList<String>()

        DatasetBatchProcessor.ensureLoopViMPosesCached(
            dir = dir,
            runKey = runKey,
            frameSpecs = frameSpecs,
            uniqueIdxList = uniqueIdxList,
            selectedSlotIndices = selectedSlotIndices,
            idxToUniquePos = idxToUniquePos,
            isSliding = true,
            preferredAccelerator = InferenceAccelerator.CPU_XNNPACK,
            ensureReleased = {},
            runWindowPoses = { decodeIndices, slotOrder, _, _ ->
                resumedWindows.add(decodeIndices)
                val views = slotOrder.map { slot ->
                    buildSyntheticPoseView(decodeIndices[slot])
                }
                LoopViMInferenceResult(views, 8L, 10L, 6L, "CPU (XNNPACK)")
            },
            onProgress = { _, _, _ -> },
        )
        DatasetBatchProcessor.ensureMogeViewsCached(
            dir = dir,
            frameSpecs = frameSpecs,
            uniqueIdxList = uniqueIdxList,
            modelName = "moge2_vits_test.tflite",
            rotatePortraitRgbCcw = true,
            ensureLoaded = { true },
            inferView = { spec ->
                resumedMogeStems.add(spec.prefix)
                val idx = frameSpecs.indexOfFirst { it.prefix == spec.prefix }
                buildSyntheticUnprojectedView(idx, radioSettings.rgbCalib)
            },
            onProgress = { _, _, _ -> },
        )

        assertEquals(listOf(listOf(2, 3, 4, 5)), resumedWindows)
        assertEquals(listOf("00000004", "00000005"), resumedMogeStems)

        val rawTemps = uniqueIdxList.map { idx ->
            ThermalGeometryEngine.parseRawThermalU16(frameSpecs[idx].rawFile!!.readBytes()).tempC
        }
        val res = DatasetBatchProcessor.runOutOfCoreFusionAndExport(
            datasetDir = dir,
            uniqueStems = uniqueStems,
            runKey = runKey,
            rawTemps = rawTemps,
            radioSettings = radioSettings,
            meshStride = 3,
            enableF3 = false,
            initialPerViewP9 = null,
            exportTag = "resume",
            acceleratorUsed = "CPU",
        )
        verifyGlbV2(res.readGlbBytes(PointCloudColorMode.FUSED), res.fusedGlbFile!!.length())
        verifyRadiometricPly(res.readRadiometricPlyBytes(), expectedHotC = 39.5f, expectedCoolC = 24.0f)
    }

    private fun createSixViewSyntheticDatasetDir(dir: File): List<DatasetFrameSpec> {
        val calib = ThermalGeometryEngine.RgbCalibration()
        val f2 = ThermalGeometryEngine.DepthF2Calibration()
        val h = ThermalGeometryEngine.MOGE_OUT_H
        val w = ThermalGeometryEngine.MOGE_OUT_W
        val rRig = ThermalGeometryEngine.eulerRotMat(f2.params9[3], f2.params9[4], f2.params9[5])

        for (i in 0 until 6) {
            val stem = String.format("%08d", i)
            File(dir, "$stem.jpg").writeBytes(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xD9.toByte()))

            val rawTempC = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { 24.0f }
            val shiftPx = (i - 2.5) * 8.0
            for (iy in 0..140) {
                val py = 150.0 + (180.0 * iy) / 140.0
                val ry0 = (py - calib.cy) / calib.fx
                for (ix in 0..140) {
                    val px = (230.0 - shiftPx) + (160.0 * ix) / 140.0
                    if (px < 0.0 || px >= w) continue
                    val rx0 = (px - calib.cx) / calib.fx
                    val sc = 1.0 / (1.0 + calib.k1 * (rx0 * rx0 + ry0 * ry0))
                    val cx = rx0 * sc * 0.90
                    val cy = ry0 * sc * 0.90
                    val cz = 0.90
                    val ptz = rRig[2][0] * cx + rRig[2][1] * cy + rRig[2][2] * cz + f2.params9[8]
                    if (ptz <= 0.08) continue
                    val ptx = rRig[0][0] * cx + rRig[0][1] * cy + rRig[0][2] * cz + f2.params9[6]
                    val pty = rRig[1][0] * cx + rRig[1][1] * cy + rRig[1][2] * cz + f2.params9[7]
                    val proj = ThermalGeometryEngine.projectThermalBrownConrady(
                        ptx / ptz,
                        pty / ptz,
                        f2.params9[0],
                        f2.params9[1],
                        f2.params9[2],
                        f2.dist4,
                    )
                    if (proj.inR && proj.u in 0.0..(ThermalGeometryEngine.RAW_W - 1.0) &&
                        proj.v in 0.0..(ThermalGeometryEngine.RAW_H - 1.0)
                    ) {
                        val ui = proj.u.roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_W - 1)
                        val vi = proj.v.roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_H - 1)
                        rawTempC[vi * ThermalGeometryEngine.RAW_W + ui] = 39.5f
                    }
                }
            }
            val rawBytes = encodeRawThermalU16(rawTempC)
            File(dir, "${stem}_thermal.raw").writeBytes(rawBytes)
        }
        val discovered = ParallelThermalAligner.discoverDatasetFrames(dir)
        assertEquals(6, discovered.size)
        return discovered
    }

    private fun encodeRawThermalU16(tempC: FloatArray): ByteArray {
        val out = ByteArray(ThermalGeometryEngine.RAW_BYTES)
        for (i in 0 until ThermalGeometryEngine.RAW_PIXELS) {
            val u = ((tempC[i] - 3.9) / 0.0373349 + 4405.0).roundToInt().coerceIn(0, 65535)
            out[2 * i] = (u and 0xFF).toByte()
            out[2 * i + 1] = ((u ushr 8) and 0xFF).toByte()
        }
        return out
    }

    private fun buildSyntheticUnprojectedView(
        viewIdx: Int,
        calib: ThermalGeometryEngine.RgbCalibration,
    ): ThermalGeometryEngine.UnprojectedView {
        val h = ThermalGeometryEngine.MOGE_OUT_H
        val w = ThermalGeometryEngine.MOGE_OUT_W
        val nPix = h * w
        val ptsCv = FloatArray(nPix * 3)
        val mask = FloatArray(nPix) { 1.0f }
        val rgbU8 = ByteArray(nPix * 3)
        val shiftPx = (viewIdx - 2.5) * 8.0
        for (y in 0 until h) {
            val ry0 = (y - calib.cy) / calib.fx
            for (x in 0 until w) {
                val idx = y * w + x
                val xRef = x + shiftPx
                val isFg = xRef in 230.0..390.0 && y in 150..330
                val zCv = if (isFg) 0.90 else 1.85 + 0.10 * sin(xRef * 0.02)
                val rx0 = (x - calib.cx) / calib.fx
                ptsCv[3 * idx] = (rx0 * zCv).toFloat()
                ptsCv[3 * idx + 1] = (ry0 * zCv).toFloat()
                ptsCv[3 * idx + 2] = zCv.toFloat()

                val luma = if (isFg) 220 else (60 + ((x * 3 + y * 5) % 45))
                rgbU8[3 * idx] = luma.toByte()
                rgbU8[3 * idx + 1] = (luma - 10).coerceAtLeast(0).toByte()
                rgbU8[3 * idx + 2] = (luma - 20).coerceAtLeast(0).toByte()
            }
        }
        return ThermalGeometryEngine.safeUnprojectMoGeGltf(
            points = ptsCv,
            normal = null,
            mask = mask,
            metricScale = 1.0f,
            rgbU8 = rgbU8,
            h = h,
            w = w,
            alreadyMetric = true,
            includeColorFloats = false,
        )
    }

    private fun buildSyntheticPoseView(viewIdx: Int): ThermalGeometryEngine.LoopViMPoseView {
        val svH = ThermalGeometryEngine.SOLV_H
        val svW = ThermalGeometryEngine.SOLV_W
        val svN = svH * svW
        val shiftPx = (viewIdx - 2.5) * 8.0
        val yawRad = (viewIdx - 2.5) * 3.0 * (PI / 180.0)
        val tx = (0.04 * (viewIdx - 2.5)).toFloat()
        val ty = (0.015 * sin(viewIdx.toDouble())).toFloat()
        val poseEnc = floatArrayOf(
            tx,
            ty,
            0f,
            0f,
            sin(0.5 * yawRad).toFloat(),
            0f,
            cos(0.5 * yawRad).toFloat(),
            0.72f,
            0.92f,
        )
        val depth = FloatArray(svN)
        val conf = FloatArray(svN)
        val h = ThermalGeometryEngine.MOGE_OUT_H
        val w = ThermalGeometryEngine.MOGE_OUT_W
        for (sy in 0 until svH) {
            val py = ((sy.toDouble() / (svH - 1)) * (h - 1))
            for (sx in 0 until svW) {
                val px = ((sx.toDouble() / (svW - 1)) * (w - 1))
                val xRef = px + shiftPx
                val isFg = xRef in 230.0..390.0 && py in 150.0..330.0
                val sp = sy * svW + sx
                depth[sp] = if (isFg) 0.90f else (1.85f + (0.10 * sin(xRef * 0.02)).toFloat())
                conf[sp] = if (sx in 24 until (svW - 24) && sy in 20 until (svH - 20)) 2.5f else 0.1f
            }
        }
        val worldPtsGl = ThermalGeometryEngine.unprojectLoopViMViewGltf(depth, poseEnc, svH, svW)
        return ThermalGeometryEngine.LoopViMPoseView(
            depth = depth,
            conf = conf,
            poseEnc = poseEnc,
            worldPtsGl = worldPtsGl,
        )
    }

    private fun verifyGlbV2(bytes: ByteArray?, expectedFileLength: Long) {
        assertNotNull(bytes)
        val b = bytes!!
        assertEquals(expectedFileLength.toInt(), b.size)
        assertTrue(b.size >= 20)
        val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(0x46546C67, bb.getInt(0)) // "glTF"
        assertEquals(2, bb.getInt(4)) // version 2
        assertEquals(b.size, bb.getInt(8)) // total length
    }

    private fun verifyRadiometricPly(bytes: ByteArray?, expectedHotC: Float, expectedCoolC: Float) {
        assertNotNull(bytes)
        val b = bytes!!
        val marker = "end_header\n".toByteArray(Charsets.US_ASCII)
        var headerEnd = -1
        for (i in 0..(b.size - marker.size)) {
            var match = true
            for (j in marker.indices) {
                if (b[i + j] != marker[j]) {
                    match = false
                    break
                }
            }
            if (match) {
                headerEnd = i + marker.size
                break
            }
        }
        assertTrue("Missing PLY end_header", headerEnd > 0)
        val header = String(b, 0, headerEnd, Charsets.US_ASCII)
        assertTrue(header.startsWith("ply\nformat binary_little_endian 1.0\n"))
        assertTrue(header.contains("property float temperature_c\n"))
        val vertMatch = Regex("element vertex (\\d+)").find(header)
        assertNotNull(vertMatch)
        val vertCount = vertMatch!!.groupValues[1].toInt()
        assertTrue(vertCount > 0)
        assertEquals(headerEnd + vertCount * 19, b.size)

        val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
        var finiteCount = 0
        var sawWarm = false
        var sawCool = false
        for (i in 0 until vertCount) {
            val base = headerEnd + i * 19
            val t = bb.getFloat(base + 15)
            if (t.isFinite()) {
                finiteCount++
                if (t >= expectedHotC - 1.5f) sawWarm = true
                if (t <= expectedCoolC + 1.5f) sawCool = true
            }
        }
        assertTrue("Expected finite radiometric vertices", finiteCount > 0)
        assertTrue("Expected warm target temperatures (~${expectedHotC}C)", sawWarm)
        assertTrue("Expected cool background temperatures (~${expectedCoolC}C)", sawCool)
    }
}
