package com.example.moge3dscanner.geometry

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ThermalGeometryEngineTest {

    private fun putU16Le(buf: ByteArray, offset: Int, value: Int) {
        buf[offset] = (value and 0xFF).toByte()
        buf[offset + 1] = ((value ushr 8) and 0xFF).toByte()
    }

    private fun readInt32Le(buf: ByteArray, offset: Int): Int {
        return (buf[offset].toInt() and 0xFF) or
            ((buf[offset + 1].toInt() and 0xFF) shl 8) or
            ((buf[offset + 2].toInt() and 0xFF) shl 16) or
            ((buf[offset + 3].toInt() and 0xFF) shl 24)
    }

    @Test
    fun rawToCelsius_and_parseRawThermalU16_matchCalibration() {
        assertEquals(3.9f, ThermalGeometryEngine.rawToCelsius(4405), 1e-4f)
        assertEquals(100.0f, ThermalGeometryEngine.rawToCelsius(6979), 0.02f)

        val rawBytes = ByteArray(ThermalGeometryEngine.RAW_BYTES)
        for (i in 0 until ThermalGeometryEngine.RAW_PIXELS) {
            val v = when (i) {
                0 -> 4405
                1 -> 6979
                else -> 5000
            }
            putU16Le(rawBytes, i * 2, v)
        }
        val parsed = ThermalGeometryEngine.parseRawThermalU16(rawBytes)
        assertEquals(ThermalGeometryEngine.RAW_PIXELS, parsed.tempC.size)
        assertEquals(3.9f, parsed.minC, 1e-4f)
        assertEquals(100.0f, parsed.maxC, 0.02f)
        assertEquals(ThermalGeometryEngine.rawToCelsius(5000), parsed.medianC, 1e-3f)

        var threw = false
        try {
            ThermalGeometryEngine.parseRawThermalU16(ByteArray(128))
        } catch (_: IllegalArgumentException) {
            threw = true
        }
        assertTrue(threw, "Expected IllegalArgumentException on truncated .raw payload")
    }

    @Test
    fun recoverFocalShift_recoversKnownFocalAndDepth() {
        val h = ThermalGeometryEngine.MOGE_OUT_H
        val w = ThermalGeometryEngine.MOGE_OUT_W
        val nPix = h * w
        val pts = FloatArray(nPix * 3)
        val mask = FloatArray(nPix) { 1.0f }
        val ar = w.toDouble() / h.toDouble()
        val denom = sqrt(1.0 + ar * ar)
        val spanX = ar / denom
        val spanY = 1.0 / denom

        for (y in 0 until h) {
            val vN = ((2.0 * y) / (h - 1) - 1.0) * spanY * ((h - 1).toDouble() / h)
            for (x in 0 until w) {
                val uN = ((2.0 * x) / (w - 1) - 1.0) * spanX * ((w - 1).toDouble() / w)
                val zTrue = 4.0 + 1.5 * sin(x * 0.02) * cos(y * 0.02)
                val i = y * w + x
                pts[3 * i] = ((uN / 1.25) * zTrue).toFloat()
                pts[3 * i + 1] = ((vN / 1.25) * zTrue).toFloat()
                pts[3 * i + 2] = zTrue.toFloat()
            }
        }

        val fs = ThermalGeometryEngine.recoverFocalShift(pts, mask, h, w)
        assertEquals(1.25, fs.focal, 0.05)
        assertEquals(0.0, fs.shift, 0.12)

        val rgbU8 = ByteArray(nPix * 3) { 180.toByte() }
        val unproj = ThermalGeometryEngine.safeUnprojectMoGeGltf(pts, null, mask, 1.0f, rgbU8, h, w, alreadyMetric = false)
        val midIdx = 240 * w + 320
        val zTrueMid = 4.0 + 1.5 * sin(320 * 0.02) * cos(240 * 0.02)
        assertTrue(unproj.validMask[midIdx].toInt() == 1)
        assertEquals(zTrueMid.toFloat(), unproj.ptsGridCv[3 * midIdx + 2], 0.08f)
    }

    @Test
    fun calibrateMogePtsToRgbRays_recoversRgbFocal_andHandlesFallbackScale() {
        val h = ThermalGeometryEngine.MOGE_OUT_H
        val w = ThermalGeometryEngine.MOGE_OUT_W
        val calib = ThermalGeometryEngine.RgbCalibration()
        val ptsCv = FloatArray(h * w * 3)
        val validMask = ByteArray(h * w) { 1 }
        for (y in 0 until h) {
            for (x in 0 until w) {
                val i = y * w + x
                val z = 3.0 + 0.3 * sin(x * 0.01) * cos(y * 0.01)
                ptsCv[3 * i] = (((x - calib.cx) / calib.fx) * z).toFloat()
                ptsCv[3 * i + 1] = (((y - calib.cy) / calib.fx) * z).toFloat()
                ptsCv[3 * i + 2] = z.toFloat()
            }
        }
        val cal = ThermalGeometryEngine.calibrateMogePtsToRgbRays(ptsCv, validMask, h, w, calib)
        assertEquals(calib.fx, cal.fMoge, 1.0)
        assertTrue(cal.ptsCal.all { it.isFinite() })

        // Verify 518x518 fallback scaling runs cleanly with finite outputs
        val h518 = 518
        val pts518 = FloatArray(h518 * h518 * 3)
        val m518 = ByteArray(h518 * h518) { 1 }
        val f518 = calib.fx * (h518.toDouble() / h)
        for (y in 0 until h518) {
            for (x in 0 until h518) {
                val i = y * h518 + x
                val z = 2.5
                pts518[3 * i] = (((x - 259.0) / f518) * z).toFloat()
                pts518[3 * i + 1] = (((y - 259.0) / f518) * z).toFloat()
                pts518[3 * i + 2] = z.toFloat()
            }
        }
        val cal518 = ThermalGeometryEngine.calibrateMogePtsToRgbRays(pts518, m518, h518, h518, calib)
        assertEquals(f518, cal518.fMoge, 1.5)
        assertTrue(cal518.ptsCal.all { it.isFinite() })
    }

    @Test
    fun projectThermalBrownConrady_centerAndRadialGuard() {
        val f2 = ThermalGeometryEngine.DepthF2Calibration()
        val p9 = f2.params9
        val center = ThermalGeometryEngine.projectThermalBrownConrady(0.0, 0.0, p9[0], p9[1], p9[2], f2.dist4)
        assertTrue(center.inR)
        assertEquals(131.9643, center.u, 1e-4)
        assertEquals(99.99364, center.v, 1e-4)

        val edge = ThermalGeometryEngine.projectThermalBrownConrady(2.0, 2.0, p9[0], p9[1], p9[2], f2.dist4)
        assertFalse(edge.inR, "Expected r^2 > 0.65 guard to reject extreme off-axis ray")
    }

    @Test
    fun projectSingleViewThermal_producesZeroGreyThermalOnlyAndFusedColors() {
        val h = ThermalGeometryEngine.MOGE_OUT_H
        val w = ThermalGeometryEngine.MOGE_OUT_W
        val nPix = h * w
        val calib = ThermalGeometryEngine.RgbCalibration()
        val ptsCv = FloatArray(nPix * 3)
        val mask = FloatArray(nPix) { 1.0f }
        val rgbU8 = ByteArray(nPix * 3)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val i = y * w + x
                val d = 2.2 + 0.15 * sin(x * 0.03) * cos(y * 0.03)
                ptsCv[3 * i] = (((x - calib.cx) / calib.fx) * d).toFloat()
                ptsCv[3 * i + 1] = (((y - calib.cy) / calib.fx) * d).toFloat()
                ptsCv[3 * i + 2] = d.toFloat()
                rgbU8[3 * i] = (40 + (x % 80)).toByte()
                rgbU8[3 * i + 1] = (100 + (y % 80)).toByte()
                rgbU8[3 * i + 2] = 180.toByte()
            }
        }
        val view = ThermalGeometryEngine.safeUnprojectMoGeGltf(ptsCv, null, mask, 1.0f, rgbU8, h, w, alreadyMetric = true)
        val rawTempC = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { idx ->
            val x = idx % ThermalGeometryEngine.RAW_W
            val y = idx / ThermalGeometryEngine.RAW_W
            22.0f + (x / 256.0f) * 12.0f + (y / 192.0f) * 6.0f
        }

        val sv = ThermalGeometryEngine.projectSingleViewThermal(view, rawTempC, stride = 2, enableF3 = true)
        assertTrue(sv.mesh.stats.coveragePct > 30.0)
        assertTrue(sv.mesh.stats.triCountRgb > 1000)
        assertTrue(sv.mesh.stats.triCountThOnly > 500)
        assertEquals(sv.glPositions.size, sv.rgbColorsFloat.size)
        assertEquals(sv.glPositions.size, sv.fusedColorsFloat.size)
        assertEquals(h * w * 3, sv.fused2DRgbU8.size)
        assertEquals((w / 4) * (h / 4) * 3, sv.rawCvPositions.size)

        // Ensure 0% cool-gray contamination in Thermal-Only submesh
        val cg = ThermalGeometryEngine.COOL_GRAY_RGB
        val thCols = sv.mesh.thOnlyColorsU8
        for (i in 0 until thCols.size / 3) {
            val isCoolGray = thCols[3 * i] == cg[0] && thCols[3 * i + 1] == cg[1] && thCols[3 * i + 2] == cg[2]
            assertFalse(isCoolGray, "Thermal-Only vertex $i must not have cool-gray fallback color")
        }

        val glb = ThermalGeometryEngine.exportMeshToGlb(
            sv.mesh.thOnlyPositions, sv.mesh.thOnlyColorsU8, sv.mesh.thOnlyIndices, sv.mesh.thOnlyNormals,
            latitude = 12.9716, longitude = 77.5946,
        )
        assertEquals(0x46546C67, readInt32Le(glb, 0))
        assertEquals(2, readInt32Le(glb, 4))
        assertEquals(glb.size, readInt32Le(glb, 8))
        val jsonChunkLen = readInt32Le(glb, 12)
        val glbText = glb.decodeToString(20, 20 + jsonChunkLen)
        assertTrue(glbText.contains("KHR_materials_unlit"))
        assertTrue(glbText.contains("gps_latitude"))

        val ply = ThermalGeometryEngine.exportRadiometricPly(
            sv.mesh.positions, sv.mesh.colorsThermalU8, sv.mesh.tempC,
            latitude = 12.9716, longitude = 77.5946,
        )
        val plyStr = ply.decodeToString(0, min(ply.size, 1024))
        assertTrue(plyStr.contains("property float temperature_c"))
        assertTrue(plyStr.contains("comment gps_latitude: 12.9716"))
    }

    @Test
    fun loopvimPose_yawSpan_and_robustUmeyamaSim3() {
        val r0 = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
        val r90 = arrayOf(
            doubleArrayOf(0.0, 0.0, 1.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(-1.0, 0.0, 0.0),
        )
        assertEquals(90.0, ThermalGeometryEngine.computeYawSpanDeg(listOf(r0, r90)), 0.5)

        val pose = floatArrayOf(0.1f, -0.2f, 0.3f, 0f, 0.1f, 0f, 0.995f, (45.0 * PI / 180.0).toFloat(), (60.0 * PI / 180.0).toFloat())
        val ext = ThermalGeometryEngine.poseEncToExtriIntri(pose, 378, 504)
        val rGl = ext.rGl
        val det = rGl[0][0] * (rGl[1][1] * rGl[2][2] - rGl[1][2] * rGl[2][1]) -
            rGl[0][1] * (rGl[1][0] * rGl[2][2] - rGl[1][2] * rGl[2][0]) +
            rGl[0][2] * (rGl[1][0] * rGl[2][1] - rGl[1][1] * rGl[2][0])
        assertEquals(1.0, det, 1e-5)

        // Robust Umeyama recovery with 15% outlier corruption
        val n = 100
        val src = DoubleArray(n * 3)
        val dst = DoubleArray(n * 3)
        val w = DoubleArray(n) { 1.0 }
        val trueScale = 1.75
        val trueR = ThermalGeometryEngine.eulerRotMat(0.10, -0.25, 0.08)
        val trueT = doubleArrayOf(0.4, -0.3, 1.2)
        for (i in 0 until n) {
            val sx = ((i % 10) - 4.5) * 0.4
            val sy = ((i / 10) - 4.5) * 0.4
            val sz = -2.0 - 0.3 * sin(i * 0.5)
            src[3 * i] = sx; src[3 * i + 1] = sy; src[3 * i + 2] = sz
            var dx = trueScale * (trueR[0][0] * sx + trueR[0][1] * sy + trueR[0][2] * sz) + trueT[0]
            var dy = trueScale * (trueR[1][0] * sx + trueR[1][1] * sy + trueR[1][2] * sz) + trueT[1]
            var dz = trueScale * (trueR[2][0] * sx + trueR[2][1] * sy + trueR[2][2] * sz) + trueT[2]
            if (i % 7 == 0) {
                dx += 5.0; dy -= 4.0; dz += 3.0
            }
            dst[3 * i] = dx; dst[3 * i + 1] = dy; dst[3 * i + 2] = dz
        }
        val sim = ThermalGeometryEngine.solveRobustUmeyamaSim3(src, dst, w)
        assertEquals(trueScale, sim.scale, 0.08)
        assertEquals(trueT[0], sim.t[0], 0.12)
        assertEquals(trueT[1], sim.t[1], 0.12)
        assertEquals(trueT[2], sim.t[2], 0.12)
    }

    @Test
    fun multiViewFusionPanoramic_and_dualTierThermalMesh_exportValidGlbAndPly() {
        val h = ThermalGeometryEngine.MOGE_OUT_H
        val w = ThermalGeometryEngine.MOGE_OUT_W
        val nPix = h * w
        val calib = ThermalGeometryEngine.RgbCalibration()

        val rgbA = ByteArray(nPix * 3) { 180.toByte() }
        val mask = FloatArray(nPix) { 1.0f }
        val ptsCam0 = FloatArray(nPix * 3)
        val ptsCam1 = FloatArray(nPix * 3)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val i = y * w + x
                val d = 3.0 + 0.2 * sin(x * 0.03) * cos(y * 0.03)
                val px = ((x - calib.cx) / calib.fx) * d
                val py = ((y - calib.cy) / calib.fx) * d
                ptsCam0[3 * i] = px.toFloat()
                ptsCam0[3 * i + 1] = py.toFloat()
                ptsCam0[3 * i + 2] = d.toFloat()
                // Slightly perturb view 1 scale so Stage B/C refinement has real alignment work
                ptsCam1[3 * i] = (px * 0.92).toFloat()
                ptsCam1[3 * i + 1] = (py * 0.92).toFloat()
                ptsCam1[3 * i + 2] = (d * 0.92).toFloat()
            }
        }
        val uv0 = ThermalGeometryEngine.safeUnprojectMoGeGltf(ptsCam0, null, mask, 1.0f, rgbA, h, w, alreadyMetric = true)
        val uv1 = ThermalGeometryEngine.safeUnprojectMoGeGltf(ptsCam1, null, mask, 1.0f, rgbA, h, w, alreadyMetric = true)

        val svH = ThermalGeometryEngine.SOLV_H
        val svW = ThermalGeometryEngine.SOLV_W
        val svPts = FloatArray(svH * svW * 3)
        val svConf = FloatArray(svH * svW) { 5.0f }
        for (y in 0 until svH) {
            val sy = ((y.toDouble() / (svH - 1)) * (h - 1)).toInt().coerceIn(0, h - 1)
            for (x in 0 until svW) {
                val sx = ((x.toDouble() / (svW - 1)) * (w - 1)).toInt().coerceIn(0, w - 1)
                val si = sy * w + sx
                val di = y * svW + x
                svPts[3 * di] = uv0.ptsGridGltf[3 * si]
                svPts[3 * di + 1] = uv0.ptsGridGltf[3 * si + 1]
                svPts[3 * di + 2] = uv0.ptsGridGltf[3 * si + 2]
            }
        }
        val pose0 = ThermalGeometryEngine.LoopViMPoseView(FloatArray(svH * svW) { 3f }, svConf, FloatArray(9), svPts)
        val pose1 = ThermalGeometryEngine.LoopViMPoseView(FloatArray(svH * svW) { 3f }, svConf, FloatArray(9), svPts)

        val fusionRes = ThermalGeometryEngine.runMultiViewFusionPanoramic(listOf(uv0, uv1), listOf(pose0, pose1))
        assertTrue(fusionRes.stageCMedianCm <= fusionRes.stageAMedianCm + 1.0)

        val rawT = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { idx ->
            24.0f + (idx % ThermalGeometryEngine.RAW_W) * 0.04f
        }
        val fused = ThermalGeometryEngine.fuseDualTierThermalMesh(
            unprojViews = listOf(uv0, uv1),
            fusionRes = fusionRes,
            rawTempsAll = listOf(rawT, rawT),
            meshStride = 3,
            enableF3 = false,
            panoCrop = true,
        )

        assertTrue(fused.stats.triCountRgb > 100)
        assertTrue(fused.stats.triCountThOnly > 100)
        assertTrue(fused.stats.coveragePct > 30.0)

        val cg = ThermalGeometryEngine.COOL_GRAY_RGB
        for (i in 0 until fused.thOnlyColorsU8.size / 3) {
            val isGray = fused.thOnlyColorsU8[3 * i] == cg[0] &&
                fused.thOnlyColorsU8[3 * i + 1] == cg[1] &&
                fused.thOnlyColorsU8[3 * i + 2] == cg[2]
            assertFalse(isGray, "Thermal-Only submesh must contain 0% cool-gray vertices")
        }

        val glbTh = ThermalGeometryEngine.exportMeshToGlb(
            fused.thOnlyPositions, fused.thOnlyColorsU8, fused.thOnlyIndices, fused.thOnlyNormals
        )
        val jsonThLen = readInt32Le(glbTh, 12)
        assertTrue(glbTh.decodeToString(20, 20 + jsonThLen).contains("KHR_materials_unlit"))

        val ply = ThermalGeometryEngine.exportRadiometricPly(fused.positions, fused.colorsThermalU8, fused.tempC)
        val plyText = ply.decodeToString(0, min(ply.size, 1024))
        assertTrue(plyText.contains("property float temperature_c"))
        val headerEnd = plyText.indexOf("end_header\n") + "end_header\n".length
        assertEquals(headerEnd + (fused.positions.size / 3) * 19, ply.size)
    }

    @Test
    fun selectLoopViMViewIndices_handlesUnderAndOverTargetCount() {
        assertContentEquals(intArrayOf(0, 1, 1, 1), ThermalGeometryEngine.selectLoopViMViewIndices(2, 4))
        assertContentEquals(intArrayOf(0, 1, 2, 2), ThermalGeometryEngine.selectLoopViMViewIndices(3, 4))
        assertContentEquals(intArrayOf(0, 1, 2, 3), ThermalGeometryEngine.selectLoopViMViewIndices(4, 4))
        assertContentEquals(intArrayOf(0, 2, 4, 6), ThermalGeometryEngine.selectLoopViMViewIndices(7, 4))
        assertEquals(16, ThermalGeometryEngine.selectLoopViMViewIndices(16, 16).size)
        val over16 = ThermalGeometryEngine.selectLoopViMViewIndices(20, 16)
        assertEquals(16, over16.size)
        assertEquals(0, over16.first())
        assertEquals(19, over16.last())
    }

    @Test
    fun preAlignRawThermalToRgb_rectifiesDistortionAndInvert180() {
        val rawTempC = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { idx ->
            val x = idx % ThermalGeometryEngine.RAW_W
            20.0f + (x.toFloat() / (ThermalGeometryEngine.RAW_W - 1).toFloat()) * 20.0f
        }

        val normal = ThermalGeometryEngine.preAlignRawThermalToRgb(rawTempC, invert180 = false)
        val inverted = ThermalGeometryEngine.preAlignRawThermalToRgb(rawTempC, invert180 = true)

        val expectedPix = ThermalGeometryEngine.MOGE_OUT_W * ThermalGeometryEngine.MOGE_OUT_H
        assertEquals(ThermalGeometryEngine.MOGE_OUT_W, normal.width)
        assertEquals(ThermalGeometryEngine.MOGE_OUT_H, normal.height)
        assertEquals(expectedPix, normal.rectTempC.size)
        assertEquals(expectedPix, normal.rectValidMask.size)
        assertEquals(expectedPix * 3, normal.rectRgbU8.size)
        assertEquals(ThermalGeometryEngine.RAW_PIXELS, normal.rawTempC.size)

        assertEquals(expectedPix, inverted.rectTempC.size)
        assertEquals(expectedPix, inverted.rectValidMask.size)
        assertEquals(expectedPix * 3, inverted.rectRgbU8.size)
        assertContentEquals(normal.rectValidMask, inverted.rectValidMask)

        val centerIdx = 240 * ThermalGeometryEngine.MOGE_OUT_W + 320
        assertEquals(1, normal.rectValidMask[centerIdx].toInt())
        assertTrue(normal.rectTempC[centerIdx].isFinite())
        assertTrue(normal.rectTempC[centerIdx] in 20.0f..40.0f)
        assertEquals(1, inverted.rectValidMask[centerIdx].toInt())
        assertTrue(inverted.rectTempC[centerIdx].isFinite())

        val validCount = normal.rectValidMask.count { it.toInt() != 0 }
        val coveragePct = (validCount.toDouble() / expectedPix.toDouble()) * 100.0
        assertTrue(coveragePct in 40.0..85.0, "Expected realistic HT-203U rectified coverage, got $coveragePct%")

        // Verify outer corner (outside thermal FOV) remains invalid / cool-gray
        assertEquals(0, normal.rectValidMask[0].toInt())
        assertFalse(normal.rectTempC[0].isFinite())
        val cg = ThermalGeometryEngine.COOL_GRAY_RGB
        assertEquals(cg[0], normal.rectRgbU8[0])
        assertEquals(cg[1], normal.rectRgbU8[1])
        assertEquals(cg[2], normal.rectRgbU8[2])

        // Verify invert180 reverses the left-to-right temperature gradient cleanly
        val leftIdx = 240 * ThermalGeometryEngine.MOGE_OUT_W + 200
        val rightIdx = 240 * ThermalGeometryEngine.MOGE_OUT_W + 440
        assertEquals(1, normal.rectValidMask[leftIdx].toInt())
        assertEquals(1, normal.rectValidMask[rightIdx].toInt())
        assertTrue(
            normal.rectTempC[rightIdx] > normal.rectTempC[leftIdx] + 8.0f,
            "Normal orientation should increase left-to-right: L=${normal.rectTempC[leftIdx]}, R=${normal.rectTempC[rightIdx]}",
        )
        assertTrue(
            inverted.rectTempC[leftIdx] > inverted.rectTempC[rightIdx] + 8.0f,
            "invert180=true should reverse gradient right-to-left: L=${inverted.rectTempC[leftIdx]}, R=${inverted.rectTempC[rightIdx]}",
        )

        for (p in 0 until expectedPix) {
            if (normal.rectValidMask[p].toInt() != 0) {
                assertEquals(60.0f, normal.rectTempC[p] + inverted.rectTempC[p], 1e-2f)
            }
        }
    }

    @Test
    fun optimizeF3JointBaseline_recoversBaselineAndBlocksWallGhosting() {
        val h = ThermalGeometryEngine.MOGE_OUT_H
        val w = ThermalGeometryEngine.MOGE_OUT_W
        val nPix = h * w
        val calib = ThermalGeometryEngine.RgbCalibration()
        val f2 = ThermalGeometryEngine.DepthF2Calibration()

        // Close foreground rectangle (Z = 0.45 m, 40 C) in front of background wall (Z = 1.50 m, 25 C)
        val fgX0 = 312
        val fgX1 = 468
        val fgY0 = 160
        val fgY1 = 320
        val zFg = 0.45
        val zBg = 1.50

        val ptsCv = FloatArray(nPix * 3)
        val mask = FloatArray(nPix) { 1.0f }
        val rgbU8 = ByteArray(nPix * 3)
        for (y in 0 until h) {
            val ry0 = (y - calib.cy) / calib.fx
            for (x in 0 until w) {
                val idx = y * w + x
                val isFg = x in fgX0..fgX1 && y in fgY0..fgY1
                val z = if (isFg) zFg else zBg
                val rx0 = (x - calib.cx) / calib.fx
                ptsCv[3 * idx] = (rx0 * z).toFloat()
                ptsCv[3 * idx + 1] = (ry0 * z).toFloat()
                ptsCv[3 * idx + 2] = z.toFloat()
                if (isFg) {
                    rgbU8[3 * idx] = 240.toByte()
                    rgbU8[3 * idx + 1] = 240.toByte()
                    rgbU8[3 * idx + 2] = 240.toByte()
                } else {
                    rgbU8[3 * idx] = 40.toByte()
                    rgbU8[3 * idx + 1] = 60.toByte()
                    rgbU8[3 * idx + 2] = 80.toByte()
                }
            }
        }
        val view = ThermalGeometryEngine.safeUnprojectMoGeGltf(
            ptsCv, null, mask, 1.0f, rgbU8, h, w, alreadyMetric = true,
        )

        // Render ground-truth 256x192 raw thermal at true baseline tx = -0.18 m, tz = 0.0
        val rawTempC = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { 25.0f }
        val p9True = f2.params9.copyOf()
        p9True[6] = -0.18
        p9True[8] = 0.0
        val rTrue = ThermalGeometryEngine.eulerRotMat(p9True[3], p9True[4], p9True[5])
        val subSteps = 480
        for (iy in 0..subSteps) {
            val y = fgY0 + (fgY1 - fgY0) * (iy.toDouble() / subSteps)
            val ry0 = (y - calib.cy) / calib.fx
            for (ix in 0..subSteps) {
                val x = fgX0 + (fgX1 - fgX0) * (ix.toDouble() / subSteps)
                val rx0 = (x - calib.cx) / calib.fx
                val sc = 1.0 / (1.0 + calib.k1 * (rx0 * rx0 + ry0 * ry0))
                val px = rx0 * sc * zFg
                val py = ry0 * sc * zFg
                val pz = zFg
                val ptz = rTrue[2][0] * px + rTrue[2][1] * py + rTrue[2][2] * pz + p9True[8]
                if (ptz <= 0.08) continue
                val ptx = rTrue[0][0] * px + rTrue[0][1] * py + rTrue[0][2] * pz + p9True[6]
                val pty = rTrue[1][0] * px + rTrue[1][1] * py + rTrue[1][2] * pz + p9True[7]
                val proj = ThermalGeometryEngine.projectThermalBrownConrady(
                    ptx / ptz, pty / ptz, p9True[0], p9True[1], p9True[2], f2.dist4,
                )
                if (proj.inR &&
                    proj.u >= 0.0 && proj.u <= ThermalGeometryEngine.RAW_W - 1.0 &&
                    proj.v >= 0.0 && proj.v <= ThermalGeometryEngine.RAW_H - 1.0
                ) {
                    val ui = proj.u.roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_W - 1)
                    val vi = proj.v.roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_H - 1)
                    rawTempC[vi * ThermalGeometryEngine.RAW_W + ui] = 40.0f
                }
            }
        }

        val sv = ThermalGeometryEngine.projectSingleViewThermal(view, rawTempC, stride = 2, enableF3 = true)
        assertTrue(sv.mesh.usedPerViewP9.isNotEmpty(), "Expected per-view F3 parameters")
        val recoveredP9 = sv.mesh.usedPerViewP9[0]
        assertTrue(
            recoveredP9[6] < -0.14,
            "Expected F3 baseline tx < -0.14 m (true -0.18 m), got ${recoveredP9[6]}",
        )
        assertTrue(
            abs(recoveredP9[8]) < 0.02,
            "Expected F3 baseline tz near 0.0 m, got ${recoveredP9[8]}",
        )

        // Foreground vertices (glZ > -0.6 m) receive hot > 36 C thermal readings
        val nVerts = sv.mesh.positions.size / 3
        var fgTotal = 0
        var fgHot = 0
        var fgInteriorTotal = 0
        var bgLeftTotal = 0
        var bgLeftOccluded = 0
        var bgLeftGhostCount = 0
        for (v in 0 until nVerts) {
            val gx = sv.mesh.positions[3 * v]
            val gy = sv.mesh.positions[3 * v + 1]
            val gz = sv.mesh.positions[3 * v + 2]
            val t = sv.mesh.tempC[v]
            if (gz > -0.6f) {
                fgTotal++
                if (t.isFinite() && t > 36.0f) fgHot++
                if (gx in 0.005f..0.118f && gy in -0.058f..0.058f) {
                    fgInteriorTotal++
                    assertTrue(
                        t.isFinite() && t > 36.0f,
                        "Expected interior foreground vertex ($gx, $gy, $gz) > 36 C, got $t",
                    )
                }
            } else if (gz < -1.0f && gx < -0.025f) {
                bgLeftTotal++
                if (!t.isFinite()) bgLeftOccluded++
                if (t.isFinite() && t > 35.0f) bgLeftGhostCount++
            }
        }
        assertTrue(fgTotal > 1000 && fgInteriorTotal > 500, "Expected dense foreground mesh vertices")
        assertTrue(fgHot * 100 >= fgTotal * 95, "Expected >=95% foreground vertices > 36 C ($fgHot/$fgTotal)")
        assertTrue(bgLeftTotal > 1000 && bgLeftOccluded > 500, "Expected occluded wall vertices left of foreground")
        assertEquals(0, bgLeftGhostCount, "Expected zero false >35 C ghosting on left background wall vertices")

        // Also check 2D fused RGB image has zero false hot (>35 C Ironbow) ghosting on left background wall
        var bg2dHotGhost = 0
        for (y in 0 until h) {
            for (x in 0 until fgX0) {
                val p = y * w + x
                val rU8 = sv.fused2DRgbU8[3 * p].toInt() and 0xFF
                if (rU8 > 150) bg2dHotGhost++
            }
        }
        assertEquals(0, bg2dHotGhost, "Expected zero false >35 C Ironbow ghosting in fused2DRgbU8 left of foreground")
    }

    @Test
    fun thermalAlignmentTxt_roundTripPendingAndStage2F3() {
        val baseCalib = ThermalGeometryEngine.DepthF2Calibration()
        val pendingStage1 = ThermalAlignmentTxt.Stage1Alignment2D(
            rx = -0.0021,
            ry = -0.0185,
            rz = -0.0142,
            duPx = 2.25,
            dvPx = -1.50,
            edgeScore2d = 0.614,
            coveragePct = 56.58,
            tMinC = 21.3,
            tP02C = 22.0,
            tP98C = 39.2,
            tMaxC = 41.8,
            accepted = true,
        )
        val recPending = ThermalAlignmentTxt.FrameAlignmentRecord(
            frameStem = "00000003",
            rgbFileName = "00000003.jpg",
            rawFileName = "00000003_thermal.raw",
            matFileName = "00000003.mat",
            syncSkewMs = 14L,
            imuDeltaDeg = 4.25,
            rgbSharpness = 148.75,
            thermalInvert180 = true,
            keyframeScore = 0.812,
            stage1 = pendingStage1,
            stage2F3 = null,
        )

        val txtPending = ThermalAlignmentTxt.serializeFrameAlignmentTxt(recPending, baseCalib = baseCalib)
        assertTrue(txtPending.startsWith("# visloc-moge-thermal-align v1"))
        assertTrue(txtPending.contains("stage2_3d_f3=pending"))
        val parsedPending = ThermalAlignmentTxt.parseFrameAlignmentTxt(txtPending)
        assertNotNull(parsedPending)
        assertEquals(recPending.frameStem, parsedPending.frameStem)
        assertEquals(recPending.rgbFileName, parsedPending.rgbFileName)
        assertEquals(recPending.rawFileName, parsedPending.rawFileName)
        assertEquals(recPending.matFileName, parsedPending.matFileName)
        assertEquals(recPending.syncSkewMs, parsedPending.syncSkewMs)
        assertEquals(recPending.imuDeltaDeg, parsedPending.imuDeltaDeg, 1e-5)
        assertEquals(recPending.rgbSharpness, parsedPending.rgbSharpness, 1e-5)
        assertEquals(recPending.thermalInvert180, parsedPending.thermalInvert180)
        assertEquals(recPending.keyframeScore, parsedPending.keyframeScore, 1e-5)
        assertEquals(pendingStage1.duPx, parsedPending.stage1.duPx, 1e-5)
        assertEquals(pendingStage1.dvPx, parsedPending.stage1.dvPx, 1e-5)
        assertEquals(pendingStage1.ry, parsedPending.stage1.ry, 1e-5)
        assertEquals(pendingStage1.accepted, parsedPending.stage1.accepted)
        assertNull(parsedPending.stage2F3)

        // Stage-1 warm-start populates cx/cy offsets and rotation when Stage-2 F3 is pending
        val warmFromStage1 = ThermalAlignmentTxt.buildWarmStartParams9(baseCalib, parsedPending)
        assertEquals(baseCalib.params9[1] + 2.25, warmFromStage1[1], 1e-5)
        assertEquals(baseCalib.params9[2] - 1.50, warmFromStage1[2], 1e-5)
        assertEquals(pendingStage1.rx, warmFromStage1[3], 1e-5)
        assertEquals(pendingStage1.ry, warmFromStage1[4], 1e-5)
        assertEquals(pendingStage1.rz, warmFromStage1[5], 1e-5)

        // Stage-2 F3 populated round-trip + nullable files/skew
        val f3Params = doubleArrayOf(
            baseCalib.params9[0],
            baseCalib.params9[1] + 2.25,
            baseCalib.params9[2] - 1.50,
            -0.003, -0.021, -0.012,
            -0.18, 0.008, 0.0,
        )
        val recF3 = recPending.copy(
            rawFileName = null,
            matFileName = null,
            syncSkewMs = null,
            stage2F3 = ThermalAlignmentTxt.Stage2Alignment3DF3(
                params9 = f3Params,
                f3Score = 0.742,
                accepted = true,
                coveragePct = 58.32,
            ),
        )
        val txtF3 = ThermalAlignmentTxt.serializeFrameAlignmentTxt(recF3, baseCalib = baseCalib)
        assertFalse(txtF3.contains("stage2_3d_f3=pending"))
        val parsedF3 = ThermalAlignmentTxt.parseFrameAlignmentTxt(txtF3)
        assertNotNull(parsedF3)
        assertNull(parsedF3.rawFileName)
        assertNull(parsedF3.matFileName)
        assertNull(parsedF3.syncSkewMs)
        val s2 = parsedF3.stage2F3
        assertNotNull(s2)
        assertEquals(0.742, s2.f3Score, 1e-5)
        assertEquals(58.32, s2.coveragePct, 1e-5)
        assertTrue(s2.accepted)
        for (i in 0 until 9) {
            assertEquals(f3Params[i], s2.params9[i], 1e-5)
        }
        val warmFromF3 = ThermalAlignmentTxt.buildWarmStartParams9(baseCalib, parsedF3)
        assertEquals(-0.18, warmFromF3[6], 1e-5)

        // Summary TSV serialization & parsing
        val summaryTxt = ThermalAlignmentTxt.serializeAlignmentSummaryTxt(
            listOf(recPending, recF3.copy(frameStem = "00000004", keyframeScore = 0.92)),
            intArrayOf(1),
        )
        val rows = ThermalAlignmentTxt.parseAlignmentSummaryTxt(summaryTxt)
        assertEquals(2, rows.size)
        assertEquals(1, rows[0].rank)
        assertEquals("00000004", rows[0].frameStem)
        assertTrue(rows[0].isRecommendedKf)
        assertEquals(0.742, rows[0].f3Score!!, 1e-5)
        assertFalse(rows[1].isRecommendedKf)
        assertNull(rows[1].f3Score)

        assertNull(ThermalAlignmentTxt.parseFrameAlignmentTxt("invalid content"))
    }

    @Test
    fun computeRgbSharpness_and_computeImuRotationDeltaDeg_behaveAccurately() {
        val w = 64
        val h = 64
        val flatRgb = ByteArray(w * h * 3) { 120.toByte() }
        val smoothRgb = ByteArray(w * h * 3)
        val sharpRgb = ByteArray(w * h * 3)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val i = y * w + x
                val smoothVal = (60 + (x * 120) / (w - 1)).toByte()
                smoothRgb[3 * i] = smoothVal; smoothRgb[3 * i + 1] = smoothVal; smoothRgb[3 * i + 2] = smoothVal
                val checkVal = if (((x / 4) + (y / 4)) % 2 == 0) 240.toByte() else 20.toByte()
                sharpRgb[3 * i] = checkVal; sharpRgb[3 * i + 1] = checkVal; sharpRgb[3 * i + 2] = checkVal
            }
        }
        val flatScore = ThermalAlignmentTxt.computeRgbSharpness(flatRgb, h, w, stride = 1)
        val smoothScore = ThermalAlignmentTxt.computeRgbSharpness(smoothRgb, h, w, stride = 1)
        val sharpScore = ThermalAlignmentTxt.computeRgbSharpness(sharpRgb, h, w, stride = 1)
        assertEquals(0.0, flatScore, 1e-9)
        assertTrue(smoothScore < 5.0, "Smooth gradient should have low Laplacian variance, got $smoothScore")
        assertTrue(sharpScore > 1000.0, "High-contrast checkerboard should have high sharpness, got $sharpScore")

        val eye = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
        assertEquals(0.0, ThermalAlignmentTxt.computeImuRotationDeltaDeg(eye, eye), 1e-4)
        assertEquals(0.0, ThermalAlignmentTxt.computeImuRotationDeltaDeg(null, eye), 1e-6)

        val rot25 = ThermalGeometryEngine.eulerRotMat(0.0, 25.0 * PI / 180.0, 0.0)
        val rot25Flat = floatArrayOf(
            rot25[0][0].toFloat(), rot25[0][1].toFloat(), rot25[0][2].toFloat(),
            rot25[1][0].toFloat(), rot25[1][1].toFloat(), rot25[1][2].toFloat(),
            rot25[2][0].toFloat(), rot25[2][1].toFloat(), rot25[2][2].toFloat(),
        )
        assertEquals(25.0, ThermalAlignmentTxt.computeImuRotationDeltaDeg(eye, rot25Flat), 1e-2)
    }

    @Test
    fun estimateStage1Alignment2D_recoversSyntheticShift() {
        val h = ThermalGeometryEngine.MOGE_OUT_H
        val w = ThermalGeometryEngine.MOGE_OUT_W
        val calib = ThermalGeometryEngine.RgbCalibration()
        val f2 = ThermalGeometryEngine.DepthF2Calibration()

        val rgbU8 = ByteArray(h * w * 3)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val i = y * w + x
                val hotBlock = (x in 210..350 && y in 150..290) || (x in 310..430 && y in 210..330)
                val v = if (hotBlock) 240.toByte() else 35.toByte()
                rgbU8[3 * i] = v; rgbU8[3 * i + 1] = v; rgbU8[3 * i + 2] = v
            }
        }

        // Shift ground-truth thermal alignment by dRx = -0.030 rad (~-1.72 deg), dRy = +0.042 rad (~+2.41 deg)
        val trueRx = f2.params9[3] - 0.030
        val trueRy = f2.params9[4] + 0.042
        val trueRz = f2.params9[5]
        val rTrue = ThermalGeometryEngine.eulerRotMat(trueRx, trueRy, trueRz)

        val rawTempC = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { 23.0f }
        val subSteps = 320
        for (iy in 0..subSteps) {
            val y = 140.0 + 200.0 * (iy.toDouble() / subSteps)
            val ry0 = (y - calib.cy) / calib.fx
            for (ix in 0..subSteps) {
                val x = 200.0 + 240.0 * (ix.toDouble() / subSteps)
                val inHot = (x in 210.0..350.0 && y in 150.0..290.0) || (x in 310.0..430.0 && y in 210.0..330.0)
                if (!inHot) continue
                val rx0 = (x - calib.cx) / calib.fx
                val sc = 1.0 / (1.0 + calib.k1 * (rx0 * rx0 + ry0 * ry0))
                val px = rx0 * sc
                val py = ry0 * sc
                val ptz = rTrue[2][0] * px + rTrue[2][1] * py + rTrue[2][2]
                if (ptz <= 0.08) continue
                val ptx = rTrue[0][0] * px + rTrue[0][1] * py + rTrue[0][2]
                val pty = rTrue[1][0] * px + rTrue[1][1] * py + rTrue[1][2]
                val proj = ThermalGeometryEngine.projectThermalBrownConrady(
                    ptx / ptz, pty / ptz, f2.params9[0], f2.params9[1], f2.params9[2], f2.dist4,
                )
                if (proj.inR && proj.u in 0.0..(ThermalGeometryEngine.RAW_W - 1.0) &&
                    proj.v in 0.0..(ThermalGeometryEngine.RAW_H - 1.0)
                ) {
                    val ui = proj.u.roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_W - 1)
                    val vi = proj.v.roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_H - 1)
                    rawTempC[vi * ThermalGeometryEngine.RAW_W + ui] = 39.0f
                }
            }
        }

        val st1 = ThermalAlignmentTxt.estimateStage1Alignment2D(
            rgbU8 = rgbU8,
            rawTempC = rawTempC,
            h = h,
            w = w,
            rgbCalib = calib,
            baseCalib = f2,
            invert180 = false,
            stride = 4,
        )
        assertTrue(st1.accepted, "Expected Stage-1 2D edge alignment to accept synthetic shift")
        assertTrue(st1.edgeScore2d > 0.55, "Expected strong Stage-1 cosine similarity, got ${st1.edgeScore2d}")
        assertTrue(st1.coveragePct in 40.0..85.0, "Expected realistic coveragePct, got ${st1.coveragePct}")

        // Verify center ray projection using recovered (rx, ry, rz, duPx, dvPx) matches ground truth within < 1.5 px
        val baseProj = ThermalGeometryEngine.projectThermalBrownConrady(
            ThermalGeometryEngine.eulerRotMat(f2.params9[3], f2.params9[4], f2.params9[5]).let { it[0][2] / it[2][2] },
            ThermalGeometryEngine.eulerRotMat(f2.params9[3], f2.params9[4], f2.params9[5]).let { it[1][2] / it[2][2] },
            f2.params9[0], f2.params9[1], f2.params9[2], f2.dist4,
        )
        val trueProj = ThermalGeometryEngine.projectThermalBrownConrady(
            rTrue[0][2] / rTrue[2][2], rTrue[1][2] / rTrue[2][2],
            f2.params9[0], f2.params9[1], f2.params9[2], f2.dist4,
        )
        val rEst = ThermalGeometryEngine.eulerRotMat(st1.rx, st1.ry, st1.rz)
        val estProj = ThermalGeometryEngine.projectThermalBrownConrady(
            rEst[0][2] / rEst[2][2], rEst[1][2] / rEst[2][2],
            f2.params9[0], f2.params9[1] + st1.duPx, f2.params9[2] + st1.dvPx, f2.dist4,
        )
        val baseErrPx = hypot(baseProj.u - trueProj.u, baseProj.v - trueProj.v)
        val estErrPx = hypot(estProj.u - trueProj.u, estProj.v - trueProj.v)
        assertTrue(baseErrPx > 10.0, "Baseline shift should exceed 10 px, was $baseErrPx")
        assertTrue(estErrPx < 1.5, "Recovered Stage-1 alignment should reduce center projection error < 1.5 px, got $estErrPx")
    }

    @Test
    fun selectSmartKeyframeIndices_rejectsBlurredAndHighSkewFrames() {
        val st1 = ThermalAlignmentTxt.Stage1Alignment2D(0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 56.0, 20.0, 21.0, 35.0, 38.0, false)
        val records = (0 until 12).map { idx ->
            val sharp = if (idx == 1) 1.0 else 120.0
            val skew = if (idx == 5) 300L else 12L
            val edge = if (idx == 1 || idx == 5) 0.1 else 0.65
            val kfScore = ThermalAlignmentTxt.computeKeyframeScore(sharp, 120.0, edge, skew, hasRaw = true)
            ThermalAlignmentTxt.FrameAlignmentRecord(
                frameStem = "f_$idx",
                rgbFileName = "f_$idx.jpg",
                rawFileName = "f_${idx}_thermal.raw",
                matFileName = "f_$idx.mat",
                syncSkewMs = skew,
                imuDeltaDeg = 5.0,
                rgbSharpness = sharp,
                thermalInvert180 = false,
                keyframeScore = kfScore,
                stage1 = st1,
            )
        }
        val selected = ThermalAlignmentTxt.selectSmartKeyframeIndices(records, targetViews = 4, minImuStepDeg = 3.0)
        assertEquals(4, selected.size)
        for (k in 0 until selected.size - 1) {
            assertTrue(selected[k] < selected[k + 1], "Selected indices must be strictly ascending")
        }
        assertFalse(selected.contains(1), "Motion-blurred frame 1 must be rejected")
        assertFalse(selected.contains(5), "High-skew frame 5 must be rejected")
        assertTrue(selected.first() <= 2 && selected.last() >= 9, "Keyframes must span sweep evenly")
    }

    @Test
    fun buildSlidingWindowChunks_producesOverlappingWindows() {
        val kf10 = intArrayOf(0, 2, 4, 6, 8, 10, 12, 14, 16, 18)
        val chunks10 = ThermalAlignmentTxt.buildSlidingWindowChunks(kf10, windowSize = 4, overlap = 2)
        assertEquals(4, chunks10.size)
        assertContentEquals(intArrayOf(0, 2, 4, 6), chunks10[0])
        assertContentEquals(intArrayOf(4, 6, 8, 10), chunks10[1])
        assertContentEquals(intArrayOf(8, 10, 12, 14), chunks10[2])
        assertContentEquals(intArrayOf(12, 14, 16, 18), chunks10[3])

        val kf7 = intArrayOf(0, 1, 2, 3, 4, 5, 6)
        val chunks7 = ThermalAlignmentTxt.buildSlidingWindowChunks(kf7, windowSize = 4, overlap = 2)
        assertEquals(3, chunks7.size)
        assertContentEquals(intArrayOf(0, 1, 2, 3), chunks7[0])
        assertContentEquals(intArrayOf(2, 3, 4, 5), chunks7[1])
        assertContentEquals(intArrayOf(3, 4, 5, 6), chunks7[2])

        val kf3 = intArrayOf(1, 3, 5)
        val chunks3 = ThermalAlignmentTxt.buildSlidingWindowChunks(kf3, windowSize = 4, overlap = 2)
        assertEquals(1, chunks3.size)
        assertContentEquals(intArrayOf(1, 3, 5), chunks3[0])
    }

    @Test
    fun stitchSlidingWindowPoses_recoversKnownSim3Below1e3Error() {
        val keyframeIndices = intArrayOf(0, 1, 2, 3, 4, 5, 6, 7)
        val chunks = ThermalAlignmentTxt.buildSlidingWindowChunks(keyframeIndices, windowSize = 4, overlap = 2)
        assertEquals(3, chunks.size)

        val nPts = 24 * 18
        fun makeGlobalView(kfIdx: Int): ThermalGeometryEngine.LoopViMPoseView {
            val pts = FloatArray(nPts * 3)
            val conf = FloatArray(nPts) { p -> if (p % 13 == 0) 0.05f else 5.0f }
            val depth = FloatArray(nPts)
            for (p in 0 until nPts) {
                val gx = ((p % 24) - 11.5) * 0.25 + kfIdx * 0.15
                val gy = ((p / 24) - 8.5) * 0.25
                val gz = -2.2 - 0.35 * sin(p * 0.3 + kfIdx)
                pts[3 * p] = gx.toFloat()
                pts[3 * p + 1] = gy.toFloat()
                pts[3 * p + 2] = gz.toFloat()
                depth[p] = abs(gz).toFloat()
            }
            return ThermalGeometryEngine.LoopViMPoseView(depth, conf, FloatArray(9), pts)
        }

        val globalViews = List(8) { makeGlobalView(it) }

        // Transform global -> local so local * sim(scale, R, t) == global
        fun invertSim3ToLocal(
            globalView: ThermalGeometryEngine.LoopViMPoseView,
            scale: Double,
            r: Array<DoubleArray>,
            t: DoubleArray,
            corruptLowConf: Boolean,
        ): ThermalGeometryEngine.LoopViMPoseView {
            val rt = ThermalGeometryEngine.transpose3(r)
            val localPts = FloatArray(globalView.worldPtsGl.size)
            for (p in 0 until nPts) {
                val dx = globalView.worldPtsGl[3 * p] - t[0]
                val dy = globalView.worldPtsGl[3 * p + 1] - t[1]
                val dz = globalView.worldPtsGl[3 * p + 2] - t[2]
                var lx = (rt[0][0] * dx + rt[0][1] * dy + rt[0][2] * dz) / scale
                var ly = (rt[1][0] * dx + rt[1][1] * dy + rt[1][2] * dz) / scale
                var lz = (rt[2][0] * dx + rt[2][1] * dy + rt[2][2] * dz) / scale
                if (corruptLowConf && globalView.conf[p] < 0.2f) {
                    lx += 8.0; ly -= 6.0; lz += 5.0
                }
                localPts[3 * p] = lx.toFloat()
                localPts[3 * p + 1] = ly.toFloat()
                localPts[3 * p + 2] = lz.toFloat()
            }
            val localDepth = FloatArray(nPts) { p -> (globalView.depth[p] / scale).toFloat() }
            return ThermalGeometryEngine.LoopViMPoseView(localDepth, globalView.conf.copyOf(), FloatArray(9), localPts)
        }

        val scale1 = 1.35
        val r1 = ThermalGeometryEngine.eulerRotMat(0.18, -0.32, 0.12)
        val t1 = doubleArrayOf(0.85, -0.45, 1.15)

        val scale2 = 0.72
        val r2 = ThermalGeometryEngine.eulerRotMat(-0.15, 0.25, -0.10)
        val t2 = doubleArrayOf(-0.60, 0.35, 0.90)

        val win0 = chunks[0].map { globalViews[it] }
        val win1 = chunks[1].map { invertSim3ToLocal(globalViews[it], scale1, r1, t1, corruptLowConf = true) }
        val win2 = chunks[2].map { invertSim3ToLocal(globalViews[it], scale2, r2, t2, corruptLowConf = true) }

        val stitched = ThermalAlignmentTxt.stitchSlidingWindowPoses(
            windowChunks = chunks,
            windowOutputs = listOf(win0, win1, win2),
            sampleStride = 2,
        )
        assertEquals(8, stitched.size)
        for (kfIdx in 0 until 8) {
            val got = stitched[kfIdx]
            assertNotNull(got, "Missing stitched keyframe $kfIdx")
            val ref = globalViews[kfIdx]
            for (p in 0 until nPts) {
                if (ref.conf[p] < 1.0f) continue
                assertEquals(ref.worldPtsGl[3 * p], got.worldPtsGl[3 * p], 1e-3f)
                assertEquals(ref.worldPtsGl[3 * p + 1], got.worldPtsGl[3 * p + 1], 1e-3f)
                assertEquals(ref.worldPtsGl[3 * p + 2], got.worldPtsGl[3 * p + 2], 1e-3f)
            }
        }
    }

    @Test
    fun optimizeF3PerViewRot_warmStartRefinesAroundSeedAndRecordsScore() {
        val h = ThermalGeometryEngine.MOGE_OUT_H
        val w = ThermalGeometryEngine.MOGE_OUT_W
        val nPix = h * w
        val calib = ThermalGeometryEngine.RgbCalibration()
        val f2 = ThermalGeometryEngine.DepthF2Calibration()

        val fgX0 = 312; val fgX1 = 468; val fgY0 = 160; val fgY1 = 320
        val zFg = 0.45; val zBg = 1.50
        val ptsCv = FloatArray(nPix * 3)
        val mask = FloatArray(nPix) { 1.0f }
        val rgbU8 = ByteArray(nPix * 3)
        for (y in 0 until h) {
            val ry0 = (y - calib.cy) / calib.fx
            for (x in 0 until w) {
                val idx = y * w + x
                val isFg = x in fgX0..fgX1 && y in fgY0..fgY1
                val z = if (isFg) zFg else zBg
                val rx0 = (x - calib.cx) / calib.fx
                ptsCv[3 * idx] = (rx0 * z).toFloat()
                ptsCv[3 * idx + 1] = (ry0 * z).toFloat()
                ptsCv[3 * idx + 2] = z.toFloat()
                val vByte = if (isFg) 240.toByte() else 50.toByte()
                rgbU8[3 * idx] = vByte; rgbU8[3 * idx + 1] = vByte; rgbU8[3 * idx + 2] = vByte
            }
        }
        val view = ThermalGeometryEngine.safeUnprojectMoGeGltf(ptsCv, null, mask, 1.0f, rgbU8, h, w, alreadyMetric = true)

        val duWarm = 3.0
        val p9True = f2.params9.copyOf()
        p9True[1] = f2.params9[1] + duWarm
        p9True[6] = -0.18
        p9True[8] = 0.0
        val rTrue = ThermalGeometryEngine.eulerRotMat(p9True[3], p9True[4], p9True[5])

        val rawTempC = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { 25.0f }
        val subSteps = 320
        for (iy in 0..subSteps) {
            val y = fgY0 + (fgY1 - fgY0) * (iy.toDouble() / subSteps)
            val ry0 = (y - calib.cy) / calib.fx
            for (ix in 0..subSteps) {
                val x = fgX0 + (fgX1 - fgX0) * (ix.toDouble() / subSteps)
                val rx0 = (x - calib.cx) / calib.fx
                val sc = 1.0 / (1.0 + calib.k1 * (rx0 * rx0 + ry0 * ry0))
                val px = rx0 * sc * zFg; val py = ry0 * sc * zFg; val pz = zFg
                val ptz = rTrue[2][0] * px + rTrue[2][1] * py + rTrue[2][2] * pz + p9True[8]
                if (ptz <= 0.08) continue
                val ptx = rTrue[0][0] * px + rTrue[0][1] * py + rTrue[0][2] * pz + p9True[6]
                val pty = rTrue[1][0] * px + rTrue[1][1] * py + rTrue[1][2] * pz + p9True[7]
                val proj = ThermalGeometryEngine.projectThermalBrownConrady(
                    ptx / ptz, pty / ptz, p9True[0], p9True[1], p9True[2], f2.dist4,
                )
                if (proj.inR && proj.u in 0.0..(ThermalGeometryEngine.RAW_W - 1.0) &&
                    proj.v in 0.0..(ThermalGeometryEngine.RAW_H - 1.0)
                ) {
                    val ui = proj.u.roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_W - 1)
                    val vi = proj.v.roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_H - 1)
                    rawTempC[vi * ThermalGeometryEngine.RAW_W + ui] = 40.0f
                }
            }
        }

        val seedP9 = f2.params9.copyOf()
        seedP9[1] = f2.params9[1] + duWarm
        val cal = ThermalGeometryEngine.calibrateMogePtsToRgbRays(view.ptsGridCv, view.validMask, h, w, calib)
        val f3Res = ThermalGeometryEngine.optimizeF3PerViewRot(
            ptsCalAll = arrayOf(cal.ptsCal),
            validMasks = arrayOf(view.validMask),
            rgbU8All = arrayOf(view.rgbU8),
            rawTempsAll = arrayOf(rawTempC),
            baseP9 = f2.params9,
            dist4 = f2.dist4,
            h = h,
            w = w,
            depthSafeAll = arrayOf(view.depthSafe),
            fMogeAll = doubleArrayOf(cal.fMoge),
            rgbCalib = calib,
            optimizeBaseline = true,
            initialPerViewP9 = arrayOf(seedP9),
        )

        assertEquals(1, f3Res.scores.size)
        assertTrue(f3Res.accepted[0], "Expected warm-started F3 to refine baseline and accept")
        assertTrue(f3Res.scores[0] > 0.35, "Expected high F3 score, got ${f3Res.scores[0]}")
        assertEquals(seedP9[1], f3Res.perViewP9[0][1], 1e-6)
        assertTrue(f3Res.perViewP9[0][6] < -0.14, "Expected recovered baseline tx < -0.14 m, got ${f3Res.perViewP9[0][6]}")
        for (axis in 3..5) {
            assertTrue(
                abs(f3Res.perViewP9[0][axis] - seedP9[axis]) <= 0.035 + 1e-9,
                "Warm-started angular search must stay within ±0.035 rad on axis $axis",
            )
        }

        val identityR = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
        val fusionRes = ThermalGeometryEngine.MultiViewFusionResult(
            viewTransforms = arrayOf(ThermalGeometryEngine.ViewTransform(1.0, identityR, doubleArrayOf(0.0, 0.0, 0.0), null, 18, 24)),
            effCvXforms = arrayOf(ThermalGeometryEngine.EffCvTransform(1.0, identityR, doubleArrayOf(0.0, 0.0, 0.0))),
            registrationOrder = intArrayOf(0),
            globalMetricScale = 1.0,
            yawSpanDeg = 0.0,
            stageAMedianCm = 0.0,
            stageBMedianCm = 0.0,
            stageCMedianCm = 0.0,
        )
        val fused = ThermalGeometryEngine.fuseDualTierThermalMesh(
            unprojViews = listOf(view),
            fusionRes = fusionRes,
            rawTempsAll = listOf(rawTempC),
            meshStride = 4,
            enableF3 = true,
            panoCrop = false,
            rgbCalib = calib,
            baseCalib = f2,
            initialPerViewP9 = arrayOf(seedP9),
        )
        assertNotNull(fused.perViewF3P9)
        val f3Accepted = assertNotNull(fused.perViewF3Accepted)
        val f3Scores = assertNotNull(fused.perViewF3Scores)
        assertTrue(f3Accepted[0])
        assertTrue(f3Scores[0] > 0.35)
    }

    @Test
    fun safeUnprojectMoGeGltf_includeColorFloatsFalse_omitsColsWithIdenticalGeometry() {
        val h = 120
        val w = 160
        val nPix = h * w
        val pts = FloatArray(nPix * 3)
        val mask = FloatArray(nPix) { idx -> if (idx % 97 == 0) 0.0f else 1.0f }
        val rgbU8 = ByteArray(nPix * 3) { idx -> (idx % 251).toByte() }
        val calib = ThermalGeometryEngine.RgbCalibration()
        val fEff = calib.fx * (h.toDouble() / ThermalGeometryEngine.MOGE_OUT_H.toDouble())
        for (y in 0 until h) {
            for (x in 0 until w) {
                val i = y * w + x
                val d = when {
                    x == 0 && y == 0 -> Float.NaN
                    x in 40..80 && y in 30..70 -> 1.1
                    x > 152 -> 18.0
                    else -> 2.8 + 0.25 * sin(x * 0.05) * cos(y * 0.04)
                }.toDouble()
                pts[3 * i] = (((x - w * 0.5) / fEff) * d).toFloat()
                pts[3 * i + 1] = (((y - h * 0.5) / fEff) * d).toFloat()
                pts[3 * i + 2] = d.toFloat()
            }
        }

        val withCols = ThermalGeometryEngine.safeUnprojectMoGeGltf(
            pts, null, mask, 1.0f, rgbU8, h, w, alreadyMetric = false, includeColorFloats = true,
        )
        val noCols = ThermalGeometryEngine.safeUnprojectMoGeGltf(
            pts, null, mask, 1.0f, rgbU8, h, w, alreadyMetric = false, includeColorFloats = false,
        )

        assertTrue(withCols.ptsCamGltf.isNotEmpty())
        assertEquals(withCols.ptsCamGltf.size, withCols.cols.size)
        assertTrue(noCols.cols.isEmpty(), "Expected empty cols array when includeColorFloats=false")
        assertContentEquals(withCols.ptsGridGltf, noCols.ptsGridGltf)
        assertContentEquals(withCols.ptsGridCv, noCols.ptsGridCv)
        assertContentEquals(withCols.ptsCamGltf, noCols.ptsCamGltf)
        assertContentEquals(withCols.uvs, noCols.uvs)
        assertContentEquals(withCols.depthSafe, noCols.depthSafe)
        assertContentEquals(withCols.validMask, noCols.validMask)
        assertEquals(withCols.farCap, noCols.farCap)
        assertEquals(withCols.focal, noCols.focal)
        assertEquals(withCols.shift, noCols.shift)
        assertEquals(withCols.fovXDeg, noCols.fovXDeg)
        assertEquals(withCols.fovYDeg, noCols.fovYDeg)
    }

    @Test
    fun outOfCoreFusion_streamedMatchesPanoramicBitForBit() {
        val h = 120
        val w = 160
        val nPix = h * w
        val calib = ThermalGeometryEngine.RgbCalibration()
        val fEff = calib.fx * (h.toDouble() / ThermalGeometryEngine.MOGE_OUT_H.toDouble())
        val cxEff = w * 0.5
        val cyEff = h * 0.5
        val mask = FloatArray(nPix) { 1.0f }

        val views = List(3) { v ->
            val rgbU8 = ByteArray(nPix * 3) { ((v * 50 + it) % 255).toByte() }
            val pts = FloatArray(nPix * 3)
            val scalePerturb = 1.0 - v * 0.06
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val i = y * w + x
                    val d = (2.8 + 0.25 * sin(x * 0.05 + v * 0.2) * cos(y * 0.04)) * scalePerturb
                    pts[3 * i] = (((x - cxEff) / fEff) * d).toFloat()
                    pts[3 * i + 1] = (((y - cyEff) / fEff) * d).toFloat()
                    pts[3 * i + 2] = d.toFloat()
                }
            }
            ThermalGeometryEngine.safeUnprojectMoGeGltf(
                pts, null, mask, 1.0f, rgbU8, h, w, alreadyMetric = true, includeColorFloats = false,
            )
        }

        val svH = ThermalGeometryEngine.SOLV_H
        val svW = ThermalGeometryEngine.SOLV_W
        val svConf = FloatArray(svH * svW) { idx -> 1.0f + (idx % 7).toFloat() }
        val poses = List(3) { v ->
            val svPts = FloatArray(svH * svW * 3)
            val rot = ThermalGeometryEngine.eulerRotMat(0.0, v * 0.12, 0.0)
            for (y in 0 until svH) {
                val sy = ((y.toDouble() / (svH - 1)) * (h - 1)).roundToInt().coerceIn(0, h - 1)
                for (x in 0 until svW) {
                    val sx = ((x.toDouble() / (svW - 1)) * (w - 1)).roundToInt().coerceIn(0, w - 1)
                    val si = sy * w + sx
                    val di = y * svW + x
                    val px = views[0].ptsGridGltf[3 * si].toDouble()
                    val py = views[0].ptsGridGltf[3 * si + 1].toDouble()
                    val pz = views[0].ptsGridGltf[3 * si + 2].toDouble()
                    svPts[3 * di] = (rot[0][0] * px + rot[0][1] * py + rot[0][2] * pz + v * 0.08).toFloat()
                    svPts[3 * di + 1] = (rot[1][0] * px + rot[1][1] * py + rot[1][2] * pz).toFloat()
                    svPts[3 * di + 2] = (rot[2][0] * px + rot[2][1] * py + rot[2][2] * pz).toFloat()
                }
            }
            ThermalGeometryEngine.LoopViMPoseView(FloatArray(svH * svW) { 2.8f }, svConf, FloatArray(9), svPts)
        }

        val pano = ThermalGeometryEngine.runMultiViewFusionPanoramic(views, poses, sampleStep = 3, cloudStride = 1)
        val streamed = OutOfCoreFusion.runMultiViewFusionStreamed(
            sCount = 3,
            loadSimPair = { idx -> Pair(views[idx], poses[idx]) },
            loadCloudView = { idx -> views[idx] },
            sampleStep = 3,
            cloudStride = 1,
        )

        assertEquals(pano.stageAMedianCm, streamed.stageAMedianCm, 1e-9)
        assertEquals(pano.stageBMedianCm, streamed.stageBMedianCm, 1e-9)
        assertEquals(pano.stageCMedianCm, streamed.stageCMedianCm, 1e-9)
        assertEquals(pano.yawSpanDeg, streamed.yawSpanDeg, 1e-9)
        assertEquals(pano.globalMetricScale, streamed.globalMetricScale, 1e-9)
        assertContentEquals(pano.registrationOrder, streamed.registrationOrder)
        for (i in 0 until 3) {
            assertEquals(pano.viewTransforms[i].sTot, streamed.viewTransforms[i].sTot, 1e-9)
            assertContentEquals(pano.viewTransforms[i].tTot, streamed.viewTransforms[i].tTot)
            for (r in 0 until 3) {
                assertContentEquals(pano.viewTransforms[i].rTot[r], streamed.viewTransforms[i].rTot[r])
            }
            if (pano.viewTransforms[i].smoothD == null) {
                assertNull(streamed.viewTransforms[i].smoothD)
            } else {
                assertContentEquals(pano.viewTransforms[i].smoothD!!, streamed.viewTransforms[i].smoothD!!)
            }
        }
    }

    @Test
    fun outOfCoreFusion_2PassMeshThermalAndSubmeshMatchMonolithic() {
        val h = ThermalGeometryEngine.MOGE_OUT_H
        val w = ThermalGeometryEngine.MOGE_OUT_W
        val nPix = h * w
        val calib = ThermalGeometryEngine.RgbCalibration()
        val f2 = ThermalGeometryEngine.DepthF2Calibration()
        val mask = FloatArray(nPix) { 1.0f }

        val views = List(2) { v ->
            val rgbU8 = ByteArray(nPix * 3)
            val pts = FloatArray(nPix * 3)
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val i = y * w + x
                    val d = 2.4 + 0.12 * sin(x * 0.03 + v * 0.1) * cos(y * 0.03)
                    pts[3 * i] = (((x - calib.cx) / calib.fx) * d).toFloat()
                    pts[3 * i + 1] = (((y - calib.cy) / calib.fx) * d).toFloat()
                    pts[3 * i + 2] = d.toFloat()
                    rgbU8[3 * i] = (50 + (x % 90)).toByte()
                    rgbU8[3 * i + 1] = (110 + (y % 90)).toByte()
                    rgbU8[3 * i + 2] = 175.toByte()
                }
            }
            ThermalGeometryEngine.safeUnprojectMoGeGltf(
                pts, null, mask, 1.0f, rgbU8, h, w, alreadyMetric = true, includeColorFloats = false,
            )
        }

        val svH = ThermalGeometryEngine.SOLV_H
        val svW = ThermalGeometryEngine.SOLV_W
        val svPts = FloatArray(svH * svW * 3)
        val svConf = FloatArray(svH * svW) { 4.0f }
        for (y in 0 until svH) {
            val sy = ((y.toDouble() / (svH - 1)) * (h - 1)).roundToInt().coerceIn(0, h - 1)
            for (x in 0 until svW) {
                val sx = ((x.toDouble() / (svW - 1)) * (w - 1)).roundToInt().coerceIn(0, w - 1)
                val si = sy * w + sx
                val di = y * svW + x
                svPts[3 * di] = views[0].ptsGridGltf[3 * si]
                svPts[3 * di + 1] = views[0].ptsGridGltf[3 * si + 1]
                svPts[3 * di + 2] = views[0].ptsGridGltf[3 * si + 2]
            }
        }
        val poses = List(2) { ThermalGeometryEngine.LoopViMPoseView(FloatArray(svH * svW) { 2.4f }, svConf, FloatArray(9), svPts) }

        val fusionRes = OutOfCoreFusion.runMultiViewFusionStreamed(
            sCount = 2,
            loadSimPair = { idx -> Pair(views[idx], poses[idx]) },
            loadCloudView = { idx -> views[idx] },
        )
        val rawTemps = List(2) { v ->
            FloatArray(ThermalGeometryEngine.RAW_PIXELS) { idx ->
                val x = idx % ThermalGeometryEngine.RAW_W
                val y = idx / ThermalGeometryEngine.RAW_W
                24.0f + (x / 256.0f) * 10.0f + (y / 192.0f) * 4.0f + v * 0.5f
            }
        }

        val monolithic = ThermalGeometryEngine.fuseDualTierThermalMesh(
            unprojViews = views,
            fusionRes = fusionRes,
            rawTempsAll = rawTemps,
            meshStride = 4,
            enableF3 = true,
            panoCrop = false,
            rgbCalib = calib,
            baseCalib = f2,
        )

        // 2-pass out-of-core execution
        val chunks = ArrayList<OutOfCoreFusion.StreamedViewMeshChunk>(2)
        val metas = ArrayList<OutOfCoreFusion.ViewThermalZbufMeta>(2)
        var vOffset = 0
        for (i in 0 until 2) {
            val (chunk, meta) = OutOfCoreFusion.prepareSingleViewMeshAndThermal(
                viewIdx = i,
                view = views[i],
                viewTransform = fusionRes.viewTransforms[i],
                effCvXform = fusionRes.effCvXforms[i],
                rawTempC = rawTemps[i],
                vertOffset = vOffset,
                meshStride = 4,
                enableF3 = true,
                panoCrop = false,
                rgbCalib = calib,
                baseCalib = f2,
                initialP9 = null,
            )
            chunks.add(chunk)
            metas.add(meta)
            vOffset += chunk.positions.size / 3
        }

        val allBlended = ArrayList<FloatArray>(2)
        val allPositions = FloatArray(vOffset * 3)
        val allNormals = FloatArray(vOffset * 3)
        val allTempC = FloatArray(vOffset)
        val allIndices = IntArray(chunks.sumOf { it.indices.size })
        var pOff = 0
        var iOff = 0
        for (i in 0 until 2) {
            val c = chunks[i]
            val (blended, _) = OutOfCoreFusion.blendCrossViewThermalForChunk(
                viewIdx = i,
                positions = c.positions,
                ownTempC = c.ownTempC,
                effCvXforms = fusionRes.effCvXforms,
                zbufMetas = metas,
                rawTempsAll = rawTemps,
                dist4 = f2.dist4,
            )
            allBlended.add(blended)
            c.positions.copyInto(allPositions, pOff * 3)
            c.normals.copyInto(allNormals, pOff * 3)
            blended.copyInto(allTempC, pOff)
            c.indices.copyInto(allIndices, iOff)
            pOff += c.positions.size / 3
            iOff += c.indices.size
        }

        assertEquals(monolithic.positions.size, allPositions.size)
        assertContentEquals(monolithic.indicesRgb, allIndices)
        for (k in allPositions.indices) {
            assertEquals(monolithic.positions[k], allPositions[k], 1e-5f)
            assertEquals(monolithic.normals[k], allNormals[k], 1e-5f)
        }
        for (v in 0 until vOffset) {
            if (monolithic.tempC[v].isFinite()) {
                assertTrue(allTempC[v].isFinite())
                assertEquals(monolithic.tempC[v], allTempC[v], 1e-5f)
            } else {
                assertFalse(allTempC[v].isFinite())
            }
        }

        val thSubPositions = ArrayList<Float>()
        val thSubIndices = ArrayList<Int>()
        var thVertOffset = 0
        for (i in 0 until 2) {
            val c = chunks[i]
            val thColors = ThermalGeometryEngine.applyIronbowWhiteBg(
                allBlended[i], monolithic.stats.tLo, monolithic.stats.tHi,
            )
            val sub = OutOfCoreFusion.extractThermalChunkSubmesh(
                positions = c.positions,
                normals = c.normals,
                colorsThermalU8 = thColors,
                globalIndices = c.indices,
                viewVertOffset = c.vertOffset,
                tempC = allBlended[i],
                thVertOffset = thVertOffset,
            )
            for (x in sub.positions) thSubPositions.add(x)
            for (idx in sub.indices) thSubIndices.add(idx)
            thVertOffset += sub.positions.size / 3
        }
        assertEquals(monolithic.thOnlyIndices.size, thSubIndices.size)
        assertEquals(monolithic.thOnlyPositions.size, thSubPositions.size)

        // Verify GLB prefix, sRGB->linear u16, and PLY header helpers match monolithic outputs
        val glbMono = ThermalGeometryEngine.exportMeshToGlb(
            monolithic.positions, monolithic.colorsFusedU8, monolithic.indicesRgb, monolithic.normals,
            latitude = 26.47, longitude = 73.11,
        )
        val minB = floatArrayOf(Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY)
        val maxB = floatArrayOf(Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY)
        for (v in 0 until vOffset) {
            for (d in 0 until 3) {
                val p = allPositions[3 * v + d]
                if (p < minB[d]) minB[d] = p
                if (p > maxB[d]) maxB[d] = p
            }
        }
        val glbPrefix = ThermalGeometryEngine.buildGlbPrefixBytes(
            vCount = vOffset,
            idxCount = allIndices.size,
            hasNormals = true,
            minB = minB,
            maxB = maxB,
            latitude = 26.47,
            longitude = 73.11,
        )
        assertContentEquals(glbPrefix, glbMono.copyOf(glbPrefix.size))
        assertEquals(0.toShort(), ThermalGeometryEngine.srgbU8ToLinearU16(0.toByte()))
        assertEquals(65535.toShort(), ThermalGeometryEngine.srgbU8ToLinearU16(255.toByte()))

        val plyMono = ThermalGeometryEngine.exportRadiometricPly(
            monolithic.positions, monolithic.colorsThermalU8, monolithic.tempC,
            latitude = 26.47, longitude = 73.11,
        )
        val plyHdr = ThermalGeometryEngine.buildRadiometricPlyHeaderBytes(vOffset, 26.47, 73.11)
        assertContentEquals(plyHdr, plyMono.copyOf(plyHdr.size))
    }

    @Test
    fun outOfCoreFusion_stitchWindowIntoAnchorsAndCompactUnprojectRoundTrip() {
        // 1. Compact UnprojectedView round-trip
        val h = 96
        val w = 128
        val nPix = h * w
        val pts = FloatArray(nPix * 3)
        val mask = FloatArray(nPix) { idx -> if (idx % 31 == 0) 0.0f else 1.0f }
        val rgbU8 = ByteArray(nPix * 3) { (it % 240).toByte() }
        for (y in 0 until h) {
            for (x in 0 until w) {
                val i = y * w + x
                val d = 2.0 + 0.1 * cos(x * 0.04) * sin(y * 0.05)
                pts[3 * i] = (((x - w * 0.5) / 140.0) * d).toFloat()
                pts[3 * i + 1] = (((y - h * 0.5) / 140.0) * d).toFloat()
                pts[3 * i + 2] = d.toFloat()
            }
        }
        val orig = ThermalGeometryEngine.safeUnprojectMoGeGltf(
            pts, null, mask, 1.0f, rgbU8, h, w, alreadyMetric = false, includeColorFloats = false,
        )
        val rebuilt = ThermalGeometryEngine.reconstructUnprojectedViewFromCompact(
            h = orig.h,
            w = orig.w,
            depthSafe = orig.depthSafe,
            validMask = orig.validMask,
            rgbU8 = orig.rgbU8,
            ptsGridCv = orig.ptsGridCv,
            farCap = orig.farCap,
            focal = orig.focal,
            shift = orig.shift,
            fovXDeg = orig.fovXDeg,
            fovYDeg = orig.fovYDeg,
        )
        assertTrue(rebuilt.cols.isEmpty())
        assertContentEquals(orig.ptsGridGltf, rebuilt.ptsGridGltf)
        assertContentEquals(orig.ptsGridCv, rebuilt.ptsGridCv)
        assertContentEquals(orig.ptsCamGltf, rebuilt.ptsCamGltf)
        assertContentEquals(orig.uvs, rebuilt.uvs)
        assertContentEquals(orig.depthSafe, rebuilt.depthSafe)
        assertContentEquals(orig.validMask, rebuilt.validMask)

        // 2. Incremental stitchWindowIntoAnchors matches stitchSlidingWindowPoses
        val keyframeIndices = intArrayOf(0, 1, 2, 3, 4, 5, 6, 7)
        val chunks = ThermalAlignmentTxt.buildSlidingWindowChunks(keyframeIndices, windowSize = 4, overlap = 2)
        val nPts = 20 * 16
        val globalViews = List(8) { kfIdx ->
            val pArr = FloatArray(nPts * 3)
            val conf = FloatArray(nPts) { p -> if (p % 11 == 0) 0.1f else 4.0f }
            val dep = FloatArray(nPts) { 2.5f }
            for (p in 0 until nPts) {
                pArr[3 * p] = (((p % 20) - 9.5) * 0.22 + kfIdx * 0.12).toFloat()
                pArr[3 * p + 1] = (((p / 20) - 7.5) * 0.22).toFloat()
                pArr[3 * p + 2] = (-2.0 - 0.3 * sin(p * 0.25 + kfIdx)).toFloat()
            }
            ThermalGeometryEngine.LoopViMPoseView(dep, conf, FloatArray(9), pArr)
        }
        fun invertSim3(view: ThermalGeometryEngine.LoopViMPoseView, s: Double, r: Array<DoubleArray>, t: DoubleArray): ThermalGeometryEngine.LoopViMPoseView {
            val rt = ThermalGeometryEngine.transpose3(r)
            val lPts = FloatArray(view.worldPtsGl.size)
            for (p in 0 until nPts) {
                val dx = view.worldPtsGl[3 * p] - t[0]
                val dy = view.worldPtsGl[3 * p + 1] - t[1]
                val dz = view.worldPtsGl[3 * p + 2] - t[2]
                lPts[3 * p] = ((rt[0][0] * dx + rt[0][1] * dy + rt[0][2] * dz) / s).toFloat()
                lPts[3 * p + 1] = ((rt[1][0] * dx + rt[1][1] * dy + rt[1][2] * dz) / s).toFloat()
                lPts[3 * p + 2] = ((rt[2][0] * dx + rt[2][1] * dy + rt[2][2] * dz) / s).toFloat()
            }
            return ThermalGeometryEngine.LoopViMPoseView(
                FloatArray(nPts) { p -> (view.depth[p] / s).toFloat() },
                view.conf.copyOf(),
                FloatArray(9),
                lPts,
            )
        }
        val win0 = chunks[0].map { globalViews[it] }
        val win1 = chunks[1].map { invertSim3(globalViews[it], 1.28, ThermalGeometryEngine.eulerRotMat(0.14, -0.22, 0.08), doubleArrayOf(0.5, -0.3, 0.9)) }
        val win2 = chunks[2].map { invertSim3(globalViews[it], 0.80, ThermalGeometryEngine.eulerRotMat(-0.12, 0.19, -0.06), doubleArrayOf(-0.4, 0.25, 0.7)) }
        val winOutputs = listOf(win0, win1, win2)

        val batchStitched = ThermalAlignmentTxt.stitchSlidingWindowPoses(chunks, winOutputs, sampleStride = 2)
        val incAnchors = LinkedHashMap<Int, ThermalGeometryEngine.LoopViMPoseView>()
        for (m in chunks.indices) {
            val newly = OutOfCoreFusion.stitchWindowIntoAnchors(chunks[m], winOutputs[m], incAnchors, sampleStride = 2)
            incAnchors.putAll(newly)
        }

        assertEquals(batchStitched.size, incAnchors.size)
        for (kf in keyframeIndices) {
            val b = assertNotNull(batchStitched[kf])
            val inc = assertNotNull(incAnchors[kf])
            for (k in b.worldPtsGl.indices) {
                assertEquals(b.worldPtsGl[k], inc.worldPtsGl[k], 1e-4f)
            }
        }
    }
}
