package com.example.moge3dscanner.geometry

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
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
}
