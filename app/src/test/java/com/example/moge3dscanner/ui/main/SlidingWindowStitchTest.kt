package com.example.moge3dscanner.ui.main

import com.example.moge3dscanner.geometry.ThermalAlignmentTxt
import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

class SlidingWindowStitchTest {

    @Test
    fun slidingWindowTenKeyframes_sim3ChainStitchesAndFusesWarmStartedMesh() {
        val calib = ThermalGeometryEngine.RgbCalibration()
        val f2 = ThermalGeometryEngine.DepthF2Calibration()

        // 1. Build 14 frame alignment records with 2 degraded frames (blurry / high sync skew)
        //    and 12 sharp, well-synchronized frames spanning a sweep.
        val totalFrames = 14
        val records = (0 until totalFrames).map { i ->
            val degraded = (i == 3 || i == 9)
            val sharp = if (degraded) 6.0 else 180.0 + (i % 3) * 15.0
            val skew = if (i == 9) 210L else 14L
            val stage1 = ThermalAlignmentTxt.Stage1Alignment2D(
                rx = f2.params9[3],
                ry = f2.params9[4],
                rz = f2.params9[5],
                duPx = 1.5,
                dvPx = -1.0,
                edgeScore2d = if (degraded) 0.12 else 0.62,
                coveragePct = 58.0,
                tMinC = 23.0,
                tP02C = 24.0,
                tP98C = 39.0,
                tMaxC = 41.0,
                accepted = !degraded,
            )
            ThermalAlignmentTxt.FrameAlignmentRecord(
                frameStem = String.format("%08d", i),
                rgbFileName = String.format("%08d.jpg", i),
                rawFileName = String.format("%08d_thermal.raw", i),
                matFileName = String.format("%08d.mat", i),
                syncSkewMs = skew,
                imuDeltaDeg = if (i == 0) 0.0 else 4.5,
                rgbSharpness = sharp,
                thermalInvert180 = false,
                keyframeScore = ThermalAlignmentTxt.computeKeyframeScore(
                    rgbSharpness = sharp,
                    medianSharpness = 180.0,
                    edgeScore2d = stage1.edgeScore2d,
                    syncSkewMs = skew,
                    hasRaw = true,
                ),
                stage1 = stage1,
            )
        }

        // Select 10 smart keyframes (rejecting degraded frames 3 and 9)
        val kfIndices = ThermalAlignmentTxt.selectSmartKeyframeIndices(records, targetViews = 10, minImuStepDeg = 3.0)
        assertEquals(10, kfIndices.size)
        assertTrue("Blurry frame 3 should be rejected", !kfIndices.contains(3))
        assertTrue("High-skew frame 9 should be rejected", !kfIndices.contains(9))

        // Build 4 overlapping sliding-window chunks: [k0..k3], [k2..k5], [k4..k7], [k6..k9]
        val chunks = ThermalAlignmentTxt.buildSlidingWindowChunks(kfIndices, windowSize = 4, overlap = 2)
        assertEquals(4, chunks.size)
        assertTrue(chunks.all { it.size == 4 })
        assertEquals(kfIndices.slice(0..3), chunks[0].toList())
        assertEquals(kfIndices.slice(2..5), chunks[1].toList())
        assertEquals(kfIndices.slice(4..7), chunks[2].toList())
        assertEquals(kfIndices.slice(6..9), chunks[3].toList())

        // 2. Build 10 synthetic UnprojectedViews (480x640) and ground-truth global LoopViMPoseViews (378x504)
        //    looking at a structured foreground target (z = 0.85m, 40C) in front of a textured wall (z = 1.90m, 24C).
        val h = ThermalGeometryEngine.MOGE_OUT_H
        val w = ThermalGeometryEngine.MOGE_OUT_W
        val nPix = h * w
        val svH = ThermalGeometryEngine.SOLV_H
        val svW = ThermalGeometryEngine.SOLV_W
        val svN = svH * svW

        fun worldPointAtCamPixel(x: Int, y: Int, viewIdx: Int): Triple<Double, Double, Double> {
            // Subtle non-planar 3D surface in world coordinates with view-dependent horizontal parallax
            val shiftPx = (viewIdx - 4.5) * 8.0
            val xRef = x + shiftPx
            val isFg = xRef in 220.0..380.0 && y in 140..340
            val zCv = if (isFg) 0.90 else 1.85 + 0.12 * sin(xRef * 0.02)
            val rx0 = (x - calib.cx) / calib.fx
            val ry0 = (y - calib.cy) / calib.fx
            return Triple(rx0 * zCv, ry0 * zCv, zCv)
        }

        val unprojViews = ArrayList<ThermalGeometryEngine.UnprojectedView>(10)
        val globalPoses = HashMap<Int, ThermalGeometryEngine.LoopViMPoseView>(10)
        val rawTempsAll = ArrayList<FloatArray>(10)

        for (kPos in 0 until 10) {
            val kfIdx = kfIndices[kPos]
            val yawDeg = (kPos - 4.5) * 3.5
            val yawRad = yawDeg * (PI / 180.0)
            val rWorld = ThermalGeometryEngine.eulerRotMat(0.02 * (kPos - 4.5), yawRad, 0.0)
            val tWorld = doubleArrayOf(0.04 * (kPos - 4.5), 0.02 * sin(kPos.toDouble()), 0.0)

            val ptsCv = FloatArray(nPix * 3)
            val mask = FloatArray(nPix) { 1.0f }
            val rgbU8 = ByteArray(nPix * 3)
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val idx = y * w + x
                    val (cx, cy, cz) = worldPointAtCamPixel(x, y, kPos)
                    ptsCv[3 * idx] = cx.toFloat()
                    ptsCv[3 * idx + 1] = cy.toFloat()
                    ptsCv[3 * idx + 2] = cz.toFloat()

                    val shiftPx = (kPos - 4.5) * 8.0
                    val isFg = (x + shiftPx) in 220.0..380.0 && y in 140..340
                    val luma = if (isFg) {
                        val edgeBoost = if ((x + shiftPx) < 228.0 || (x + shiftPx) > 372.0 || y < 148 || y > 332) 245 else 210
                        edgeBoost
                    } else {
                        (55 + ((x * 3 + y * 5) % 45))
                    }
                    rgbU8[3 * idx] = luma.toByte()
                    rgbU8[3 * idx + 1] = (luma - 10).coerceAtLeast(0).toByte()
                    rgbU8[3 * idx + 2] = (luma - 20).coerceAtLeast(0).toByte()
                }
            }
            val uv = ThermalGeometryEngine.safeUnprojectMoGeGltf(
                points = ptsCv,
                normal = null,
                mask = mask,
                metricScale = 1.0f,
                rgbU8 = rgbU8,
                h = h,
                w = w,
                alreadyMetric = true,
            )
            unprojViews.add(uv)

            // Build LoopViMPoseView in world GL frame: world = R_world * ptsGridGltf + tWorld
            val worldPtsGl = FloatArray(svN * 3)
            val svDepth = FloatArray(svN)
            val svConf = FloatArray(svN) { p ->
                val sx = p % svW
                val sy = p / svW
                if (sx in 30 until (svW - 30) && sy in 20 until (svH - 20)) 2.5f else 0.1f
            }
            for (sy in 0 until svH) {
                val srcY = ((sy.toDouble() / (svH - 1)) * (h - 1)).roundToInt().coerceIn(0, h - 1)
                for (sx in 0 until svW) {
                    val srcX = ((sx.toDouble() / (svW - 1)) * (w - 1)).roundToInt().coerceIn(0, w - 1)
                    val sp = sy * svW + sx
                    val gp = srcY * w + srcX
                    val gx = uv.ptsGridGltf[3 * gp].toDouble()
                    val gy = uv.ptsGridGltf[3 * gp + 1].toDouble()
                    val gz = uv.ptsGridGltf[3 * gp + 2].toDouble()
                    worldPtsGl[3 * sp] = (rWorld[0][0] * gx + rWorld[0][1] * gy + rWorld[0][2] * gz + tWorld[0]).toFloat()
                    worldPtsGl[3 * sp + 1] = (rWorld[1][0] * gx + rWorld[1][1] * gy + rWorld[1][2] * gz + tWorld[1]).toFloat()
                    worldPtsGl[3 * sp + 2] = (rWorld[2][0] * gx + rWorld[2][1] * gy + rWorld[2][2] * gz + tWorld[2]).toFloat()
                    svDepth[sp] = uv.depthSafe[gp]
                }
            }
            globalPoses[kfIdx] = ThermalGeometryEngine.LoopViMPoseView(
                depth = svDepth,
                conf = svConf,
                poseEnc = FloatArray(9),
                worldPtsGl = worldPtsGl,
            )

            // Render synthetic 256x192 raw thermal frame matching warm-started Stage-1 du/dv shift
            val rawT = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { 24.0f }
            val p9True = f2.params9.copyOf()
            p9True[1] = f2.params9[1] + 1.5
            p9True[2] = f2.params9[2] - 1.0
            val rRig = ThermalGeometryEngine.eulerRotMat(p9True[3], p9True[4], p9True[5])
            val shiftPx = (kPos - 4.5) * 8.0
            for (iy in 0..160) {
                val py = 140.0 + (200.0 * iy) / 160.0
                val ry0 = (py - calib.cy) / calib.fx
                for (ix in 0..160) {
                    val px = (220.0 - shiftPx) + (160.0 * ix) / 160.0
                    if (px < 0.0 || px >= w) continue
                    val rx0 = (px - calib.cx) / calib.fx
                    val sc = 1.0 / (1.0 + calib.k1 * (rx0 * rx0 + ry0 * ry0))
                    val cx = rx0 * sc * 0.90
                    val cy = ry0 * sc * 0.90
                    val cz = 0.90
                    val ptz = rRig[2][0] * cx + rRig[2][1] * cy + rRig[2][2] * cz + p9True[8]
                    if (ptz <= 0.08) continue
                    val ptx = rRig[0][0] * cx + rRig[0][1] * cy + rRig[0][2] * cz + p9True[6]
                    val pty = rRig[1][0] * cx + rRig[1][1] * cy + rRig[1][2] * cz + p9True[7]
                    val proj = ThermalGeometryEngine.projectThermalBrownConrady(
                        ptx / ptz, pty / ptz, p9True[0], p9True[1], p9True[2], f2.dist4,
                    )
                    if (proj.inR && proj.u in 0.0..(ThermalGeometryEngine.RAW_W - 1.0) &&
                        proj.v in 0.0..(ThermalGeometryEngine.RAW_H - 1.0)
                    ) {
                        val ui = proj.u.roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_W - 1)
                        val vi = proj.v.roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_H - 1)
                        rawT[vi * ThermalGeometryEngine.RAW_W + ui] = 40.0f
                    }
                }
            }
            rawTempsAll.add(rawT)
        }

        // 3. Apply synthetic chained Sim(3) transforms (s = 1.25^m, rotation + translation per window)
        //    to simulate local-coordinate windows 1..3 before stitching.
        fun invertSim3ToLocal(
            globalView: ThermalGeometryEngine.LoopViMPoseView,
            scale: Double,
            r: Array<DoubleArray>,
            t: DoubleArray,
        ): ThermalGeometryEngine.LoopViMPoseView {
            val rt = ThermalGeometryEngine.transpose3(r)
            val localPts = FloatArray(globalView.worldPtsGl.size)
            for (p in 0 until svN) {
                val dx = globalView.worldPtsGl[3 * p] - t[0]
                val dy = globalView.worldPtsGl[3 * p + 1] - t[1]
                val dz = globalView.worldPtsGl[3 * p + 2] - t[2]
                localPts[3 * p] = ((rt[0][0] * dx + rt[0][1] * dy + rt[0][2] * dz) / scale).toFloat()
                localPts[3 * p + 1] = ((rt[1][0] * dx + rt[1][1] * dy + rt[1][2] * dz) / scale).toFloat()
                localPts[3 * p + 2] = ((rt[2][0] * dx + rt[2][1] * dy + rt[2][2] * dz) / scale).toFloat()
            }
            val localDepth = FloatArray(svN) { p -> (globalView.depth[p] / scale).toFloat() }
            return ThermalGeometryEngine.LoopViMPoseView(localDepth, globalView.conf.copyOf(), FloatArray(9), localPts)
        }

        val winOutputs = ArrayList<List<ThermalGeometryEngine.LoopViMPoseView>>(4)
        for (m in chunks.indices) {
            if (m == 0) {
                winOutputs.add(chunks[0].map { globalPoses.getValue(it) })
            } else {
                var s = 1.0
                repeat(m) { s *= 1.25 }
                val r = ThermalGeometryEngine.eulerRotMat(0.08 * m, -0.14 * m, 0.06 * m)
                val t = doubleArrayOf(0.35 * m, -0.20 * m, 0.45 * m)
                winOutputs.add(chunks[m].map { invertSim3ToLocal(globalPoses.getValue(it), s, r, t) })
            }
        }

        val stitchedMap = ThermalAlignmentTxt.stitchSlidingWindowPoses(
            windowChunks = chunks,
            windowOutputs = winOutputs,
            sampleStride = 4,
        )
        assertEquals(10, stitchedMap.size)

        val stitchedPoses = kfIndices.map { kfIdx ->
            val got = stitchedMap[kfIdx]
            assertNotNull("Missing stitched pose for keyframe $kfIdx", got)
            val ref = globalPoses.getValue(kfIdx)
            for (p in 0 until svN step 17) {
                if (ref.conf[p] < 1.0f) continue
                assertEquals(ref.worldPtsGl[3 * p], got!!.worldPtsGl[3 * p], 1e-2f)
                assertEquals(ref.worldPtsGl[3 * p + 1], got.worldPtsGl[3 * p + 1], 1e-2f)
                assertEquals(ref.worldPtsGl[3 * p + 2], got.worldPtsGl[3 * p + 2], 1e-2f)
            }
            got!!
        }

        // 4. Fuse all 10 stitched views + warm-started Stage-2 F3 thermal mesh
        val fusionRes = ThermalGeometryEngine.runMultiViewFusionPanoramic(
            unprojViews = unprojViews,
            poseViews = stitchedPoses,
        )
        assertEquals(10, fusionRes.viewTransforms.size)
        assertTrue("Expected realistic panoramic yaw span > 15 deg, got ${fusionRes.yawSpanDeg}", fusionRes.yawSpanDeg > 15.0)

        val initialPerViewP9 = Array(10) { kPos ->
            ThermalAlignmentTxt.buildWarmStartParams9(f2, records[kfIndices[kPos]])
        }
        val fusedMesh = ThermalGeometryEngine.fuseDualTierThermalMesh(
            unprojViews = unprojViews,
            fusionRes = fusionRes,
            rawTempsAll = rawTempsAll,
            meshStride = 4,
            enableF3 = true,
            panoCrop = true,
            rgbCalib = calib,
            baseCalib = f2,
            initialPerViewP9 = initialPerViewP9,
        )

        assertTrue("Expected RGB triangles > 500, got ${fusedMesh.stats.triCountRgb}", fusedMesh.stats.triCountRgb > 500)
        assertTrue("Expected Thermal triangles > 100, got ${fusedMesh.stats.triCountThOnly}", fusedMesh.stats.triCountThOnly > 100)
        assertTrue("Expected thermal coverage > 25%, got ${fusedMesh.stats.coveragePct}%", fusedMesh.stats.coveragePct > 25.0)
        assertEquals(10, fusedMesh.perViewF3P9?.size)
        assertEquals(10, fusedMesh.perViewF3Accepted?.size)
        assertEquals(10, fusedMesh.perViewF3Scores?.size)
    }
}
