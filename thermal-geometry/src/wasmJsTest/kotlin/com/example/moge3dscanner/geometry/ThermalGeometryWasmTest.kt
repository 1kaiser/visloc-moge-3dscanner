@file:OptIn(ExperimentalWasmJsInterop::class)

package com.example.moge3dscanner.geometry

import kotlin.js.ExperimentalWasmJsInterop
import kotlin.js.JsArray
import kotlin.js.JsReference
import kotlin.js.set
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class ThermalGeometryWasmTest {

    private fun readInt32Le(arr: Uint8Array, offset: Int): Int {
        val bytes = arr.toByteArray()
        return (bytes[offset].toInt() and 0xFF) or
            ((bytes[offset + 1].toInt() and 0xFF) shl 8) or
            ((bytes[offset + 2].toInt() and 0xFF) shl 16) or
            ((bytes[offset + 3].toInt() and 0xFF) shl 24)
    }

    @Test
    fun calibration_and_rawThermal_roundTripViaTypedArrays() {
        val rgb = getRgbCalibration()
        assertEquals(508.10822476827457, rgb.fx, 1e-6)
        assertEquals(320.0, rgb.cx, 1e-6)
        assertEquals(240.0, rgb.cy, 1e-6)

        val f2 = getDepthF2Calibration()
        val p9 = f2.params9.toDoubleArray()
        assertEquals(9, p9.size)
        val center = projectThermalBrownConrady(0.0, 0.0, p9[0], p9[1], p9[2], f2.dist4)
        assertTrue(center.inR)
        assertEquals(131.9643, center.u, 1e-4)
        assertEquals(99.99364, center.v, 1e-4)

        val rawBytes = ByteArray(ThermalGeometryEngine.RAW_BYTES)
        for (i in 0 until ThermalGeometryEngine.RAW_PIXELS) {
            val u = when (i) {
                0 -> 4405
                1 -> 6979
                else -> 5000
            }
            rawBytes[i * 2] = (u and 0xFF).toByte()
            rawBytes[i * 2 + 1] = ((u ushr 8) and 0xFF).toByte()
        }
        val parsed = parseRawThermalU16(rawBytes.toUint8Array())
        assertEquals(ThermalGeometryEngine.RAW_PIXELS, parsed.tempC.length)
        assertEquals(3.9f, parsed.minC, 1e-4f)
        assertEquals(100.0f, parsed.maxC, 0.02f)

        val ironbow = applyIronbowWhiteBg(floatArrayOf(20f, 35f).toFloat32Array(), 20.0, 40.0).toByteArray()
        assertEquals(6, ironbow.size)
    }

    @Test
    fun singleViewThermal_and_exporters_workOverWasmBridge() {
        val h = 120
        val w = 160
        val nPix = h * w
        val rgb = getRgbCalibration()
        val scaleH = h.toDouble() / ThermalGeometryEngine.MOGE_OUT_H.toDouble()
        val fx = rgb.fx * scaleH
        val cx = w * 0.5
        val cy = h * 0.5

        val ptsCv = FloatArray(nPix * 3)
        val mask = FloatArray(nPix) { 1.0f }
        val rgbU8 = ByteArray(nPix * 3)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val i = y * w + x
                val d = 2.4 + 0.12 * sin(x * 0.05) * cos(y * 0.05)
                ptsCv[3 * i] = (((x - cx) / fx) * d).toFloat()
                ptsCv[3 * i + 1] = (((y - cy) / fx) * d).toFloat()
                ptsCv[3 * i + 2] = d.toFloat()
                rgbU8[3 * i] = (60 + (x % 90)).toByte()
                rgbU8[3 * i + 1] = (90 + (y % 80)).toByte()
                rgbU8[3 * i + 2] = 175.toByte()
            }
        }

        val viewRef = safeUnprojectMoGeGltf(
            points = ptsCv.toFloat32Array(),
            normal = null,
            mask = mask.toFloat32Array(),
            metricScale = 1.0f,
            rgbU8 = rgbU8.toUint8Array(),
            h = h,
            w = w,
            alreadyMetric = true,
        )
        val rawTempC = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { idx ->
            23.0f + (idx % ThermalGeometryEngine.RAW_W) * 0.05f
        }
        val sv = projectSingleViewThermal(
            unprojRef = viewRef,
            rawTempC = rawTempC.toFloat32Array(),
            enableF3 = true,
            meshStride = 1,
            rgbFx = rgb.fx,
            rgbCx = rgb.cx,
            rgbCy = rgb.cy,
            rgbK1 = rgb.k1,
            f2Params9 = null,
            f2Dist4 = null,
        )
        assertTrue(sv.mesh.coveragePct > 30.0)
        assertTrue(sv.mesh.triCountThOnly > 100)

        val glb = exportMeshToGlb(
            positions = sv.mesh.thOnlyPositions,
            colorsU8 = sv.mesh.thOnlyColorsU8,
            indices = sv.mesh.thOnlyIndices,
            normals = sv.mesh.thOnlyNormals,
            nodeName = "WasmTestMesh",
            generator = "visloc-moge-wasm-test",
            latitude = 12.9716,
            longitude = 77.5946,
        )
        assertEquals(0x46546C67, readInt32Le(glb, 0))
        val jsonLen = readInt32Le(glb, 12)
        val jsonText = glb.toByteArray().decodeToString(20, 20 + jsonLen)
        assertTrue(jsonText.contains("KHR_materials_unlit"))
        assertTrue(jsonText.contains("gps_latitude"))

        val ply = exportRadiometricPly(
            positions = sv.mesh.positions,
            colorsU8 = sv.mesh.colorsThermalU8,
            tempC = sv.mesh.tempC,
            latitude = 12.9716,
            longitude = 77.5946,
        )
        val plyBytes = ply.toByteArray()
        val plyHeader = plyBytes.decodeToString(0, min(plyBytes.size, 1024))
        assertTrue(plyHeader.contains("property float temperature_c"))
        assertFalse(sv.mesh.triCountRgb <= 0)
    }

    @Test
    fun loopvimMultiViewFusion_worksOverWasmBridge() {
        assertContentEquals(intArrayOf(0, 2, 4, 6), selectLoopViMViewIndices(7, 4).toIntArray())

        val pose = floatArrayOf(0f, 0f, 0f, 0f, 0f, 0f, 1f, (45.0 * PI / 180.0).toFloat(), (60.0 * PI / 180.0).toFloat())
        val ext = poseEncToExtriIntri(pose.toFloat32Array(), 60, 80)
        assertEquals(9, ext.rGl.length)

        val h = 120
        val w = 160
        val nPix = h * w
        val rgb = getRgbCalibration()
        val scaleH = h.toDouble() / ThermalGeometryEngine.MOGE_OUT_H.toDouble()
        val fx = rgb.fx * scaleH
        val pts0 = FloatArray(nPix * 3)
        val pts1 = FloatArray(nPix * 3)
        val mask = FloatArray(nPix) { 1.0f }
        val rgbU8 = ByteArray(nPix * 3) { 180.toByte() }
        for (y in 0 until h) {
            for (x in 0 until w) {
                val i = y * w + x
                val d = 3.0 + 0.15 * sin(x * 0.05) * cos(y * 0.05)
                val px = ((x - w * 0.5) / fx) * d
                val py = ((y - h * 0.5) / fx) * d
                pts0[3 * i] = px.toFloat(); pts0[3 * i + 1] = py.toFloat(); pts0[3 * i + 2] = d.toFloat()
                pts1[3 * i] = (px * 0.94).toFloat(); pts1[3 * i + 1] = (py * 0.94).toFloat(); pts1[3 * i + 2] = (d * 0.94).toFloat()
            }
        }
        val ref0 = safeUnprojectMoGeGltf(pts0.toFloat32Array(), null, mask.toFloat32Array(), 1f, rgbU8.toUint8Array(), h, w, true)
        val ref1 = safeUnprojectMoGeGltf(pts1.toFloat32Array(), null, mask.toFloat32Array(), 1f, rgbU8.toUint8Array(), h, w, true)

        val svH = 60
        val svW = 80
        val svDepth = FloatArray(svH * svW) { 3.0f }.toFloat32Array()
        val svConf = FloatArray(svH * svW) { 5.0f }.toFloat32Array()
        val poseRef0 = createLoopViMPoseView(svDepth, svConf, pose.toFloat32Array(), svH, svW)
        val poseRef1 = createLoopViMPoseView(svDepth, svConf, pose.toFloat32Array(), svH, svW)

        val unprojArr = JsArray<JsReference<ThermalGeometryEngine.UnprojectedView>>()
        unprojArr[0] = ref0
        unprojArr[1] = ref1
        val poseArr = JsArray<JsReference<ThermalGeometryEngine.LoopViMPoseView>>()
        poseArr[0] = poseRef0
        poseArr[1] = poseRef1

        val fusionRef = runMultiViewFusionPanoramic(
            unprojRefs = unprojArr,
            poseRefs = poseArr,
            sampleStep = 2,
            cloudStride = 1,
            svH = svH,
            svW = svW,
        )
        val summary = getFusionSummary(fusionRef)
        assertEquals(2, summary.registrationOrder.length)

        val rawT = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { idx ->
            24.0f + (idx % ThermalGeometryEngine.RAW_W) * 0.04f
        }.toFloat32Array()
        val rawArr = JsArray<Float32Array>()
        rawArr[0] = rawT
        rawArr[1] = rawT

        val fused = fuseDualTierThermalMesh(
            unprojRefs = unprojArr,
            fusionRef = fusionRef,
            rawTempsAll = rawArr,
            meshStride = 1,
            enableF3 = false,
            panoCrop = true,
            rgbFx = rgb.fx,
            rgbCx = rgb.cx,
            rgbCy = rgb.cy,
            rgbK1 = rgb.k1,
            f2Params9 = null,
            f2Dist4 = null,
        )
        assertTrue(fused.triCountRgb > 100)
        assertTrue(fused.triCountThOnly > 100)
    }
}
