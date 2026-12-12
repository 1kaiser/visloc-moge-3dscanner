package com.example.moge3dscanner.geometry

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Pure-Kotlin geometry, camera ray calibration, Brown-Conrady HT-203U radiometric thermal
 * alignment, greedy max-overlap panoramic Sim(3)+grid-warp fusion, unlit GLB export, and
 * binary radiometric PLY export.
 *
 * Ported directly from `1kaiser/moge2_loopvim/web/thermal_and_geometry.js` with zero Android UI
 * dependencies so every stage is covered by fast JVM unit tests.
 */
object ThermalGeometryEngine {

    const val RAW_W = 256
    const val RAW_H = 192
    const val RAW_PIXELS = RAW_W * RAW_H
    const val RAW_BYTES = RAW_PIXELS * 2

    const val MOGE_IN_H = 420
    const val MOGE_IN_W = 560
    const val MOGE_OUT_H = 480
    const val MOGE_OUT_W = 640

    const val SOLV_H = 378
    const val SOLV_W = 504
    const val MIN_DEPTH_M = 0.05f

    const val PANO_R_MAX_M = 26.0f
    const val PANO_Y_MIN_M = -1.2f
    const val PANO_Y_MAX_M = 11.5f

    val COOL_GRAY_RGB = byteArrayOf(196.toByte(), 202.toByte(), 214.toByte())

    private val IRONBOW_WHITE_BG_ANCHORS: Array<Pair<Double, IntArray>> = arrayOf(
        0.00 to intArrayOf(0, 0, 10),
        0.15 to intArrayOf(20, 0, 90),
        0.30 to intArrayOf(90, 0, 120),
        0.45 to intArrayOf(180, 0, 100),
        0.60 to intArrayOf(230, 60, 20),
        0.75 to intArrayOf(250, 150, 0),
        0.90 to intArrayOf(250, 220, 100),
        1.00 to intArrayOf(255, 236, 130),
    )

    data class RgbCalibration(
        val fx: Double = 508.10822476827457,
        val cx: Double = 320.0,
        val cy: Double = 240.0,
        val k1: Double = -0.0032288857425019535,
    )

    data class DepthF2Calibration(
        val params9: DoubleArray = doubleArrayOf(
            296.03216, 131.9643, 99.99364,
            -0.00195, -0.02535, -0.01666,
            -0.09915, 0.00784, -0.07232,
        ),
        val dist4: DoubleArray = doubleArrayOf(-0.42366, 0.10111, -0.00368, -0.00013),
    ) {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is DepthF2Calibration) return false
            return params9.contentEquals(other.params9) && dist4.contentEquals(other.dist4)
        }

        override fun hashCode(): Int {
            return 31 * params9.contentHashCode() + dist4.contentHashCode()
        }
    }

    data class RawThermalFrame(
        val rawU16: IntArray,
        val tempC: FloatArray,
        val minC: Float,
        val medianC: Float,
        val maxC: Float,
    )

    data class FocalShiftResult(
        val focal: Double,
        val shift: Double,
        val fovXDeg: Double,
        val fovYDeg: Double,
    )

    data class UnprojectedView(
        val h: Int,
        val w: Int,
        val depthSafe: FloatArray,
        val validMask: ByteArray,
        val ptsGridGltf: FloatArray,
        val ptsGridCv: FloatArray,
        val rgbU8: ByteArray,
        val farCap: Float,
        val focal: Double,
        val shift: Double,
        val fovXDeg: Double,
        val fovYDeg: Double,
        val ptsCamGltf: FloatArray,
        val uvs: FloatArray,
        val cols: FloatArray,
    )

    data class CalibratedRaysResult(
        val ptsCal: FloatArray,
        val fMoge: Double,
        val fRgbEff: Double,
    )

    data class ThermalProj(
        val u: Double,
        val v: Double,
        val inR: Boolean,
    )

    data class F3OptimizationResult(
        val perViewP9: Array<DoubleArray>,
        val accepted: BooleanArray,
    )

    data class PoseExtriIntri(
        val rCv: Array<DoubleArray>,
        val tCv: DoubleArray,
        val rGl: Array<DoubleArray>,
        val tGl: DoubleArray,
        val fx: Double,
        val fy: Double,
        val cx: Double,
        val cy: Double,
    )

    data class LoopViMPoseView(
        val depth: FloatArray,
        val conf: FloatArray,
        val poseEnc: FloatArray,
        val worldPtsGl: FloatArray,
    )

    data class Sim3Result(
        val scale: Double,
        val r: Array<DoubleArray>,
        val t: DoubleArray,
    )

    data class ViewTransform(
        val sTot: Double,
        val rTot: Array<DoubleArray>,
        val tTot: DoubleArray,
        val smoothD: FloatArray?,
        val gh: Int,
        val gw: Int,
    )

    data class EffCvTransform(
        val s: Double,
        val rCv: Array<DoubleArray>,
        val tCv: DoubleArray,
    )

    data class MultiViewFusionResult(
        val viewTransforms: Array<ViewTransform>,
        val effCvXforms: Array<EffCvTransform>,
        val registrationOrder: IntArray,
        val globalMetricScale: Double,
        val yawSpanDeg: Double,
        val stageAMedianCm: Double,
        val stageBMedianCm: Double,
        val stageCMedianCm: Double,
    )

    data class FusionThermalStats(
        val vertexCount: Int,
        val triCountRgb: Int,
        val thOnlyVertCount: Int,
        val triCountThOnly: Int,
        val coveragePct: Double,
        val medianAbsDt: Double?,
        val tLo: Double,
        val tHi: Double,
    )

    data class FusedThermalMeshResult(
        val positions: FloatArray,
        val normals: FloatArray,
        val colorsRgbU8: ByteArray,
        val colorsFusedU8: ByteArray,
        val colorsThermalU8: ByteArray,
        val indicesRgb: IntArray,
        val tempC: FloatArray,
        val thOnlyPositions: FloatArray,
        val thOnlyNormals: FloatArray,
        val thOnlyColorsU8: ByteArray,
        val thOnlyIndices: IntArray,
        val stats: FusionThermalStats,
    )

    data class SingleViewThermalResult(
        val glPositions: FloatArray,
        val rawCvPositions: FloatArray,
        val rgbColorsFloat: FloatArray,
        val fusedColorsFloat: FloatArray,
        val thermalOnlyPositions: FloatArray,
        val thermalOnlyColorsFloat: FloatArray,
        val fused2DRgbU8: ByteArray,
        val mesh: FusedThermalMeshResult,
    )

    // -------------------------------------------------------------------------
    // Statistics & Raw HT-203U Radiometry
    // -------------------------------------------------------------------------

    fun percentileOf(arr: FloatArray, qPct: Double): Float {
        if (arr.isEmpty()) return 0f
        val sorted = arr.copyOf()
        sorted.sort()
        val idx = ((sorted.size - 1) * (qPct / 100.0)).toInt().coerceIn(0, sorted.size - 1)
        return sorted[idx]
    }

    fun percentileOf(arr: DoubleArray, count: Int, qPct: Double): Double {
        if (count <= 0) return 0.0
        val sorted = arr.copyOf(count)
        sorted.sort()
        val idx = ((count - 1) * (qPct / 100.0)).toInt().coerceIn(0, count - 1)
        return sorted[idx]
    }

    fun medianOf(arr: FloatArray, count: Int = arr.size): Double {
        if (count <= 0) return 0.0
        val sorted = arr.copyOf(count)
        sorted.sort()
        val mid = count ushr 1
        return if (count % 2 == 1) sorted[mid].toDouble()
        else 0.5 * (sorted[mid - 1].toDouble() + sorted[mid].toDouble())
    }

    fun medianOf(arr: DoubleArray, count: Int = arr.size): Double {
        if (count <= 0) return 0.0
        val sorted = arr.copyOf(count)
        sorted.sort()
        val mid = count ushr 1
        return if (count % 2 == 1) sorted[mid] else 0.5 * (sorted[mid - 1] + sorted[mid])
    }

    fun rawToCelsius(rawU16Val: Int): Float =
        ((rawU16Val - 4405.0) * 0.0373349 + 3.9).toFloat()

    fun parseRawThermalU16(bytes: ByteArray): RawThermalFrame {
        if (bytes.size != RAW_BYTES) {
            throw IllegalArgumentException("Invalid HT-203U .raw byte length: expected $RAW_BYTES, got ${bytes.size}")
        }
        val rawU16 = IntArray(RAW_PIXELS)
        val tempC = FloatArray(RAW_PIXELS)
        var minC = Float.POSITIVE_INFINITY
        var maxC = Float.NEGATIVE_INFINITY
        for (i in 0 until RAW_PIXELS) {
            val off = i shl 1
            val u = (bytes[off].toInt() and 0xFF) or ((bytes[off + 1].toInt() and 0xFF) shl 8)
            rawU16[i] = u
            val t = rawToCelsius(u)
            tempC[i] = t
            if (t < minC) minC = t
            if (t > maxC) maxC = t
        }
        return RawThermalFrame(rawU16, tempC, minC, medianOf(tempC).toFloat(), maxC)
    }

    fun parseRawThermalShorts(rawShorts: ShortArray): RawThermalFrame {
        if (rawShorts.size < RAW_PIXELS) {
            throw IllegalArgumentException("Invalid HT-203U short length: expected >= $RAW_PIXELS, got ${rawShorts.size}")
        }
        val rawU16 = IntArray(RAW_PIXELS)
        val tempC = FloatArray(RAW_PIXELS)
        var minC = Float.POSITIVE_INFINITY
        var maxC = Float.NEGATIVE_INFINITY
        for (i in 0 until RAW_PIXELS) {
            val u = rawShorts[i].toInt() and 0xFFFF
            rawU16[i] = u
            val t = rawToCelsius(u)
            tempC[i] = t
            if (t < minC) minC = t
            if (t > maxC) maxC = t
        }
        return RawThermalFrame(rawU16, tempC, minC, medianOf(tempC).toFloat(), maxC)
    }

    fun ironbowWhiteBgColor(tNorm: Double): IntArray {
        val x = tNorm.coerceIn(0.0, 1.0)
        for (i in 0 until IRONBOW_WHITE_BG_ANCHORS.size - 1) {
            val (x0, c0) = IRONBOW_WHITE_BG_ANCHORS[i]
            val (x1, c1) = IRONBOW_WHITE_BG_ANCHORS[i + 1]
            if (x <= x1 || i == IRONBOW_WHITE_BG_ANCHORS.size - 2) {
                val f = ((x - x0) / max(x1 - x0, 1e-6)).coerceIn(0.0, 1.0)
                return intArrayOf(
                    (c0[0] + f * (c1[0] - c0[0])).roundToInt(),
                    (c0[1] + f * (c1[1] - c0[1])).roundToInt(),
                    (c0[2] + f * (c1[2] - c0[2])).roundToInt(),
                )
            }
        }
        return intArrayOf(255, 236, 130)
    }

    fun applyIronbowWhiteBg(tempC: FloatArray, tLo: Double, tHi: Double): ByteArray {
        val n = tempC.size
        val out = ByteArray(n * 3)
        val span = max(tHi - tLo, 0.5)
        for (i in 0 until n) {
            val t = tempC[i]
            if (!t.isFinite()) {
                out[3 * i] = COOL_GRAY_RGB[0]
                out[3 * i + 1] = COOL_GRAY_RGB[1]
                out[3 * i + 2] = COOL_GRAY_RGB[2]
            } else {
                val c = ironbowWhiteBgColor((t.toDouble() - tLo) / span)
                out[3 * i] = c[0].toByte()
                out[3 * i + 1] = c[1].toByte()
                out[3 * i + 2] = c[2].toByte()
            }
        }
        return out
    }

    // -------------------------------------------------------------------------
    // MoGe Output Disambiguation & Safe Unprojection
    // -------------------------------------------------------------------------

    fun unitVectorNormDeviation(vec3Array: FloatArray, stride: Int = 4): Double {
        val nVec = vec3Array.size / 3
        if (nVec == 0) return Double.POSITIVE_INFINITY
        var sumDev = 0.0
        var count = 0
        val step = max(1, stride)
        var i = 0
        while (i < nVec) {
            val x = vec3Array[3 * i].toDouble()
            val y = vec3Array[3 * i + 1].toDouble()
            val z = vec3Array[3 * i + 2].toDouble()
            val norm = sqrt(x * x + y * y + z * z)
            if (!norm.isFinite()) return Double.POSITIVE_INFINITY
            sumDev += abs(norm - 1.0)
            count++
            i += step
        }
        return if (count > 0) sumDev / count else Double.POSITIVE_INFINITY
    }

    fun recoverFocalShift(
        points: FloatArray,
        mask: FloatArray?,
        h: Int = MOGE_OUT_H,
        w: Int = MOGE_OUT_W,
    ): FocalShiftResult {
        val ar = w.toDouble() / h.toDouble()
        val denom = sqrt(1.0 + ar * ar)
        val spanX = ar / denom
        val spanY = 1.0 / denom
        val strideY = max(1, h / 48)
        val strideX = max(1, w / 64)
        val maxSamples = ((h + strideY - 1) / strideY) * ((w + strideX - 1) / strideX)
        val xs = DoubleArray(maxSamples)
        val ys = DoubleArray(maxSamples)
        val zs = DoubleArray(maxSamples)
        val us = DoubleArray(maxSamples)
        val vs = DoubleArray(maxSamples)
        var count = 0
        var zMin = Double.POSITIVE_INFINITY
        var zMax = Double.NEGATIVE_INFINITY

        var y = 0
        while (y < h) {
            val vCoord = ((2.0 * y) / max(1, h - 1) - 1.0) * spanY * ((h - 1).toDouble() / h.toDouble())
            var x = 0
            while (x < w) {
                val idx = y * w + x
                if (mask == null || mask[idx] > 0.5f) {
                    val px = points[3 * idx].toDouble()
                    val py = points[3 * idx + 1].toDouble()
                    val pz = points[3 * idx + 2].toDouble()
                    if (px.isFinite() && py.isFinite() && pz.isFinite()) {
                        val uCoord = ((2.0 * x) / max(1, w - 1) - 1.0) * spanX * ((w - 1).toDouble() / w.toDouble())
                        xs[count] = px
                        ys[count] = py
                        zs[count] = pz
                        us[count] = uCoord
                        vs[count] = vCoord
                        count++
                        if (pz < zMin) zMin = pz
                        if (pz > zMax) zMax = pz
                    }
                }
                x += strideX
            }
            y += strideY
        }

        if (count < 16 || !zMin.isFinite()) {
            return FocalShiftResult(1.0, 0.0, 60.0, 45.0)
        }

        fun evalShift(shift: Double): Pair<Double, Double> {
            var num = 0.0
            var den = 0.0
            for (i in 0 until count) {
                val dz = zs[i] + shift
                if (dz <= 1e-4) return Pair(1e18, 1.0)
                val xp = xs[i] / dz
                val yp = ys[i] / dz
                num += xp * us[i] + yp * vs[i]
                den += xp * xp + yp * yp
            }
            if (den <= 1e-12 || num <= 1e-12) return Pair(1e18, 1.0)
            val f = num / den
            var err = 0.0
            for (i in 0 until count) {
                val dz = zs[i] + shift
                val dx = (f * xs[i]) / dz - us[i]
                val dy = (f * ys[i]) / dz - vs[i]
                err += dx * dx + dy * dy
            }
            return Pair(err, f)
        }

        val zSpan = max(0.1, zMax - zMin)
        val loBound = -zMin * 0.95 + 1e-3
        val hiBound = max(8.0, 4.0 * zSpan)
        val grid = DoubleArray(81)
        for (i in 0 until 80) {
            grid[i] = loBound + (hiBound - loBound) * (i / 79.0)
        }
        grid[80] = 0.0
        grid.sort()

        var bestIdx = 0
        var bestErr = Double.POSITIVE_INFINITY
        for (i in grid.indices) {
            val (err, _) = evalShift(grid[i])
            if (err < bestErr) {
                bestErr = err
                bestIdx = i
            }
        }

        var a = grid[max(0, bestIdx - 1)]
        var b = grid[min(grid.size - 1, bestIdx + 1)]
        val phi = (sqrt(5.0) - 1.0) / 2.0
        var c = b - phi * (b - a)
        var d = a + phi * (b - a)
        var fc = evalShift(c).first
        var fd = evalShift(d).first
        for (it in 0 until 36) {
            if (fc < fd) {
                b = d
                d = c
                fd = fc
                c = b - phi * (b - a)
                fc = evalShift(c).first
            } else {
                a = c
                c = d
                fc = fd
                d = a + phi * (b - a)
                fd = evalShift(d).first
            }
        }
        val shift = 0.5 * (a + b)
        val focal = evalShift(shift).second
        return FocalShiftResult(
            focal = focal,
            shift = shift,
            fovXDeg = (2.0 * atan(spanX / max(focal, 1e-4)) * 180.0) / PI,
            fovYDeg = (2.0 * atan(spanY / max(focal, 1e-4)) * 180.0) / PI,
        )
    }

    fun safeUnprojectMoGeGltf(
        points: FloatArray,
        normal: FloatArray?,
        mask: FloatArray?,
        metricScale: Float,
        rgbU8: ByteArray,
        h: Int = MOGE_OUT_H,
        w: Int = MOGE_OUT_W,
        alreadyMetric: Boolean = false,
    ): UnprojectedView {
        var shift = 0.0
        var focal = 1.0
        var fovXDeg = 60.0
        var fovYDeg = 45.0
        if (!alreadyMetric) {
            val fs = recoverFocalShift(points, mask, h, w)
            shift = fs.shift
            focal = fs.focal
            fovXDeg = fs.fovXDeg
            fovYDeg = fs.fovYDeg
        }
        val sc = if (alreadyMetric) 1.0 else metricScale.toDouble()
        val n = h * w
        val depthSafe = FloatArray(n)
        val validCandidates = ByteArray(n)
        val finiteBuf = FloatArray(n)
        var finiteCount = 0

        for (i in 0 until n) {
            if (mask != null && mask[i] <= 0.5f) continue
            val px = points[3 * i]
            val py = points[3 * i + 1]
            val pz = points[3 * i + 2]
            if (!px.isFinite() || !py.isFinite() || !pz.isFinite()) continue
            val zc = ((pz.toDouble() + shift) * sc).toFloat()
            if (zc.isFinite() && zc > MIN_DEPTH_M) {
                depthSafe[i] = zc
                validCandidates[i] = 1
                finiteBuf[finiteCount++] = zc
            }
        }

        val farCap = if (finiteCount > 0) {
            val sorted = finiteBuf.copyOf(finiteCount)
            sorted.sort()
            sorted[((finiteCount - 1) * 0.985).toInt().coerceIn(0, finiteCount - 1)]
        } else {
            50.0f
        }

        val validMask = ByteArray(n)
        val ptsGridGltf = FloatArray(n * 3)
        val ptsGridCv = FloatArray(n * 3)
        val ptsOut = FloatArray(n * 3)
        val uvsOut = FloatArray(n * 2)
        val colsOut = FloatArray(n * 3)
        var outCount = 0

        for (y in 0 until h) {
            val vNorm = if (h > 1) y.toFloat() / (h - 1).toFloat() else 0f
            for (x in 0 until w) {
                val idx = y * w + x
                if (validCandidates[idx].toInt() == 0) continue
                val d = depthSafe[idx]
                if (d <= MIN_DEPTH_M || d > farCap) continue

                var dMin = d
                var dMax = d
                for (dy in -1..1) {
                    val yy = (y + dy).coerceIn(0, h - 1)
                    for (dx in -1..1) {
                        val xx = (x + dx).coerceIn(0, w - 1)
                        val dv = depthSafe[yy * w + xx]
                        val dn = if (dv > 0f) dv else farCap
                        if (dn < dMin) dMin = dn
                        if (dn > dMax) dMax = dn
                    }
                }
                val span = dMax - dMin
                val relRange = span / max(dMax, 1e-5f)
                val normDist = if (span > 1e-6f) abs(d - 0.5f * (dMax + dMin)) / (0.5f * span) else 1.0f
                if (relRange > 0.045f && normDist < 0.5f) continue

                val cx = (points[3 * idx].toDouble() * sc).toFloat()
                val cy = (points[3 * idx + 1].toDouble() * sc).toFloat()
                val cz = d
                validMask[idx] = 1
                ptsGridCv[3 * idx] = cx
                ptsGridCv[3 * idx + 1] = cy
                ptsGridCv[3 * idx + 2] = cz
                ptsGridGltf[3 * idx] = cx
                ptsGridGltf[3 * idx + 1] = -cy
                ptsGridGltf[3 * idx + 2] = -cz

                ptsOut[3 * outCount] = cx
                ptsOut[3 * outCount + 1] = -cy
                ptsOut[3 * outCount + 2] = -cz
                uvsOut[2 * outCount] = if (w > 1) x.toFloat() / (w - 1).toFloat() else 0f
                uvsOut[2 * outCount + 1] = vNorm
                colsOut[3 * outCount] = (rgbU8[3 * idx].toInt() and 0xFF) / 255.0f
                colsOut[3 * outCount + 1] = (rgbU8[3 * idx + 1].toInt() and 0xFF) / 255.0f
                colsOut[3 * outCount + 2] = (rgbU8[3 * idx + 2].toInt() and 0xFF) / 255.0f
                outCount++
            }
        }

        return UnprojectedView(
            h = h,
            w = w,
            depthSafe = depthSafe,
            validMask = validMask,
            ptsGridGltf = ptsGridGltf,
            ptsGridCv = ptsGridCv,
            rgbU8 = rgbU8,
            farCap = farCap,
            focal = focal,
            shift = shift,
            fovXDeg = fovXDeg,
            fovYDeg = fovYDeg,
            ptsCamGltf = ptsOut.copyOf(outCount * 3),
            uvs = uvsOut.copyOf(outCount * 2),
            cols = colsOut.copyOf(outCount * 3),
        )
    }

    // -------------------------------------------------------------------------
    // RGB Camera Ray Harmonization & Brown-Conrady HT-203U Thermal Calibration
    // -------------------------------------------------------------------------

    fun eulerRotMat(rx: Double, ry: Double, rz: Double): Array<DoubleArray> {
        val cx = cos(rx); val sx = sin(rx)
        val cy = cos(ry); val sy = sin(ry)
        val cz = cos(rz); val sz = sin(rz)
        val rzM = arrayOf(doubleArrayOf(cz, -sz, 0.0), doubleArrayOf(sz, cz, 0.0), doubleArrayOf(0.0, 0.0, 1.0))
        val ryM = arrayOf(doubleArrayOf(cy, 0.0, sy), doubleArrayOf(0.0, 1.0, 0.0), doubleArrayOf(-sy, 0.0, cy))
        val rxM = arrayOf(doubleArrayOf(1.0, 0.0, 0.0), doubleArrayOf(0.0, cx, -sx), doubleArrayOf(0.0, sx, cx))
        return mulMat3(rzM, mulMat3(ryM, rxM))
    }

    fun calibrateMogePtsToRgbRays(
        ptsCv: FloatArray,
        validMask: ByteArray,
        h: Int = MOGE_OUT_H,
        w: Int = MOGE_OUT_W,
        rgbCalib: RgbCalibration = RgbCalibration(),
    ): CalibratedRaysResult {
        val scaleH = h.toDouble() / MOGE_OUT_H.toDouble()
        val fRgbEff = rgbCalib.fx * scaleH
        val cxRgbEff = if (w == MOGE_OUT_W) rgbCalib.cx else w * 0.5
        val cyRgbEff = if (h == MOGE_OUT_H) rgbCalib.cy else h * 0.5
        val k1Rgb = rgbCalib.k1
        val minDx = 40.0 * (w.toDouble() / MOGE_OUT_W.toDouble())

        val fEst = DoubleArray(((h + 1) / 2) * ((w + 1) / 2))
        var fCount = 0
        var y = 0
        while (y < h) {
            var x = 0
            while (x < w) {
                val idx = y * w + x
                if (validMask[idx].toInt() != 0) {
                    val px = ptsCv[3 * idx].toDouble()
                    val py = ptsCv[3 * idx + 1].toDouble()
                    val pz = ptsCv[3 * idx + 2].toDouble()
                    if (px.isFinite() && py.isFinite() && pz.isFinite() && pz > 0.2) {
                        if (abs(px) > 0.2 && abs(x - cxRgbEff) > minDx) {
                            fEst[fCount++] = ((x - cxRgbEff) * pz) / px
                        }
                    }
                }
                x += 2
            }
            y += 2
        }

        val fMoge = if (fCount >= 25) medianOf(fEst, fCount) else fRgbEff
        val ptsCal = FloatArray(h * w * 3)
        val zRatio = fRgbEff / fMoge
        for (yy in 0 until h) {
            val ry0 = (yy - cyRgbEff) / fRgbEff
            for (xx in 0 until w) {
                val idx = yy * w + xx
                if (validMask[idx].toInt() == 0) continue
                val pz = ptsCv[3 * idx + 2].toDouble()
                if (!pz.isFinite() || pz <= 0.05) continue
                val rx0 = (xx - cxRgbEff) / fRgbEff
                val sc = 1.0 / (1.0 + k1Rgb * (rx0 * rx0 + ry0 * ry0))
                val zr = pz * zRatio
                ptsCal[3 * idx] = (rx0 * sc * zr).toFloat()
                ptsCal[3 * idx + 1] = (ry0 * sc * zr).toFloat()
                ptsCal[3 * idx + 2] = zr.toFloat()
            }
        }
        return CalibratedRaysResult(ptsCal, fMoge, fRgbEff)
    }

    fun projectThermalBrownConrady(
        xn: Double,
        yn: Double,
        fTh: Double,
        cxTh: Double,
        cyTh: Double,
        dist4: DoubleArray,
    ): ThermalProj {
        val k1 = if (dist4.size > 0) dist4[0] else 0.0
        val k2 = if (dist4.size > 1) dist4[1] else 0.0
        val p1 = if (dist4.size > 2) dist4[2] else 0.0
        val p2 = if (dist4.size > 3) dist4[3] else 0.0
        val r2Raw = xn * xn + yn * yn
        val inR = r2Raw <= 0.65
        val r2 = min(r2Raw, 0.65)
        val rad = 1.0 + k1 * r2 + k2 * r2 * r2
        val xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        val yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        return ThermalProj(fTh * xd + cxTh, fTh * yd + cyTh, inR)
    }

    fun bilinearSample(imgHw: FloatArray, h: Int, w: Int, u: Double, v: Double): Float {
        val u0 = floor(u).toInt().coerceIn(0, w - 2)
        val v0 = floor(v).toInt().coerceIn(0, h - 2)
        val du = (u - u0).coerceIn(0.0, 1.0)
        val dv = (v - v0).coerceIn(0.0, 1.0)
        val a = imgHw[v0 * w + u0] * (1.0 - du) * (1.0 - dv)
        val b = imgHw[v0 * w + (u0 + 1)] * du * (1.0 - dv)
        val c = imgHw[(v0 + 1) * w + u0] * (1.0 - du) * dv
        val d = imgHw[(v0 + 1) * w + (u0 + 1)] * du * dv
        return (a + b + c + d).toFloat()
    }

    fun erodeMin3x3(zbuf: FloatArray, h: Int, w: Int): FloatArray {
        val out = FloatArray(h * w)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var m = 1e6f
                for (dy in -1..1) {
                    val yy = (y + dy).coerceIn(0, h - 1)
                    for (dx in -1..1) {
                        val xx = (x + dx).coerceIn(0, w - 1)
                        val v = zbuf[yy * w + xx]
                        if (v < m) m = v
                    }
                }
                out[y * w + x] = m
            }
        }
        return out
    }

    private fun sobelMag(gray: FloatArray, h: Int, w: Int): FloatArray {
        val out = FloatArray(h * w)
        for (y in 1 until h - 1) {
            val rowM = (y - 1) * w
            val row0 = y * w
            val rowP = (y + 1) * w
            for (x in 1 until w - 1) {
                val gx = -gray[rowM + x - 1] + gray[rowM + x + 1] -
                    2f * gray[row0 + x - 1] + 2f * gray[row0 + x + 1] -
                    gray[rowP + x - 1] + gray[rowP + x + 1]
                val gy = -gray[rowM + x - 1] - 2f * gray[rowM + x] - gray[rowM + x + 1] +
                    gray[rowP + x - 1] + 2f * gray[rowP + x] + gray[rowP + x + 1]
                out[row0 + x] = hypot(gx, gy)
            }
        }
        return out
    }

    fun optimizeF3PerViewRot(
        ptsCalAll: Array<FloatArray>,
        validMasks: Array<ByteArray>,
        rgbU8All: Array<ByteArray>,
        rawTempsAll: Array<FloatArray>,
        baseP9: DoubleArray,
        dist4: DoubleArray,
        h: Int = MOGE_OUT_H,
        w: Int = MOGE_OUT_W,
    ): F3OptimizationResult {
        val fTh = baseP9[0]
        val cxTh = baseP9[1]
        val cyTh = baseP9[2]
        val baseRot = doubleArrayOf(baseP9[3], baseP9[4], baseP9[5])
        val tRig = doubleArrayOf(baseP9[6], baseP9[7], baseP9[8])
        val k1 = if (dist4.size > 0) dist4[0] else 0.0
        val k2 = if (dist4.size > 1) dist4[1] else 0.0
        val p1 = if (dist4.size > 2) dist4[2] else 0.0
        val p2 = if (dist4.size > 3) dist4[3] else 0.0

        val sCount = ptsCalAll.size
        val perViewP9 = Array(sCount) { baseP9.copyOf() }
        val accepted = BooleanArray(sCount)
        val maxSamples = ((h + 1) / 2) * ((w + 1) / 2)
        val xs = FloatArray(maxSamples)
        val ys = FloatArray(maxSamples)
        val rgbGray = FloatArray(h * w)
        val thNorm = FloatArray(RAW_PIXELS)

        for (vIdx in 0 until sCount) {
            val ptsCal = ptsCalAll[vIdx]
            val mask = validMasks[vIdx]
            val rgb = rgbU8All[vIdx]
            val rawT = rawTempsAll[vIdx]

            for (i in 0 until h * w) {
                val r = (rgb[3 * i].toInt() and 0xFF).toFloat()
                val g = (rgb[3 * i + 1].toInt() and 0xFF).toFloat()
                val b = (rgb[3 * i + 2].toInt() and 0xFF).toFloat()
                rgbGray[i] = 0.299f * r + 0.587f * g + 0.114f * b
            }
            val re = sobelMag(rgbGray, h, w)

            val tMin = percentileOf(rawT, 1.0)
            val tMax = percentileOf(rawT, 99.0)
            val tSpan = max(tMax - tMin, 0.5f)
            for (i in 0 until RAW_PIXELS) {
                thNorm[i] = (((rawT[i] - tMin) / tSpan) * 255f).coerceIn(0f, 255f)
            }
            val te = sobelMag(thNorm, RAW_H, RAW_W)

            fun scoreRot(r3: DoubleArray): Double {
                val rot = eulerRotMat(r3[0], r3[1], r3[2])
                val r00 = rot[0][0]; val r01 = rot[0][1]; val r02 = rot[0][2]
                val r10 = rot[1][0]; val r11 = rot[1][1]; val r12 = rot[1][2]
                val r20 = rot[2][0]; val r21 = rot[2][1]; val r22 = rot[2][2]
                val tx = tRig[0]; val ty = tRig[1]; val tz = tRig[2]
                var n = 0
                var y = 0
                while (y < h) {
                    var x = 0
                    while (x < w) {
                        val i = y * w + x
                        if (mask[i].toInt() != 0) {
                            val pz = ptsCal[3 * i + 2].toDouble()
                            if (pz > 0.08) {
                                val px = ptsCal[3 * i].toDouble()
                                val py = ptsCal[3 * i + 1].toDouble()
                                val prz = r20 * px + r21 * py + r22 * pz
                                if (prz > 0.08) {
                                    val ptz = prz + tz
                                    if (ptz > 0.08) {
                                        val ptx = r00 * px + r01 * py + r02 * pz + tx
                                        val pty = r10 * px + r11 * py + r12 * pz + ty
                                        val xn = ptx / ptz
                                        val yn = pty / ptz
                                        val r2Raw = xn * xn + yn * yn
                                        if (r2Raw <= 0.65) {
                                            val rad = 1.0 + k1 * r2Raw + k2 * r2Raw * r2Raw
                                            val xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2Raw + 2.0 * xn * xn)
                                            val yd = yn * rad + p1 * (r2Raw + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
                                            val u = fTh * xd + cxTh
                                            val v = fTh * yd + cyTh
                                            if (u >= 0.5 && u <= RAW_W - 1.5 && v >= 0.5 && v <= RAW_H - 1.5) {
                                                xs[n] = re[i]
                                                ys[n] = bilinearSample(te, RAW_H, RAW_W, u, v)
                                                n++
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        x += 2
                    }
                    y += 2
                }
                if (n < 500) return -1.0
                var mx = 0.0
                var my = 0.0
                for (k in 0 until n) {
                    mx += xs[k]
                    my += ys[k]
                }
                mx /= n.toDouble()
                my /= n.toDouble()
                var num = 0.0
                var ax = 0.0
                var ay = 0.0
                for (k in 0 until n) {
                    val dx = xs[k] - mx
                    val dy = ys[k] - my
                    num += dx * dy
                    ax += dx * dx
                    ay += dy * dy
                }
                return num / (sqrt(ax * ay) + 1e-8)
            }

            val baseNcc = scoreRot(baseRot)
            var cur = baseRot.copyOf()
            var curNcc = baseNcc
            for (step in doubleArrayOf(0.015, 0.006, 0.0025)) {
                for (axis in 0 until 3) {
                    for (dir in intArrayOf(-1, 1)) {
                        val cand = cur.copyOf()
                        cand[axis] = (cand[axis] + dir * step).coerceIn(baseRot[axis] - 0.052, baseRot[axis] + 0.052)
                        val s = scoreRot(cand)
                        if (s > curNcc) {
                            curNcc = s
                            cur = cand
                        }
                    }
                }
            }
            if (curNcc > baseNcc + 0.002) {
                perViewP9[vIdx] = doubleArrayOf(fTh, cxTh, cyTh, cur[0], cur[1], cur[2], tRig[0], tRig[1], tRig[2])
                accepted[vIdx] = true
            } else {
                perViewP9[vIdx] = baseP9.copyOf()
                accepted[vIdx] = false
            }
        }
        return F3OptimizationResult(perViewP9, accepted)
    }

    // -------------------------------------------------------------------------
    // Pose Unprojection & Linear Algebra Helpers
    // -------------------------------------------------------------------------

    fun c2wCvToGltf3x3(rCv: Array<DoubleArray>, tCv: DoubleArray): Pair<Array<DoubleArray>, DoubleArray> {
        val s = doubleArrayOf(1.0, -1.0, -1.0)
        val rGl = Array(3) { r ->
            DoubleArray(3) { c -> s[r] * s[c] * rCv[r][c] }
        }
        val tGl = doubleArrayOf(tCv[0], -tCv[1], -tCv[2])
        return Pair(rGl, tGl)
    }

    fun poseEncToExtriIntri(
        poseEnc9: FloatArray,
        h: Int = SOLV_H,
        w: Int = SOLV_W,
    ): PoseExtriIntri {
        val tx = poseEnc9[0].toDouble()
        val ty = poseEnc9[1].toDouble()
        val tz = poseEnc9[2].toDouble()
        val qx = poseEnc9[3].toDouble()
        val qy = poseEnc9[4].toDouble()
        val qz = poseEnc9[5].toDouble()
        val qw = poseEnc9[6].toDouble()
        val rawFh = poseEnc9[7].toDouble()
        val rawFw = poseEnc9[8].toDouble()

        val qn = sqrt(qx * qx + qy * qy + qz * qz + qw * qw).let { if (it > 0.0) it else 1.0 }
        val i = qx / qn
        val j = qy / qn
        val k = qz / qn
        val r = qw / qn
        val twoS = 2.0 / (i * i + j * j + k * k + r * r)
        val rCv = arrayOf(
            doubleArrayOf(1.0 - twoS * (j * j + k * k), twoS * (i * j - k * r), twoS * (i * k + j * r)),
            doubleArrayOf(twoS * (i * j + k * r), 1.0 - twoS * (i * i + k * k), twoS * (j * k - i * r)),
            doubleArrayOf(twoS * (i * k - j * r), twoS * (j * k + i * r), 1.0 - twoS * (i * i + j * j)),
        )
        val tCv = doubleArrayOf(tx, ty, tz)
        val (rGl, tGl) = c2wCvToGltf3x3(rCv, tCv)
        val fovH = rawFh.coerceIn(1e-3, PI - 1e-3)
        val fovW = rawFw.coerceIn(1e-3, PI - 1e-3)
        return PoseExtriIntri(
            rCv = rCv,
            tCv = tCv,
            rGl = rGl,
            tGl = tGl,
            fx = (0.5 * w) / tan(0.5 * fovW),
            fy = (0.5 * h) / tan(0.5 * fovH),
            cx = 0.5 * w,
            cy = 0.5 * h,
        )
    }

    fun unprojectLoopViMViewGltf(
        depth: FloatArray,
        poseEnc9: FloatArray,
        h: Int = SOLV_H,
        w: Int = SOLV_W,
    ): FloatArray {
        val ext = poseEncToExtriIntri(poseEnc9, h, w)
        val rCv = ext.rCv
        val tCv = ext.tCv
        val out = FloatArray(h * w * 3)
        for (y in 0 until h) {
            val ycBase = (y.toDouble() - ext.cy) / ext.fy
            for (x in 0 until w) {
                val idx = y * w + x
                val d = depth[idx].toDouble()
                val xc = ((x.toDouble() - ext.cx) / ext.fx) * d
                val yc = ycBase * d
                val zc = d
                out[3 * idx] = (rCv[0][0] * xc + rCv[0][1] * yc + rCv[0][2] * zc + tCv[0]).toFloat()
                out[3 * idx + 1] = -(rCv[1][0] * xc + rCv[1][1] * yc + rCv[1][2] * zc + tCv[1]).toFloat()
                out[3 * idx + 2] = -(rCv[2][0] * xc + rCv[2][1] * yc + rCv[2][2] * zc + tCv[2]).toFloat()
            }
        }
        return out
    }

    private fun jacobiEigen3x3(mat: Array<DoubleArray>): Pair<DoubleArray, Array<DoubleArray>> {
        val a = Array(3) { r -> DoubleArray(3) { c -> mat[r][c] } }
        val v = Array(3) { r -> DoubleArray(3) { c -> if (r == c) 1.0 else 0.0 } }
        for (iter in 0 until 40) {
            var p = 0
            var q = 1
            var maxVal = abs(a[0][1])
            if (abs(a[0][2]) > maxVal) {
                maxVal = abs(a[0][2]); p = 0; q = 2
            }
            if (abs(a[1][2]) > maxVal) {
                maxVal = abs(a[1][2]); p = 1; q = 2
            }
            if (maxVal < 1e-12) break
            val app = a[p][p]
            val aqq = a[q][q]
            val apq = a[p][q]
            val tau = (aqq - app) / (2.0 * apq)
            val t = if (tau >= 0.0) 1.0 / (tau + sqrt(1.0 + tau * tau)) else -1.0 / (-tau + sqrt(1.0 + tau * tau))
            val c = 1.0 / sqrt(1.0 + t * t)
            val s = t * c
            a[p][p] = app - t * apq
            a[q][q] = aqq + t * apq
            a[p][q] = 0.0
            a[q][p] = 0.0
            for (r in 0 until 3) {
                if (r != p && r != q) {
                    val arp = a[r][p]
                    val arq = a[r][q]
                    a[r][p] = c * arp - s * arq
                    a[p][r] = a[r][p]
                    a[r][q] = s * arp + c * arq
                    a[q][r] = a[r][q]
                }
            }
            for (r in 0 until 3) {
                val vrp = v[r][p]
                val vrq = v[r][q]
                v[r][p] = c * vrp - s * vrq
                v[r][q] = s * vrp + c * vrq
            }
        }
        val idx = arrayOf(0, 1, 2).sortedByDescending { a[it][it] }
        val vals = DoubleArray(3) { k -> max(0.0, a[idx[k]][idx[k]]) }
        val vecs = Array(3) { k ->
            val col = idx[k]
            doubleArrayOf(v[0][col], v[1][col], v[2][col])
        }
        return Pair(vals, vecs)
    }

    private fun det3(m: Array<DoubleArray>): Double =
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
            m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
            m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])

    fun mulMat3(a: Array<DoubleArray>, b: Array<DoubleArray>): Array<DoubleArray> =
        Array(3) { r ->
            DoubleArray(3) { c ->
                a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c]
            }
        }

    fun transpose3(m: Array<DoubleArray>): Array<DoubleArray> =
        Array(3) { r -> DoubleArray(3) { c -> m[c][r] } }

    fun solveWeightedUmeyamaSim3(
        src: DoubleArray,
        dst: DoubleArray,
        weights: DoubleArray,
        scaleBounds: DoubleArray = doubleArrayOf(0.02, 50.0),
    ): Sim3Result {
        val n = weights.size
        var wSum = 0.0
        for (i in 0 until n) wSum += weights[i]
        wSum = max(wSum, 1e-12)

        val muS = DoubleArray(3)
        val muD = DoubleArray(3)
        for (i in 0 until n) {
            val w = weights[i] / wSum
            muS[0] += w * src[3 * i]; muS[1] += w * src[3 * i + 1]; muS[2] += w * src[3 * i + 2]
            muD[0] += w * dst[3 * i]; muD[1] += w * dst[3 * i + 1]; muD[2] += w * dst[3 * i + 2]
        }

        val cov = Array(3) { DoubleArray(3) }
        var varS = 0.0
        for (i in 0 until n) {
            val w = weights[i] / wSum
            val sx = src[3 * i] - muS[0]; val sy = src[3 * i + 1] - muS[1]; val sz = src[3 * i + 2] - muS[2]
            val dx = dst[3 * i] - muD[0]; val dy = dst[3 * i + 1] - muD[1]; val dz = dst[3 * i + 2] - muD[2]
            varS += w * (sx * sx + sy * sy + sz * sz)
            cov[0][0] += w * dx * sx; cov[0][1] += w * dx * sy; cov[0][2] += w * dx * sz
            cov[1][0] += w * dy * sx; cov[1][1] += w * dy * sy; cov[1][2] += w * dy * sz
            cov[2][0] += w * dz * sx; cov[2][1] += w * dz * sy; cov[2][2] += w * dz * sz
        }

        val ctC = Array(3) { r ->
            DoubleArray(3) { c ->
                cov[0][r] * cov[0][c] + cov[1][r] * cov[1][c] + cov[2][r] * cov[2][c]
            }
        }
        val (vals, vCols) = jacobiEigen3x3(ctC)
        val sigmas = DoubleArray(3) { k -> sqrt(max(vals[k], 1e-16)) }
        val uCols = arrayOfNulls<DoubleArray>(3)
        for (k in 0 until 3) {
            if (sigmas[k] > 1e-7) {
                val vk = vCols[k]
                uCols[k] = doubleArrayOf(
                    (cov[0][0] * vk[0] + cov[0][1] * vk[1] + cov[0][2] * vk[2]) / sigmas[k],
                    (cov[1][0] * vk[0] + cov[1][1] * vk[1] + cov[1][2] * vk[2]) / sigmas[k],
                    (cov[2][0] * vk[0] + cov[2][1] * vk[1] + cov[2][2] * vk[2]) / sigmas[k],
                )
            }
        }
        if (uCols[1] == null && uCols[0] != null) {
            val a = uCols[0]!!
            val ref = if (abs(a[0]) < 0.9) doubleArrayOf(1.0, 0.0, 0.0) else doubleArrayOf(0.0, 1.0, 0.0)
            val b = doubleArrayOf(
                a[1] * ref[2] - a[2] * ref[1],
                a[2] * ref[0] - a[0] * ref[2],
                a[0] * ref[1] - a[1] * ref[0],
            )
            val bn = sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).let { if (it > 0.0) it else 1.0 }
            uCols[1] = doubleArrayOf(b[0] / bn, b[1] / bn, b[2] / bn)
        }
        if (uCols[2] == null && uCols[0] != null && uCols[1] != null) {
            val a = uCols[0]!!
            val b = uCols[1]!!
            uCols[2] = doubleArrayOf(
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            )
        }
        if (uCols[0] == null) {
            uCols[0] = doubleArrayOf(1.0, 0.0, 0.0)
            uCols[1] = doubleArrayOf(0.0, 1.0, 0.0)
            uCols[2] = doubleArrayOf(0.0, 0.0, 1.0)
        }
        val u0 = uCols[0]!!; val u1 = uCols[1]!!; val u2 = uCols[2]!!
        val uMat = arrayOf(
            doubleArrayOf(u0[0], u1[0], u2[0]),
            doubleArrayOf(u0[1], u1[1], u2[1]),
            doubleArrayOf(u0[2], u1[2], u2[2]),
        )
        val vMat = arrayOf(
            doubleArrayOf(vCols[0][0], vCols[1][0], vCols[2][0]),
            doubleArrayOf(vCols[0][1], vCols[1][1], vCols[2][1]),
            doubleArrayOf(vCols[0][2], vCols[1][2], vCols[2][2]),
        )
        val signFlip = if (det3(uMat) * det3(vMat) < 0.0) -1.0 else 1.0
        val sDiag = doubleArrayOf(1.0, 1.0, signFlip)
        val rMat = Array(3) { r ->
            DoubleArray(3) { c ->
                uMat[r][0] * sDiag[0] * vMat[c][0] +
                    uMat[r][1] * sDiag[1] * vMat[c][1] +
                    uMat[r][2] * sDiag[2] * vMat[c][2]
            }
        }
        val traceSD = sigmas[0] * sDiag[0] + sigmas[1] * sDiag[1] + sigmas[2] * sDiag[2]
        val scale = (traceSD / max(varS, 1e-12)).coerceIn(scaleBounds[0], scaleBounds[1])
        val tVec = doubleArrayOf(
            muD[0] - scale * (rMat[0][0] * muS[0] + rMat[0][1] * muS[1] + rMat[0][2] * muS[2]),
            muD[1] - scale * (rMat[1][0] * muS[0] + rMat[1][1] * muS[1] + rMat[1][2] * muS[2]),
            muD[2] - scale * (rMat[2][0] * muS[0] + rMat[2][1] * muS[1] + rMat[2][2] * muS[2]),
        )
        return Sim3Result(scale, rMat, tVec)
    }

    fun solveRobustUmeyamaSim3(
        src: DoubleArray,
        dst: DoubleArray,
        weights: DoubleArray,
        scaleBounds: DoubleArray = doubleArrayOf(0.02, 50.0),
    ): Sim3Result {
        val n = weights.size
        if (n < 15) return solveWeightedUmeyamaSim3(src, dst, weights, scaleBounds)
        val sim1 = solveWeightedUmeyamaSim3(src, dst, weights, scaleBounds)
        val res = DoubleArray(n)
        for (i in 0 until n) {
            val sx = src[3 * i]; val sy = src[3 * i + 1]; val sz = src[3 * i + 2]
            val ax = sim1.scale * (sim1.r[0][0] * sx + sim1.r[0][1] * sy + sim1.r[0][2] * sz) + sim1.t[0]
            val ay = sim1.scale * (sim1.r[1][0] * sx + sim1.r[1][1] * sy + sim1.r[1][2] * sz) + sim1.t[1]
            val az = sim1.scale * (sim1.r[2][0] * sx + sim1.r[2][1] * sy + sim1.r[2][2] * sz) + sim1.t[2]
            val dx = ax - dst[3 * i]
            val dy = ay - dst[3 * i + 1]
            val dz = az - dst[3 * i + 2]
            res[i] = sqrt(dx * dx + dy * dy + dz * dz)
        }
        val huberScale = max(1.5 * medianOf(res), 1e-4)
        val w2 = DoubleArray(n)
        for (i in 0 until n) {
            val r = res[i] / huberScale
            w2[i] = weights[i] / (1.0 + r * r)
        }
        return solveWeightedUmeyamaSim3(src, dst, w2, scaleBounds)
    }

    // -------------------------------------------------------------------------
    // SpatialHash3D + Smooth Grid Warp + Panoramic Multi-View Fusion
    // -------------------------------------------------------------------------

    private class IntBucket {
        var data = IntArray(8)
        var size = 0
        fun add(v: Int) {
            if (size == data.size) data = data.copyOf(data.size * 2)
            data[size++] = v
        }
    }

    private class SpatialHash3D(val pts: FloatArray, cellSize: Double) {
        val n: Int = pts.size / 3
        private val invCell: Double = 1.0 / max(cellSize, 1e-3)
        private val buckets = HashMap<Long, IntBucket>(n.coerceAtLeast(16))

        init {
            for (i in 0 until n) {
                val ix = floor(pts[3 * i] * invCell).toInt()
                val iy = floor(pts[3 * i + 1] * invCell).toInt()
                val iz = floor(pts[3 * i + 2] * invCell).toInt()
                if (ix < -1000 || ix > 1000 || iy < -1000 || iy > 1000 || iz < -1000 || iz > 1000) continue
                val key = (ix + 1024L) + 2048L * ((iy + 1024L) + 2048L * (iz + 1024L))
                var bucket = buckets[key]
                if (bucket == null) {
                    bucket = IntBucket()
                    buckets[key] = bucket
                }
                bucket.add(i)
            }
        }

        fun nearest(x: Double, y: Double, z: Double, maxRadius: Double): Pair<Int, Double> {
            val ix = floor(x * invCell).toInt()
            val iy = floor(y * invCell).toInt()
            val iz = floor(z * invCell).toInt()
            val steps = kotlin.math.ceil(maxRadius * invCell).toInt().coerceIn(1, 2)
            var bestD2 = maxRadius * maxRadius
            var bestIdx = -1
            for (dz in -steps..steps) {
                val kz = iz + dz + 1024L
                for (dy in -steps..steps) {
                    val kyz = 2048L * (iy + dy + 1024L + 2048L * kz)
                    for (dx in -steps..steps) {
                        val key = (ix + dx + 1024L) + kyz
                        val bucket = buckets[key] ?: continue
                        val arr = bucket.data
                        val bSize = bucket.size
                        for (k in 0 until bSize) {
                            val idx = arr[k]
                            val ex = pts[3 * idx] - x
                            val ey = pts[3 * idx + 1] - y
                            val ez = pts[3 * idx + 2] - z
                            val d2 = ex * ex + ey * ey + ez * ez
                            if (d2 < bestD2) {
                                bestD2 = d2
                                bestIdx = idx
                            }
                        }
                    }
                }
            }
            return Pair(bestIdx, if (bestIdx >= 0) sqrt(bestD2) else Double.POSITIVE_INFINITY)
        }
    }

    fun smoothWarpGrid(
        gridD: FloatArray,
        gridW: FloatArray,
        gh: Int,
        gw: Int,
        sigma: Double = 1.35,
        radius: Int = 2,
    ): FloatArray {
        val kern = DoubleArray(2 * radius + 1) { idx ->
            val r = idx - radius
            exp(-(r * r).toDouble() / (2.0 * sigma * sigma))
        }
        val tmpW = FloatArray(gh * gw)
        val outD = FloatArray(gh * gw * 3)
        val tmpD = FloatArray(gh * gw * 3)

        for (y in 0 until gh) {
            for (x in 0 until gw) {
                var sw = 0.0; var sdx = 0.0; var sdy = 0.0; var sdz = 0.0
                for (k in -radius..radius) {
                    val xx = (x + k).coerceIn(0, gw - 1)
                    val kw = kern[k + radius]
                    val wi = gridW[y * gw + xx].toDouble()
                    if (wi > 0.0) {
                        sw += kw * wi
                        sdx += kw * gridD[3 * (y * gw + xx)]
                        sdy += kw * gridD[3 * (y * gw + xx) + 1]
                        sdz += kw * gridD[3 * (y * gw + xx) + 2]
                    }
                }
                tmpW[y * gw + x] = sw.toFloat()
                tmpD[3 * (y * gw + x)] = sdx.toFloat()
                tmpD[3 * (y * gw + x) + 1] = sdy.toFloat()
                tmpD[3 * (y * gw + x) + 2] = sdz.toFloat()
            }
        }
        for (y in 0 until gh) {
            for (x in 0 until gw) {
                var sw = 0.0; var sdx = 0.0; var sdy = 0.0; var sdz = 0.0
                for (k in -radius..radius) {
                    val yy = (y + k).coerceIn(0, gh - 1)
                    val kw = kern[k + radius]
                    val wi = tmpW[yy * gw + x].toDouble()
                    sw += kw * wi
                    sdx += kw * tmpD[3 * (yy * gw + x)]
                    sdy += kw * tmpD[3 * (yy * gw + x) + 1]
                    sdz += kw * tmpD[3 * (yy * gw + x) + 2]
                }
                if (sw > 1e-5) {
                    outD[3 * (y * gw + x)] = (sdx / sw).toFloat()
                    outD[3 * (y * gw + x) + 1] = (sdy / sw).toFloat()
                    outD[3 * (y * gw + x) + 2] = (sdz / sw).toFloat()
                }
            }
        }
        return outD
    }

    fun sampleGridWarp(smoothD: FloatArray, gh: Int, gw: Int, u: Double, v: Double): DoubleArray {
        val gx = (u * (gw - 1)).coerceIn(0.0, gw - 1.0001)
        val gy = (v * (gh - 1)).coerceIn(0.0, gh - 1.0001)
        val x0 = floor(gx).toInt()
        val y0 = floor(gy).toInt()
        val x1 = min(gw - 1, x0 + 1)
        val y1 = min(gh - 1, y0 + 1)
        val fx = gx - x0
        val fy = gy - y0
        val w00 = (1.0 - fx) * (1.0 - fy)
        val w01 = fx * (1.0 - fy)
        val w10 = (1.0 - fx) * fy
        val w11 = fx * fy
        val i00 = 3 * (y0 * gw + x0)
        val i01 = 3 * (y0 * gw + x1)
        val i10 = 3 * (y1 * gw + x0)
        val i11 = 3 * (y1 * gw + x1)
        return doubleArrayOf(
            w00 * smoothD[i00] + w01 * smoothD[i01] + w10 * smoothD[i10] + w11 * smoothD[i11],
            w00 * smoothD[i00 + 1] + w01 * smoothD[i01 + 1] + w10 * smoothD[i10 + 1] + w11 * smoothD[i11 + 1],
            w00 * smoothD[i00 + 2] + w01 * smoothD[i01 + 2] + w10 * smoothD[i10 + 2] + w11 * smoothD[i11 + 2],
        )
    }

    fun computeYawSpanDeg(rotMatricesGl: List<Array<DoubleArray>>): Double {
        if (rotMatricesGl.size <= 1) return 0.0
        val r0 = rotMatricesGl[0]
        val f0 = doubleArrayOf(-r0[0][2], -r0[1][2], -r0[2][2])
        val right0 = doubleArrayOf(r0[0][0], r0[1][0], r0[2][0])
        val yaws = DoubleArray(rotMatricesGl.size) { idx ->
            val r = rotMatricesGl[idx]
            val f = doubleArrayOf(-r[0][2], -r[1][2], -r[2][2])
            val dotF = f[0] * f0[0] + f[1] * f0[1] + f[2] * f0[2]
            val dotR = f[0] * right0[0] + f[1] * right0[1] + f[2] * right0[2]
            kotlin.math.atan2(dotR, dotF)
        }
        yaws.sort()
        var maxGap = 0.0
        for (i in yaws.indices) {
            val next = if (i + 1 < yaws.size) yaws[i + 1] else yaws[0] + 2.0 * PI
            val gap = next - yaws[i]
            if (gap > maxGap) maxGap = gap
        }
        return (((2.0 * PI - maxGap) * 180.0 / PI) * 100.0).roundToInt() / 100.0
    }

    /**
     * Selects [targetViews] frame indices uniformly across [0, totalFrames - 1].
     * If totalFrames < targetViews, pads trailing slots with the final frame index so LoopViM
     * fixed-batch step shards (S=4 or S=16) can still execute cleanly.
     */
    fun selectLoopViMViewIndices(totalFrames: Int, targetViews: Int): IntArray {
        require(totalFrames > 0 && targetViews > 0) { "totalFrames and targetViews must be > 0" }
        if (totalFrames == targetViews) return IntArray(targetViews) { it }
        if (totalFrames > targetViews) {
            if (targetViews == 1) return intArrayOf(0)
            return IntArray(targetViews) { k ->
                ((k.toDouble() * (totalFrames - 1)) / (targetViews - 1).toDouble()).roundToInt().coerceIn(0, totalFrames - 1)
            }
        }
        return IntArray(targetViews) { k -> min(k, totalFrames - 1) }
    }

    fun runMultiViewFusionPanoramic(
        unprojViews: List<UnprojectedView>,
        poseViews: List<LoopViMPoseView>,
        sampleStep: Int = 5,
        cloudStride: Int = 3,
        svH: Int = SOLV_H,
        svW: Int = SOLV_W,
    ): MultiViewFusionResult {
        val sCount = unprojViews.size
        require(sCount > 0 && poseViews.size == sCount) { "unprojViews and poseViews must match and be non-empty" }

        val confP10 = FloatArray(sCount)
        val confP30 = FloatArray(sCount)
        val confP90 = FloatArray(sCount)
        for (s in 0 until sCount) {
            confP10[s] = percentileOf(poseViews[s].conf, 10.0)
            confP30[s] = percentileOf(poseViews[s].conf, 30.0)
            confP90[s] = percentileOf(poseViews[s].conf, 90.0)
        }

        val simAs = ArrayList<Sim3Result>(sCount)
        val initScales = DoubleArray(sCount)
        for (s in 0 until sCount) {
            val uv = unprojViews[s]
            val sv = poseViews[s]
            val p10 = confP10[s]
            val p30 = confP30[s]
            val confSpan = max((confP90[s] - p10).toDouble(), 1e-4)
            val maxCorresp = ((uv.h + sampleStep - 1) / sampleStep) * ((uv.w + sampleStep - 1) / sampleStep)
            val srcArr = DoubleArray(maxCorresp * 3)
            val dstArr = DoubleArray(maxCorresp * 3)
            val wArr = DoubleArray(maxCorresp)
            var cnt = 0

            var y = 0
            while (y < uv.h) {
                val sy = ((y.toDouble() / max(1, uv.h - 1)) * (svH - 1)).roundToInt().coerceIn(0, svH - 1)
                var x = 0
                while (x < uv.w) {
                    val idxSrc = y * uv.w + x
                    if (uv.validMask[idxSrc].toInt() != 0) {
                        val sx = ((x.toDouble() / max(1, uv.w - 1)) * (svW - 1)).roundToInt().coerceIn(0, svW - 1)
                        val idxS = sy * svW + sx
                        val conf = sv.conf[idxS]
                        if (conf >= p30) {
                            val wx = sv.worldPtsGl[3 * idxS].toDouble()
                            val wy = sv.worldPtsGl[3 * idxS + 1].toDouble()
                            val wz = sv.worldPtsGl[3 * idxS + 2].toDouble()
                            if (wx.isFinite() && wy.isFinite() && wz.isFinite()) {
                                srcArr[3 * cnt] = uv.ptsGridGltf[3 * idxSrc].toDouble()
                                srcArr[3 * cnt + 1] = uv.ptsGridGltf[3 * idxSrc + 1].toDouble()
                                srcArr[3 * cnt + 2] = uv.ptsGridGltf[3 * idxSrc + 2].toDouble()
                                dstArr[3 * cnt] = wx
                                dstArr[3 * cnt + 1] = wy
                                dstArr[3 * cnt + 2] = wz
                                wArr[cnt] = ((conf - p10) / confSpan).coerceIn(0.15, 1.0)
                                cnt++
                            }
                        }
                    }
                    x += sampleStep
                }
                y += sampleStep
            }
            val simA = solveRobustUmeyamaSim3(
                srcArr.copyOf(cnt * 3),
                dstArr.copyOf(cnt * 3),
                wArr.copyOf(cnt),
                doubleArrayOf(0.05, 50.0),
            )
            simAs.add(simA)
            initScales[s] = simA.scale
        }

        val globalMetricScale = 1.0 / max(medianOf(initScales), 1e-4)
        val fwds = Array(sCount) { s ->
            val r = simAs[s].r
            val vx = -r[0][2]
            val vy = -r[1][2]
            val vz = -r[2][2]
            val vn = sqrt(vx * vx + vy * vy + vz * vz).let { if (it > 0.0) it else 1.0 }
            doubleArrayOf(vx / vn, vy / vn, vz / vn)
        }

        // Greedy max-overlap registration order starting at view 0
        val order = IntArray(sCount)
        val visited = BooleanArray(sCount)
        order[0] = 0
        visited[0] = true
        for (step in 1 until sCount) {
            var bestU = -1
            var bestDot = Double.NEGATIVE_INFINITY
            for (u in 0 until sCount) {
                if (visited[u]) continue
                var maxDotA = Double.NEGATIVE_INFINITY
                for (ai in 0 until step) {
                    val a = order[ai]
                    val d = fwds[u][0] * fwds[a][0] + fwds[u][1] * fwds[a][1] + fwds[u][2] * fwds[a][2]
                    if (d > maxDotA) maxDotA = d
                }
                if (maxDotA > bestDot) {
                    bestDot = maxDotA
                    bestU = u
                }
            }
            order[step] = bestU
            visited[bestU] = true
        }

        val anchorPts = ArrayList<Float>(sCount * 6000)
        var hash: SpatialHash3D? = null
        var ovRad = 0.6
        val gh = 18
        val gw = 24
        val viewTransforms = arrayOfNulls<ViewTransform>(sCount)
        val effCvXforms = arrayOfNulls<EffCvTransform>(sCount)
        val dAList = ArrayList<Double>(sCount)
        val dBList = ArrayList<Double>(sCount)
        val dCList = ArrayList<Double>(sCount)

        for (stepIdx in order.indices) {
            val s = order[stepIdx]
            val uv = unprojViews[s]
            val simA = simAs[s]
            var sTot = simA.scale * globalMetricScale
            var tTot = doubleArrayOf(
                simA.t[0] * globalMetricScale,
                simA.t[1] * globalMetricScale,
                simA.t[2] * globalMetricScale,
            )
            var rTot = Array(3) { r -> DoubleArray(3) { c -> simA.r[r][c] } }
            var viewSmoothD: FloatArray? = null

            val nTotal = uv.ptsCamGltf.size / 3
            val nSub = (nTotal + cloudStride - 1) / cloudStride
            val posCur = FloatArray(nSub * 3)
            val subUvs = FloatArray(nSub * 2)
            var outI = 0
            var i = 0
            while (i < nTotal) {
                val px = uv.ptsCamGltf[3 * i].toDouble()
                val py = uv.ptsCamGltf[3 * i + 1].toDouble()
                val pz = uv.ptsCamGltf[3 * i + 2].toDouble()
                posCur[3 * outI] = (sTot * (rTot[0][0] * px + rTot[0][1] * py + rTot[0][2] * pz) + tTot[0]).toFloat()
                posCur[3 * outI + 1] = (sTot * (rTot[1][0] * px + rTot[1][1] * py + rTot[1][2] * pz) + tTot[1]).toFloat()
                posCur[3 * outI + 2] = (sTot * (rTot[2][0] * px + rTot[2][1] * py + rTot[2][2] * pz) + tTot[2]).toFloat()
                subUvs[2 * outI] = uv.uvs[2 * i]
                subUvs[2 * outI + 1] = uv.uvs[2 * i + 1]
                outI++
                i += cloudStride
            }

            val evalStride = max(1, nSub / 2200)
            if (stepIdx == 0) {
                val aStride = max(1, nSub / 4500)
                val maxA = (nSub + aStride - 1) / aStride
                val xs = DoubleArray(maxA)
                val ys = DoubleArray(maxA)
                val zs = DoubleArray(maxA)
                var aCnt = 0
                var k = 0
                while (k < nSub) {
                    val px = posCur[3 * k]
                    val py = posCur[3 * k + 1]
                    val pz = posCur[3 * k + 2]
                    anchorPts.add(px); anchorPts.add(py); anchorPts.add(pz)
                    xs[aCnt] = px.toDouble(); ys[aCnt] = py.toDouble(); zs[aCnt] = pz.toDouble()
                    aCnt++
                    k += aStride
                }
                if (aCnt > 0) {
                    val mx = medianOf(xs, aCnt)
                    val my = medianOf(ys, aCnt)
                    val mz = medianOf(zs, aCnt)
                    val rads = DoubleArray(aCnt) { idx ->
                        val dx = xs[idx] - mx; val dy = ys[idx] - my; val dz = zs[idx] - mz
                        sqrt(dx * dx + dy * dy + dz * dz)
                    }
                    val sceneSpan = max(0.15, percentileOf(rads, aCnt, 90.0))
                    ovRad = max(0.14 * sceneSpan, if (sceneSpan < 1.5) 0.035 else 0.35)
                }
                hash = SpatialHash3D(anchorPts.toFloatArray(), ovRad)
            } else {
                val activeHash = hash!!
                fun measureErr(arr: FloatArray): Double {
                    val evalMax = (nSub + evalStride - 1) / evalStride
                    val inl = DoubleArray(evalMax)
                    val all = DoubleArray(evalMax)
                    var inlCnt = 0
                    var allCnt = 0
                    var k = 0
                    while (k < nSub) {
                        val (nnIdx, nnDist) = activeHash.nearest(
                            arr[3 * k].toDouble(),
                            arr[3 * k + 1].toDouble(),
                            arr[3 * k + 2].toDouble(),
                            ovRad * 1.8,
                        )
                        if (nnIdx >= 0) {
                            all[allCnt++] = nnDist
                            if (nnDist < ovRad) inl[inlCnt++] = nnDist
                        }
                        k += evalStride
                    }
                    return when {
                        inlCnt >= 20 -> medianOf(inl, inlCnt) * 100.0
                        allCnt > 0 -> medianOf(all, allCnt) * 100.0
                        else -> ovRad * 100.0
                    }
                }

                dAList.add(measureErr(posCur))
                val evalMax = (nSub + evalStride - 1) / evalStride
                val srcB = DoubleArray(evalMax * 3)
                val dstB = DoubleArray(evalMax * 3)
                val wB = DoubleArray(evalMax)

                for (mult in doubleArrayOf(1.8, 1.4, 1.15, 0.95, 0.80, 0.65)) {
                    val radCur = ovRad * mult
                    var bCnt = 0
                    var k = 0
                    while (k < nSub) {
                        val px = posCur[3 * k].toDouble()
                        val py = posCur[3 * k + 1].toDouble()
                        val pz = posCur[3 * k + 2].toDouble()
                        val (nnIdx, nnDist) = activeHash.nearest(px, py, pz, radCur)
                        if (nnIdx >= 0 && nnDist < radCur) {
                            srcB[3 * bCnt] = px; srcB[3 * bCnt + 1] = py; srcB[3 * bCnt + 2] = pz
                            dstB[3 * bCnt] = activeHash.pts[3 * nnIdx].toDouble()
                            dstB[3 * bCnt + 1] = activeHash.pts[3 * nnIdx + 1].toDouble()
                            dstB[3 * bCnt + 2] = activeHash.pts[3 * nnIdx + 2].toDouble()
                            val rNorm = nnDist / (0.35 * radCur)
                            wB[bCnt] = 1.0 / sqrt(1.0 + rNorm * rNorm)
                            bCnt++
                        }
                        k += evalStride
                    }
                    if (bCnt >= 60) {
                        val su = solveWeightedUmeyamaSim3(
                            srcB.copyOf(bCnt * 3),
                            dstB.copyOf(bCnt * 3),
                            wB.copyOf(bCnt),
                            doubleArrayOf(0.70, 1.45),
                        )
                        val tr = (0.5 * (su.r[0][0] + su.r[1][1] + su.r[2][2] - 1.0)).coerceIn(-1.0, 1.0)
                        val angDeg = (acos(tr) * 180.0) / PI
                        if (su.scale in 0.82..1.22 && angDeg <= 8.0) {
                            sTot *= su.scale
                            rTot = mulMat3(su.r, rTot)
                            tTot = doubleArrayOf(
                                su.scale * (su.r[0][0] * tTot[0] + su.r[0][1] * tTot[1] + su.r[0][2] * tTot[2]) + su.t[0],
                                su.scale * (su.r[1][0] * tTot[0] + su.r[1][1] * tTot[1] + su.r[1][2] * tTot[2]) + su.t[1],
                                su.scale * (su.r[2][0] * tTot[0] + su.r[2][1] * tTot[1] + su.r[2][2] * tTot[2]) + su.t[2],
                            )
                            for (p in 0 until nSub) {
                                val px = posCur[3 * p].toDouble()
                                val py = posCur[3 * p + 1].toDouble()
                                val pz = posCur[3 * p + 2].toDouble()
                                posCur[3 * p] = (su.scale * (su.r[0][0] * px + su.r[0][1] * py + su.r[0][2] * pz) + su.t[0]).toFloat()
                                posCur[3 * p + 1] = (su.scale * (su.r[1][0] * px + su.r[1][1] * py + su.r[1][2] * pz) + su.t[1]).toFloat()
                                posCur[3 * p + 2] = (su.scale * (su.r[2][0] * px + su.r[2][1] * py + su.r[2][2] * pz) + su.t[2]).toFloat()
                            }
                        }
                    }
                }
                dBList.add(measureErr(posCur))

                val gridD = FloatArray(gh * gw * 3)
                val gridW = FloatArray(gh * gw)
                val warpStride = max(1, nSub / 8000)
                val radC = ovRad * 1.15
                var corrC = 0
                var k = 0
                while (k < nSub) {
                    val px = posCur[3 * k].toDouble()
                    val py = posCur[3 * k + 1].toDouble()
                    val pz = posCur[3 * k + 2].toDouble()
                    val (nnIdx, nnDist) = activeHash.nearest(px, py, pz, radC)
                    if (nnIdx >= 0 && nnDist < radC) {
                        corrC++
                        val rNorm = nnDist / (0.35 * ovRad)
                        val w = 1.0 / sqrt(1.0 + rNorm * rNorm)
                        val gx = (subUvs[2 * k] * (gw - 1)).roundToInt().coerceIn(0, gw - 1)
                        val gy = (subUvs[2 * k + 1] * (gh - 1)).roundToInt().coerceIn(0, gh - 1)
                        val cell = gy * gw + gx
                        gridD[3 * cell] += ((activeHash.pts[3 * nnIdx] - px) * w).toFloat()
                        gridD[3 * cell + 1] += ((activeHash.pts[3 * nnIdx + 1] - py) * w).toFloat()
                        gridD[3 * cell + 2] += ((activeHash.pts[3 * nnIdx + 2] - pz) * w).toFloat()
                        gridW[cell] += w.toFloat()
                    }
                    k += warpStride
                }
                if (corrC >= 40) {
                    val smoothD = smoothWarpGrid(gridD, gridW, gh, gw, 1.35, 2)
                    viewSmoothD = smoothD
                    for (p in 0 until nSub) {
                        val warp = sampleGridWarp(smoothD, gh, gw, subUvs[2 * p].toDouble(), subUvs[2 * p + 1].toDouble())
                        posCur[3 * p] += warp[0].toFloat()
                        posCur[3 * p + 1] += warp[1].toFloat()
                        posCur[3 * p + 2] += warp[2].toFloat()
                    }
                }
                dCList.add(measureErr(posCur))

                if (stepIdx < order.size - 1) {
                    val addStride = max(1, nSub / 1800)
                    var ak = 0
                    while (ak < nSub) {
                        anchorPts.add(posCur[3 * ak]); anchorPts.add(posCur[3 * ak + 1]); anchorPts.add(posCur[3 * ak + 2])
                        ak += addStride
                    }
                    hash = SpatialHash3D(anchorPts.toFloatArray(), ovRad)
                }
            }

            viewTransforms[s] = ViewTransform(sTot, rTot, tTot, viewSmoothD, gh, gw)
            val (rCv, tCv) = c2wCvToGltf3x3(rTot, tTot)
            effCvXforms[s] = EffCvTransform(sTot, rCv, tCv)
        }

        val vtArray = Array(sCount) { viewTransforms[it]!! }
        val effArray = Array(sCount) { effCvXforms[it]!! }
        val rMatsGl = vtArray.map { it.rTot }
        fun round2(v: Double): Double = (v * 100.0).roundToInt() / 100.0

        return MultiViewFusionResult(
            viewTransforms = vtArray,
            effCvXforms = effArray,
            registrationOrder = order,
            globalMetricScale = globalMetricScale,
            yawSpanDeg = computeYawSpanDeg(rMatsGl),
            stageAMedianCm = if (dAList.isNotEmpty()) round2(medianOf(dAList.toDoubleArray())) else 0.0,
            stageBMedianCm = if (dBList.isNotEmpty()) round2(medianOf(dBList.toDoubleArray())) else 0.0,
            stageCMedianCm = if (dCList.isNotEmpty()) round2(medianOf(dCList.toDoubleArray())) else 0.0,
        )
    }

    // -------------------------------------------------------------------------
    // Dual-Tier Radiometric Thermal Mesh Fusion (Multi-View & Single-View)
    // -------------------------------------------------------------------------

    fun fuseDualTierThermalMesh(
        unprojViews: List<UnprojectedView>,
        fusionRes: MultiViewFusionResult,
        rawTempsAll: List<FloatArray>?,
        meshStride: Int = 2,
        enableF3: Boolean = true,
        panoCrop: Boolean = true,
        rgbCalib: RgbCalibration = RgbCalibration(),
        baseCalib: DepthF2Calibration = DepthF2Calibration(),
    ): FusedThermalMeshResult {
        val sCount = unprojViews.size
        val dist4 = baseCalib.dist4
        val k1 = if (dist4.size > 0) dist4[0] else 0.0
        val k2 = if (dist4.size > 1) dist4[1] else 0.0
        val p1 = if (dist4.size > 2) dist4[2] else 0.0
        val p2 = if (dist4.size > 3) dist4[3] else 0.0

        val ptsCalAll = Array(sCount) { FloatArray(0) }
        val fMogeAll = DoubleArray(sCount)
        val fRgbEffAll = DoubleArray(sCount)
        for (i in 0 until sCount) {
            val cal = calibrateMogePtsToRgbRays(
                ptsCv = unprojViews[i].ptsGridCv,
                validMask = unprojViews[i].validMask,
                h = unprojViews[i].h,
                w = unprojViews[i].w,
                rgbCalib = rgbCalib,
            )
            ptsCalAll[i] = cal.ptsCal
            fMogeAll[i] = cal.fMoge
            fRgbEffAll[i] = cal.fRgbEff
        }

        val hasThermal = rawTempsAll != null && rawTempsAll.size == sCount
        val perViewP9 = if (enableF3 && hasThermal) {
            optimizeF3PerViewRot(
                ptsCalAll = ptsCalAll,
                validMasks = Array(sCount) { unprojViews[it].validMask },
                rgbU8All = Array(sCount) { unprojViews[it].rgbU8 },
                rawTempsAll = rawTempsAll.toTypedArray(),
                baseP9 = baseCalib.params9,
                dist4 = dist4,
                h = unprojViews[0].h,
                w = unprojViews[0].w,
            ).perViewP9
        } else {
            Array(sCount) { baseCalib.params9.copyOf() }
        }

        // 1. Build structured-grid fused mesh per view
        val viewPos = ArrayList<FloatArray>(sCount)
        val viewNrm = ArrayList<FloatArray>(sCount)
        val viewColRgb = ArrayList<ByteArray>(sCount)
        val viewFaces = ArrayList<IntArray>(sCount)
        val viewGridVertMap = ArrayList<IntArray>(sCount)
        val viewBounds = IntArray(sCount + 1)
        var vertOffset = 0

        for (s in 0 until sCount) {
            val uv = unprojViews[s]
            val tr = fusionRes.viewTransforms[s]
            val ghS = (uv.h + meshStride - 1) / meshStride
            val gwS = (uv.w + meshStride - 1) / meshStride
            val gridN = ghS * gwS
            val gPos = FloatArray(gridN * 3)
            val gCol = ByteArray(gridN * 3)
            val gOk = ByteArray(gridN)
            val depths = FloatArray(gridN)
            var depthCnt = 0

            for (r in 0 until ghS) {
                val y = r * meshStride
                val vNorm = y.toDouble() / max(1, uv.h - 1).toDouble()
                for (c in 0 until gwS) {
                    val x = c * meshStride
                    val uNorm = x.toDouble() / max(1, uv.w - 1).toDouble()
                    val srcIdx = y * uv.w + x
                    val gIdx = r * gwS + c
                    if (uv.validMask[srcIdx].toInt() == 0) continue
                    val d = uv.depthSafe[srcIdx]
                    val px = uv.ptsGridGltf[3 * srcIdx].toDouble()
                    val py = uv.ptsGridGltf[3 * srcIdx + 1].toDouble()
                    val pz = uv.ptsGridGltf[3 * srcIdx + 2].toDouble()
                    var wx = tr.sTot * (tr.rTot[0][0] * px + tr.rTot[0][1] * py + tr.rTot[0][2] * pz) + tr.tTot[0]
                    var wy = tr.sTot * (tr.rTot[1][0] * px + tr.rTot[1][1] * py + tr.rTot[1][2] * pz) + tr.tTot[1]
                    var wz = tr.sTot * (tr.rTot[2][0] * px + tr.rTot[2][1] * py + tr.rTot[2][2] * pz) + tr.tTot[2]
                    if (tr.smoothD != null) {
                        val warp = sampleGridWarp(tr.smoothD, tr.gh, tr.gw, uNorm, vNorm)
                        wx += warp[0]; wy += warp[1]; wz += warp[2]
                    }
                    if (panoCrop && (hypot(wx, wz) > PANO_R_MAX_M || wy < PANO_Y_MIN_M || wy > PANO_Y_MAX_M)) continue
                    gPos[3 * gIdx] = wx.toFloat()
                    gPos[3 * gIdx + 1] = wy.toFloat()
                    gPos[3 * gIdx + 2] = wz.toFloat()
                    gCol[3 * gIdx] = uv.rgbU8[3 * srcIdx]
                    gCol[3 * gIdx + 1] = uv.rgbU8[3 * srcIdx + 1]
                    gCol[3 * gIdx + 2] = uv.rgbU8[3 * srcIdx + 2]
                    gOk[gIdx] = 1
                    depths[depthCnt++] = d
                }
            }

            val medD = medianOf(depths, depthCnt) * abs(tr.sTot)
            val jumpMax = max(0.02, (0.032 + 0.005 * meshStride) * medD)
            val rawTris = IntArray((ghS - 1).coerceAtLeast(0) * (gwS - 1).coerceAtLeast(0) * 6)
            var rawTriLen = 0
            val used = ByteArray(gridN)

            fun edgeDist(a: Int, b: Int): Double {
                val dx = (gPos[3 * b] - gPos[3 * a]).toDouble()
                val dy = (gPos[3 * b + 1] - gPos[3 * a + 1]).toDouble()
                val dz = (gPos[3 * b + 2] - gPos[3 * a + 2]).toDouble()
                return sqrt(dx * dx + dy * dy + dz * dz)
            }

            for (r in 0 until ghS - 1) {
                for (c in 0 until gwS - 1) {
                    val i00 = r * gwS + c
                    val i01 = i00 + 1
                    val i10 = i00 + gwS
                    val i11 = i10 + 1
                    if (gOk[i00].toInt() == 0 || gOk[i01].toInt() == 0 || gOk[i10].toInt() == 0 || gOk[i11].toInt() == 0) continue
                    val maxE = maxOf(
                        edgeDist(i00, i01),
                        edgeDist(i10, i11),
                        edgeDist(i00, i10),
                        edgeDist(i01, i11),
                        edgeDist(i00, i11),
                        edgeDist(i01, i10),
                    )
                    if (!(maxE > 1e-7 && maxE <= jumpMax)) continue
                    rawTris[rawTriLen++] = i00; rawTris[rawTriLen++] = i10; rawTris[rawTriLen++] = i01
                    rawTris[rawTriLen++] = i01; rawTris[rawTriLen++] = i10; rawTris[rawTriLen++] = i11
                    used[i00] = 1; used[i01] = 1; used[i10] = 1; used[i11] = 1
                }
            }

            val remap = IntArray(gridN) { -1 }
            var vc = 0
            for (i in 0 until gridN) {
                if (used[i].toInt() != 0) remap[i] = vc++
            }
            val pArr = FloatArray(vc * 3)
            val cArr = ByteArray(vc * 3)
            val srcMap = IntArray(vc)
            for (r in 0 until ghS) {
                for (c in 0 until gwS) {
                    val i = r * gwS + c
                    val v = remap[i]
                    if (v < 0) continue
                    pArr[3 * v] = gPos[3 * i]; pArr[3 * v + 1] = gPos[3 * i + 1]; pArr[3 * v + 2] = gPos[3 * i + 2]
                    cArr[3 * v] = gCol[3 * i]; cArr[3 * v + 1] = gCol[3 * i + 1]; cArr[3 * v + 2] = gCol[3 * i + 2]
                    srcMap[v] = (r * meshStride) * uv.w + (c * meshStride)
                }
            }
            val fArr = IntArray(rawTriLen)
            for (t in 0 until rawTriLen) fArr[t] = remap[rawTris[t]] + vertOffset

            val nAcc = DoubleArray(vc * 3)
            var t = 0
            while (t < rawTriLen) {
                val a = remap[rawTris[t]]
                val b = remap[rawTris[t + 1]]
                val c = remap[rawTris[t + 2]]
                val abx = (pArr[3 * b] - pArr[3 * a]).toDouble()
                val aby = (pArr[3 * b + 1] - pArr[3 * a + 1]).toDouble()
                val abz = (pArr[3 * b + 2] - pArr[3 * a + 2]).toDouble()
                val acx = (pArr[3 * c] - pArr[3 * a]).toDouble()
                val acy = (pArr[3 * c + 1] - pArr[3 * a + 1]).toDouble()
                val acz = (pArr[3 * c + 2] - pArr[3 * a + 2]).toDouble()
                val fx = aby * acz - abz * acy
                val fy = abz * acx - abx * acz
                val fz = abx * acy - aby * acx
                nAcc[3 * a] += fx; nAcc[3 * a + 1] += fy; nAcc[3 * a + 2] += fz
                nAcc[3 * b] += fx; nAcc[3 * b + 1] += fy; nAcc[3 * b + 2] += fz
                nAcc[3 * c] += fx; nAcc[3 * c + 1] += fy; nAcc[3 * c + 2] += fz
                t += 3
            }
            val nArr = FloatArray(vc * 3)
            for (v in 0 until vc) {
                var nx = nAcc[3 * v]; var ny = nAcc[3 * v + 1]; var nz = nAcc[3 * v + 2]
                val nl = sqrt(nx * nx + ny * ny + nz * nz).let { if (it > 0.0) it else 1.0 }
                nx /= nl; ny /= nl; nz /= nl
                if (nx * (tr.tTot[0] - pArr[3 * v]) + ny * (tr.tTot[1] - pArr[3 * v + 1]) + nz * (tr.tTot[2] - pArr[3 * v + 2]) < 0.0) {
                    nx = -nx; ny = -ny; nz = -nz
                }
                nArr[3 * v] = nx.toFloat()
                nArr[3 * v + 1] = ny.toFloat()
                nArr[3 * v + 2] = nz.toFloat()
            }

            viewPos.add(pArr)
            viewNrm.add(nArr)
            viewColRgb.add(cArr)
            viewFaces.add(fArr)
            viewGridVertMap.add(srcMap)
            vertOffset += vc
            viewBounds[s + 1] = vertOffset
        }

        val totalVerts = vertOffset
        val positions = FloatArray(totalVerts * 3)
        val normals = FloatArray(totalVerts * 3)
        val colorsRgbU8 = ByteArray(totalVerts * 3)
        val totalIdx = viewFaces.sumOf { it.size }
        val indicesRgb = IntArray(totalIdx)
        var pOff = 0
        var iOff = 0
        for (s in 0 until sCount) {
            val vp = viewPos[s]
            val vn = viewNrm[s]
            val vc = viewColRgb[s]
            val vf = viewFaces[s]
            vp.copyInto(positions, pOff * 3)
            vn.copyInto(normals, pOff * 3)
            vc.copyInto(colorsRgbU8, pOff * 3)
            vf.copyInto(indicesRgb, iOff)
            pOff += vp.size / 3
            iOff += vf.size
        }

        // 2. Dual-Tier Focal-Harmonized Radiometric Thermal Fusion
        val tempC = FloatArray(totalVerts) { Float.NaN }
        val crossTSum = DoubleArray(totalVerts)
        val crossWSum = DoubleArray(totalVerts)
        val dtDiffs = ArrayList<Double>()
        var coveragePct = 0.0
        var tLo = 20.0
        var tHi = 45.0

        if (hasThermal) {
            val rawTemps = rawTempsAll
            val ownZbufs = ArrayList<FloatArray>(sCount)
            for (i in 0 until sCount) {
                val p9 = perViewP9[i]
                val fTh = p9[0]; val cxTh = p9[1]; val cyTh = p9[2]
                val rRig = eulerRotMat(p9[3], p9[4], p9[5])
                val r00 = rRig[0][0]; val r01 = rRig[0][1]; val r02 = rRig[0][2]
                val r10 = rRig[1][0]; val r11 = rRig[1][1]; val r12 = rRig[1][2]
                val r20 = rRig[2][0]; val r21 = rRig[2][1]; val r22 = rRig[2][2]
                val tx = p9[6]; val ty = p9[7]; val tz = p9[8]
                val ptsCal = ptsCalAll[i]
                val uvH = unprojViews[i].h
                val uvW = unprojViews[i].w
                val validMask = unprojViews[i].validMask

                val zb = FloatArray(RAW_PIXELS) { 1e6f }
                val uArr = FloatArray(uvH * uvW) { -10f }
                val vArr = FloatArray(uvH * uvW) { -10f }
                val zThArr = FloatArray(uvH * uvW) { 1e6f }
                val fovFlag = ByteArray(uvH * uvW)

                for (p in 0 until uvH * uvW) {
                    if (validMask[p].toInt() == 0) continue
                    val pz = ptsCal[3 * p + 2].toDouble()
                    if (pz <= 0.08) continue
                    val px = ptsCal[3 * p].toDouble()
                    val py = ptsCal[3 * p + 1].toDouble()
                    val prz = r20 * px + r21 * py + r22 * pz
                    if (prz <= 0.08) continue
                    val ptz = prz + tz
                    if (ptz <= 0.08) continue
                    val ptx = r00 * px + r01 * py + r02 * pz + tx
                    val pty = r10 * px + r11 * py + r12 * pz + ty
                    val xn = ptx / ptz
                    val yn = pty / ptz
                    val r2 = xn * xn + yn * yn
                    if (r2 > 0.65) continue
                    val rad = 1.0 + k1 * r2 + k2 * r2 * r2
                    val xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
                    val yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
                    val u = fTh * xd + cxTh
                    val v = fTh * yd + cyTh
                    if (u < 0.5 || u > RAW_W - 1.5 || v < 0.5 || v > RAW_H - 1.5) continue

                    uArr[p] = u.toFloat()
                    vArr[p] = v.toFloat()
                    zThArr[p] = ptz.toFloat()
                    fovFlag[p] = 1
                    val ui = u.roundToInt().coerceIn(0, RAW_W - 1)
                    val vi = v.roundToInt().coerceIn(0, RAW_H - 1)
                    val zbIdx = vi * RAW_W + ui
                    if (ptz < zb[zbIdx]) zb[zbIdx] = ptz.toFloat()
                }

                val zbMin = erodeMin3x3(zb, RAW_H, RAW_W)
                val a = viewBounds[i]
                val b = viewBounds[i + 1]
                val srcMap = viewGridVertMap[i]
                for (v in a until b) {
                    val sp = srcMap[v - a]
                    if (fovFlag[sp].toInt() == 0) continue
                    val ui = uArr[sp].roundToInt().coerceIn(0, RAW_W - 1)
                    val vi = vArr[sp].roundToInt().coerceIn(0, RAW_H - 1)
                    if (zThArr[sp] <= zbMin[vi * RAW_W + ui] * 1.15f + 0.12f) {
                        tempC[v] = bilinearSample(rawTemps[i], RAW_H, RAW_W, uArr[sp].toDouble(), vArr[sp].toDouble())
                    }
                }

                val zbWorld = FloatArray(RAW_PIXELS)
                val si = fusionRes.effCvXforms[i].s.toFloat()
                for (q in 0 until RAW_PIXELS) {
                    zbWorld[q] = if (zbMin[q] < 1e5f) zbMin[q] * si else 1e6f
                }
                ownZbufs.add(zbWorld)
            }

            // Tier-2 cross-view projection (only runs if S > 1)
            if (sCount > 1) {
                for (j in 0 until sCount) {
                    val eff = fusionRes.effCvXforms[j]
                    val sj = eff.s
                    val rt = transpose3(eff.rCv)
                    val tcvJ = eff.tCv
                    val p9 = perViewP9[j]
                    val fTh = p9[0]; val cxTh = p9[1]; val cyTh = p9[2]
                    val rRig = eulerRotMat(p9[3], p9[4], p9[5])
                    val rr00 = rRig[0][0]; val rr01 = rRig[0][1]; val rr02 = rRig[0][2]
                    val rr10 = rRig[1][0]; val rr11 = rRig[1][1]; val rr12 = rRig[1][2]
                    val rr20 = rRig[2][0]; val rr21 = rRig[2][1]; val rr22 = rRig[2][2]
                    val tx = p9[6]; val ty = p9[7]; val tz = p9[8]
                    val focalScale = fRgbEffAll[j] / fMogeAll[j]
                    val zbJ = ownZbufs[j]

                    for (v in 0 until totalVerts) {
                        val vcx = positions[3 * v].toDouble() - tcvJ[0]
                        val vcy = -positions[3 * v + 1].toDouble() - tcvJ[1]
                        val vcz = -positions[3 * v + 2].toDouble() - tcvJ[2]
                        val mx = (rt[0][0] * vcx + rt[0][1] * vcy + rt[0][2] * vcz) / sj
                        val my = (rt[1][0] * vcx + rt[1][1] * vcy + rt[1][2] * vcz) / sj
                        val mz = ((rt[2][0] * vcx + rt[2][1] * vcy + rt[2][2] * vcz) / sj) * focalScale
                        if (mz <= 0.15) continue
                        val ptx = rr00 * mx + rr01 * my + rr02 * mz + tx
                        val pty = rr10 * mx + rr11 * my + rr12 * mz + ty
                        val ptz = rr20 * mx + rr21 * my + rr22 * mz + tz
                        if (ptz <= 0.15) continue
                        val xn = ptx / ptz
                        val yn = pty / ptz
                        val r2 = xn * xn + yn * yn
                        if (r2 > 0.65) continue
                        val rad = 1.0 + k1 * r2 + k2 * r2 * r2
                        val xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
                        val yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
                        val u = fTh * xd + cxTh
                        val vv = fTh * yd + cyTh
                        if (u < 0.5 || u > RAW_W - 1.5 || vv < 0.5 || vv > RAW_H - 1.5) continue
                        val ui = u.roundToInt().coerceIn(0, RAW_W - 1)
                        val vi = vv.roundToInt().coerceIn(0, RAW_H - 1)
                        val zb = zbJ[vi * RAW_W + ui]
                        val zWorld = ptz * sj
                        if (!(zb < 1e5f && zWorld <= zb * 1.22 + 0.40)) continue

                        val tSamp = bilinearSample(rawTemps[j], RAW_H, RAW_W, u, vv)
                        if (tempC[v].isFinite() && (v < viewBounds[j] || v >= viewBounds[j + 1])) {
                            dtDiffs.add(abs(tSamp - tempC[v]).toDouble())
                        }
                        val rc2x = (u - 128.0) / 128.0
                        val rc2y = (vv - 96.0) / 96.0
                        val w = exp(-1.5 * (rc2x * rc2x + rc2y * rc2y)) / max(zWorld, 1.0)
                        crossTSum[v] += tSamp * w
                        crossWSum[v] += w
                    }
                }
            }

            val validTemps = FloatArray(totalVerts)
            var validCnt = 0
            for (v in 0 until totalVerts) {
                if (!tempC[v].isFinite() && crossWSum[v] > 0.0) {
                    tempC[v] = (crossTSum[v] / crossWSum[v]).toFloat()
                }
                if (tempC[v].isFinite()) validTemps[validCnt++] = tempC[v]
            }
            coveragePct = (((validCnt.toDouble() / max(totalVerts, 1).toDouble()) * 100.0) * 100.0).roundToInt() / 100.0
            if (validCnt > 0) {
                val sliced = validTemps.copyOf(validCnt)
                tLo = percentileOf(sliced, 2.0).toDouble()
                tHi = percentileOf(sliced, 98.0).toDouble()
                if (tHi <= tLo + 0.2) tHi = tLo + 0.5
            }
        }

        val colorsThermalU8 = applyIronbowWhiteBg(tempC, tLo, tHi)
        val colorsFusedU8 = ByteArray(totalVerts * 3)
        for (v in 0 until totalVerts) {
            if (tempC[v].isFinite()) {
                colorsFusedU8[3 * v] = colorsThermalU8[3 * v]
                colorsFusedU8[3 * v + 1] = colorsThermalU8[3 * v + 1]
                colorsFusedU8[3 * v + 2] = colorsThermalU8[3 * v + 2]
            } else {
                colorsFusedU8[3 * v] = colorsRgbU8[3 * v]
                colorsFusedU8[3 * v + 1] = colorsRgbU8[3 * v + 1]
                colorsFusedU8[3 * v + 2] = colorsRgbU8[3 * v + 2]
            }
        }

        // 3. Strictly filter 0%-grey Thermal-Only submesh (all 3 vertices must have finite tempC)
        val thFacesTmp = IntArray(indicesRgb.size)
        var thFaceLen = 0
        var tIdx = 0
        while (tIdx < indicesRgb.size) {
            val a = indicesRgb[tIdx]
            val b = indicesRgb[tIdx + 1]
            val c = indicesRgb[tIdx + 2]
            if (tempC[a].isFinite() && tempC[b].isFinite() && tempC[c].isFinite()) {
                thFacesTmp[thFaceLen++] = a
                thFacesTmp[thFaceLen++] = b
                thFacesTmp[thFaceLen++] = c
            }
            tIdx += 3
        }

        val usedTh = IntArray(totalVerts) { -1 }
        var thVertCount = 0
        for (k in 0 until thFaceLen) {
            val vi = thFacesTmp[k]
            if (usedTh[vi] < 0) usedTh[vi] = thVertCount++
        }
        val thOnlyPositions = FloatArray(thVertCount * 3)
        val thOnlyNormals = FloatArray(thVertCount * 3)
        val thOnlyColorsU8 = ByteArray(thVertCount * 3)
        for (v in 0 until totalVerts) {
            val tv = usedTh[v]
            if (tv < 0) continue
            thOnlyPositions[3 * tv] = positions[3 * v]
            thOnlyPositions[3 * tv + 1] = positions[3 * v + 1]
            thOnlyPositions[3 * tv + 2] = positions[3 * v + 2]
            thOnlyNormals[3 * tv] = normals[3 * v]
            thOnlyNormals[3 * tv + 1] = normals[3 * v + 1]
            thOnlyNormals[3 * tv + 2] = normals[3 * v + 2]
            thOnlyColorsU8[3 * tv] = colorsThermalU8[3 * v]
            thOnlyColorsU8[3 * tv + 1] = colorsThermalU8[3 * v + 1]
            thOnlyColorsU8[3 * tv + 2] = colorsThermalU8[3 * v + 2]
        }
        val thOnlyIndices = IntArray(thFaceLen) { k -> usedTh[thFacesTmp[k]] }

        fun round2(v: Double): Double = (v * 100.0).roundToInt() / 100.0
        val medAbsDt = if (dtDiffs.isNotEmpty()) round2(medianOf(dtDiffs.toDoubleArray())) else null

        return FusedThermalMeshResult(
            positions = positions,
            normals = normals,
            colorsRgbU8 = colorsRgbU8,
            colorsFusedU8 = colorsFusedU8,
            colorsThermalU8 = colorsThermalU8,
            indicesRgb = indicesRgb,
            tempC = tempC,
            thOnlyPositions = thOnlyPositions,
            thOnlyNormals = thOnlyNormals,
            thOnlyColorsU8 = thOnlyColorsU8,
            thOnlyIndices = thOnlyIndices,
            stats = FusionThermalStats(
                vertexCount = totalVerts,
                triCountRgb = indicesRgb.size / 3,
                thOnlyVertCount = thVertCount,
                triCountThOnly = thOnlyIndices.size / 3,
                coveragePct = coveragePct,
                medianAbsDt = medAbsDt,
                tLo = round2(tLo),
                tHi = round2(tHi),
            ),
        )
    }

    /**
     * Calibrated single-view projection using RGB_CALIB + DEPTH_F2_13DOF (+ optional F3 Sobel-NCC).
     * Builds both the triangulated unlit/radiometric mesh and strided GL point clouds + 2D fused RGB buffer.
     */
    fun projectSingleViewThermal(
        view: UnprojectedView,
        rawTempC: FloatArray?,
        stride: Int = 2,
        enableF3: Boolean = true,
        rgbCalib: RgbCalibration = RgbCalibration(),
        baseCalib: DepthF2Calibration = DepthF2Calibration(),
    ): SingleViewThermalResult {
        val identityR = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
        val zeroT = doubleArrayOf(0.0, 0.0, 0.0)
        val fusionRes = MultiViewFusionResult(
            viewTransforms = arrayOf(ViewTransform(1.0, identityR, zeroT, null, 18, 24)),
            effCvXforms = arrayOf(EffCvTransform(1.0, identityR, zeroT)),
            registrationOrder = intArrayOf(0),
            globalMetricScale = 1.0,
            yawSpanDeg = 0.0,
            stageAMedianCm = 0.0,
            stageBMedianCm = 0.0,
            stageCMedianCm = 0.0,
        )
        val rawList = if (rawTempC != null && rawTempC.size >= RAW_PIXELS) listOf(rawTempC) else null
        val mesh = fuseDualTierThermalMesh(
            unprojViews = listOf(view),
            fusionRes = fusionRes,
            rawTempsAll = rawList,
            meshStride = stride,
            enableF3 = enableF3,
            panoCrop = false,
            rgbCalib = rgbCalib,
            baseCalib = baseCalib,
        )

        // Also compute full-grid strided point cloud + 2D fused image for KLT & live OpenGL preview
        val kltStride = 4
        val kltStepsX = (view.w + kltStride - 1) / kltStride
        val kltStepsY = (view.h + kltStride - 1) / kltStride
        val rawCvPositions = FloatArray(kltStepsX * kltStepsY * 3)
        var ki = 0
        var ky = 0
        while (ky < view.h) {
            var kx = 0
            while (kx < view.w) {
                val p = ky * view.w + kx
                if (view.validMask[p].toInt() != 0) {
                    rawCvPositions[3 * ki] = view.ptsGridCv[3 * p]
                    rawCvPositions[3 * ki + 1] = view.ptsGridCv[3 * p + 1]
                    rawCvPositions[3 * ki + 2] = view.ptsGridCv[3 * p + 2]
                }
                ki++
                kx += kltStride
            }
            ky += kltStride
        }

        // Convert full-res or mesh vertices to float colors for GLPointRenderer
        val nVerts = mesh.positions.size / 3
        val rgbColorsFloat = FloatArray(nVerts * 3)
        val fusedColorsFloat = FloatArray(nVerts * 3)
        for (i in 0 until nVerts * 3) {
            rgbColorsFloat[i] = (mesh.colorsRgbU8[i].toInt() and 0xFF) / 255.0f
            fusedColorsFloat[i] = (mesh.colorsFusedU8[i].toInt() and 0xFF) / 255.0f
        }
        val nTh = mesh.thOnlyPositions.size / 3
        val thColorsFloat = FloatArray(nTh * 3)
        for (i in 0 until nTh * 3) {
            thColorsFloat[i] = (mesh.thOnlyColorsU8[i].toInt() and 0xFF) / 255.0f
        }

        // Generate parallax-accurate 2D fused RGB image (w x h x 3)
        val fused2DRgbU8 = view.rgbU8.copyOf()
        if (rawList != null) {
            val cal = calibrateMogePtsToRgbRays(view.ptsGridCv, view.validMask, view.h, view.w, rgbCalib)
            val p9 = if (enableF3) {
                optimizeF3PerViewRot(
                    arrayOf(cal.ptsCal),
                    arrayOf(view.validMask),
                    arrayOf(view.rgbU8),
                    arrayOf(rawList[0]),
                    baseCalib.params9,
                    baseCalib.dist4,
                    view.h,
                    view.w,
                ).perViewP9[0]
            } else {
                baseCalib.params9
            }
            val rRig = eulerRotMat(p9[3], p9[4], p9[5])
            val zb = FloatArray(RAW_PIXELS) { 1e6f }
            val nPix = view.h * view.w
            val uArr = FloatArray(nPix) { -10f }
            val vArr = FloatArray(nPix) { -10f }
            val zThArr = FloatArray(nPix) { 1e6f }
            val fovFlag = ByteArray(nPix)
            for (p in 0 until nPix) {
                if (view.validMask[p].toInt() == 0) continue
                val px = cal.ptsCal[3 * p].toDouble()
                val py = cal.ptsCal[3 * p + 1].toDouble()
                val pz = cal.ptsCal[3 * p + 2].toDouble()
                if (pz <= 0.08) continue
                val prz = rRig[2][0] * px + rRig[2][1] * py + rRig[2][2] * pz
                val ptz = prz + p9[8]
                if (prz <= 0.08 || ptz <= 0.08) continue
                val ptx = rRig[0][0] * px + rRig[0][1] * py + rRig[0][2] * pz + p9[6]
                val pty = rRig[1][0] * px + rRig[1][1] * py + rRig[1][2] * pz + p9[7]
                val proj = projectThermalBrownConrady(ptx / ptz, pty / ptz, p9[0], p9[1], p9[2], baseCalib.dist4)
                if (!proj.inR || proj.u < 0.5 || proj.u > RAW_W - 1.5 || proj.v < 0.5 || proj.v > RAW_H - 1.5) continue
                uArr[p] = proj.u.toFloat()
                vArr[p] = proj.v.toFloat()
                zThArr[p] = ptz.toFloat()
                fovFlag[p] = 1
                val ui = proj.u.roundToInt().coerceIn(0, RAW_W - 1)
                val vi = proj.v.roundToInt().coerceIn(0, RAW_H - 1)
                if (ptz < zb[vi * RAW_W + ui]) zb[vi * RAW_W + ui] = ptz.toFloat()
            }
            val zbMin = erodeMin3x3(zb, RAW_H, RAW_W)
            val span = max(mesh.stats.tHi - mesh.stats.tLo, 0.5)
            for (p in 0 until nPix) {
                if (fovFlag[p].toInt() == 0) continue
                val ui = uArr[p].roundToInt().coerceIn(0, RAW_W - 1)
                val vi = vArr[p].roundToInt().coerceIn(0, RAW_H - 1)
                if (zThArr[p] <= zbMin[vi * RAW_W + ui] * 1.15f + 0.12f) {
                    val t = bilinearSample(rawList[0], RAW_H, RAW_W, uArr[p].toDouble(), vArr[p].toDouble())
                    val col = ironbowWhiteBgColor((t.toDouble() - mesh.stats.tLo) / span)
                    fused2DRgbU8[3 * p] = col[0].toByte()
                    fused2DRgbU8[3 * p + 1] = col[1].toByte()
                    fused2DRgbU8[3 * p + 2] = col[2].toByte()
                }
            }
        }

        return SingleViewThermalResult(
            glPositions = mesh.positions,
            rawCvPositions = rawCvPositions,
            rgbColorsFloat = rgbColorsFloat,
            fusedColorsFloat = fusedColorsFloat,
            thermalOnlyPositions = mesh.thOnlyPositions,
            thermalOnlyColorsFloat = thColorsFloat,
            fused2DRgbU8 = fused2DRgbU8,
            mesh = mesh,
        )
    }

    /**
     * Subsamples dense vertex + u8-color buffers uniformly to at most [maxPoints] for responsive
     * OpenGL ES point-cloud rendering without exceeding accumulator memory limits.
     */
    fun subsampleMeshToPointCloud(
        positions: FloatArray,
        colorsU8: ByteArray,
        maxPoints: Int = 120_000,
    ): Pair<FloatArray, FloatArray> {
        val total = positions.size / 3
        if (total == 0) return Pair(FloatArray(0), FloatArray(0))
        val step = max(1, (total + maxPoints - 1) / maxPoints)
        val outCount = (total + step - 1) / step
        val outPos = FloatArray(outCount * 3)
        val outCol = FloatArray(outCount * 3)
        var dst = 0
        var src = 0
        while (src < total) {
            outPos[3 * dst] = positions[3 * src]
            outPos[3 * dst + 1] = positions[3 * src + 1]
            outPos[3 * dst + 2] = positions[3 * src + 2]
            outCol[3 * dst] = (colorsU8[3 * src].toInt() and 0xFF) / 255.0f
            outCol[3 * dst + 1] = (colorsU8[3 * src + 1].toInt() and 0xFF) / 255.0f
            outCol[3 * dst + 2] = (colorsU8[3 * src + 2].toInt() and 0xFF) / 255.0f
            dst++
            src += step
        }
        return Pair(outPos, outCol)
    }

    // -------------------------------------------------------------------------
    // Binary GLB (Unlit KHR_materials_unlit + VEC4 UNSIGNED_SHORT) & Radiometric PLY
    // -------------------------------------------------------------------------

    fun exportMeshToGlb(
        positions: FloatArray,
        colorsU8: ByteArray,
        indices: IntArray,
        normals: FloatArray? = null,
        nodeName: String = "LoopViMMesh",
        generator: String = "visloc-moge-loopvim-android-v3",
        latitude: Double? = null,
        longitude: Double? = null,
    ): ByteArray {
        val vCount = positions.size / 3
        fun pad4(n: Int) = (n + 3) and 3.inv()

        val minB = floatArrayOf(Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY)
        val maxB = floatArrayOf(Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY)
        for (i in 0 until vCount) {
            for (d in 0 until 3) {
                val v = positions[3 * i + d]
                if (v < minB[d]) minB[d] = v
                if (v > maxB[d]) maxB[d] = v
            }
        }
        if (vCount == 0) {
            minB.fill(0f)
            maxB.fill(0f)
        }

        val posBytesLen = vCount * 3 * 4
        val colBytesLen = vCount * 4 * 2
        val hasNormals = normals != null && normals.size == positions.size && vCount > 0
        val nrmBytesLen = if (hasNormals) vCount * 3 * 4 else 0
        val idxBytesLen = indices.size * 4

        val posOffset = 0
        val colOffset = pad4(posBytesLen)
        val nrmOffset = colOffset + pad4(colBytesLen)
        val idxOffset = nrmOffset + pad4(nrmBytesLen)
        val binLen = idxOffset + pad4(idxBytesLen)

        val bvsJson = StringBuilder()
        bvsJson.append("""{"buffer":0,"byteOffset":$posOffset,"byteLength":$posBytesLen,"target":34962},""")
        bvsJson.append("""{"buffer":0,"byteOffset":$colOffset,"byteLength":$colBytesLen,"target":34962},""")
        var accIdx = 2
        val accJson = StringBuilder()
        accJson.append(
            """{"bufferView":0,"componentType":5126,"count":$vCount,"type":"VEC3","min":[${minB[0]},${minB[1]},${minB[2]}],"max":[${maxB[0]},${maxB[1]},${maxB[2]}]},"""
        )
        accJson.append("""{"bufferView":1,"componentType":5123,"normalized":true,"count":$vCount,"type":"VEC4"},""")

        val attrsJson = StringBuilder(""""POSITION":0,"COLOR_0":1""")
        var nextBv = 2
        if (hasNormals) {
            bvsJson.append("""{"buffer":0,"byteOffset":$nrmOffset,"byteLength":$nrmBytesLen,"target":34962},""")
            attrsJson.append(""","NORMAL":$accIdx""")
            accJson.append("""{"bufferView":$nextBv,"componentType":5126,"count":$vCount,"type":"VEC3"},""")
            accIdx++
            nextBv++
        }
        bvsJson.append("""{"buffer":0,"byteOffset":$idxOffset,"byteLength":$idxBytesLen,"target":34963}""")
        accJson.append("""{"bufferView":$nextBv,"componentType":5125,"count":${indices.size},"type":"SCALAR"}""")

        val gpsExtras = if (latitude != null && longitude != null) {
            ""","extras":{"gps_latitude":$latitude,"gps_longitude":$longitude}"""
        } else {
            ""
        }

        val gltfJson = """
            {
              "asset":{"version":"2.0","generator":"$generator"$gpsExtras},
              "extensionsUsed":["KHR_materials_unlit"],
              "scene":0,
              "scenes":[{"nodes":[0]}],
              "nodes":[{"name":"$nodeName","mesh":0}],
              "meshes":[{"name":"$nodeName","primitives":[{"attributes":{$attrsJson},"indices":$accIdx,"material":0,"mode":4}]}],
              "materials":[{"name":"$nodeName","pbrMetallicRoughness":{"metallicFactor":0.0,"roughnessFactor":1.0},"extensions":{"KHR_materials_unlit":{}},"doubleSided":true}],
              "buffers":[{"byteLength":$binLen}],
              "bufferViews":[$bvsJson],
              "accessors":[$accJson]
            }
        """.trimIndent().replace("\n", "")

        val jsonBytes = gltfJson.encodeToByteArray()
        val jsonPad = pad4(jsonBytes.size)
        val totalLen = 12 + 8 + jsonPad + 8 + binLen
        val out = ByteArray(totalLen)
        val w = LittleEndianWriter(out)

        w.putInt(0x46546C67)
        w.putInt(2)
        w.putInt(totalLen)
        w.putInt(jsonPad)
        w.putInt(0x4E4F534A)
        w.putBytes(jsonBytes)
        for (i in jsonBytes.size until jsonPad) w.putByte(0x20.toByte())

        val binStart = 20 + jsonPad
        w.pos = binStart
        w.putInt(binLen)
        w.putInt(0x004E4942)
        val dataStart = binStart + 8

        w.pos = dataStart + posOffset
        for (i in 0 until vCount * 3) w.putFloat(positions[i])

        w.pos = dataStart + colOffset
        for (i in 0 until vCount) {
            for (ch in 0 until 3) {
                val s = (colorsU8[3 * i + ch].toInt() and 0xFF) / 255.0
                val lin = if (s <= 0.04045) s / 12.92 else ((s + 0.055) / 1.055).pow(2.4)
                val u16 = (lin * 65535.0).roundToInt().coerceIn(0, 65535)
                w.putShort(u16.toShort())
            }
            w.putShort(65535.toShort())
        }

        if (hasNormals) {
            w.pos = dataStart + nrmOffset
            for (i in 0 until vCount * 3) w.putFloat(normals[i])
        }

        w.pos = dataStart + idxOffset
        for (idx in indices) w.putInt(idx)

        return out
    }

    fun exportRadiometricPly(
        positions: FloatArray,
        colorsU8: ByteArray,
        tempC: FloatArray,
        latitude: Double? = null,
        longitude: Double? = null,
    ): ByteArray {
        val n = positions.size / 3
        val headerLines = ArrayList<String>(12)
        headerLines.add("ply")
        headerLines.add("format binary_little_endian 1.0")
        if (latitude != null && longitude != null) {
            headerLines.add("comment gps_latitude: $latitude")
            headerLines.add("comment gps_longitude: $longitude")
        }
        headerLines.add("element vertex $n")
        headerLines.add("property float x")
        headerLines.add("property float y")
        headerLines.add("property float z")
        headerLines.add("property uchar red")
        headerLines.add("property uchar green")
        headerLines.add("property uchar blue")
        headerLines.add("property float temperature_c")
        headerLines.add("end_header\n")
        val hdrBytes = headerLines.joinToString("\n").encodeToByteArray()
        val stride = 19 // 3*f32 + 3*u8 + 1*f32
        val out = ByteArray(hdrBytes.size + n * stride)
        hdrBytes.copyInto(out, 0)
        val w = LittleEndianWriter(out, hdrBytes.size)
        for (i in 0 until n) {
            w.putFloat(positions[3 * i])
            w.putFloat(positions[3 * i + 1])
            w.putFloat(positions[3 * i + 2])
            w.putByte(colorsU8[3 * i])
            w.putByte(colorsU8[3 * i + 1])
            w.putByte(colorsU8[3 * i + 2])
            val t = if (i < tempC.size && tempC[i].isFinite()) tempC[i] else Float.NaN
            w.putFloat(t)
        }
        return out
    }

    private class LittleEndianWriter(private val buf: ByteArray, var pos: Int = 0) {
        fun putByte(b: Byte) {
            buf[pos++] = b
        }

        fun putBytes(src: ByteArray) {
            src.copyInto(buf, pos)
            pos += src.size
        }

        fun putShort(v: Short) {
            val iv = v.toInt()
            buf[pos++] = (iv and 0xFF).toByte()
            buf[pos++] = ((iv ushr 8) and 0xFF).toByte()
        }

        fun putInt(v: Int) {
            buf[pos++] = (v and 0xFF).toByte()
            buf[pos++] = ((v ushr 8) and 0xFF).toByte()
            buf[pos++] = ((v ushr 16) and 0xFF).toByte()
            buf[pos++] = ((v ushr 24) and 0xFF).toByte()
        }

        fun putFloat(v: Float) {
            putInt(v.toRawBits())
        }
    }
}
