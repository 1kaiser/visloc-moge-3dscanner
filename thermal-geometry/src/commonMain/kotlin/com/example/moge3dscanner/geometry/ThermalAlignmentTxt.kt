package com.example.moge3dscanner.geometry

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToLong
import kotlin.math.sqrt

/**
 * Pure Kotlin Multiplatform alignment `.txt` codec, Stage-1 2D RGB-thermal edge alignment,
 * smart IMU/sharpness keyframe selection, and sliding-window Sim(3) pose stitching.
 *
 * Designed with zero `java.*` / `String.format` dependencies so `:thermal-geometry:jvmTest` and
 * `:thermal-geometry:wasmJsNodeTest` execute identically.
 */
object ThermalAlignmentTxt {

    private const val ALIGN_HEADER = "# visloc-moge-thermal-align v1"
    private const val SUMMARY_HEADER = "# visloc-moge-thermal-alignment-summary v1"

    data class Stage1Alignment2D(
        val rx: Double,
        val ry: Double,
        val rz: Double,
        val duPx: Double,
        val dvPx: Double,
        val edgeScore2d: Double,
        val coveragePct: Double,
        val tMinC: Double,
        val tP02C: Double,
        val tP98C: Double,
        val tMaxC: Double,
        val accepted: Boolean,
    )

    data class Stage2Alignment3DF3(
        val params9: DoubleArray,
        val f3Score: Double,
        val accepted: Boolean,
        val coveragePct: Double,
    ) {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is Stage2Alignment3DF3) return false
            return params9.contentEquals(other.params9) &&
                f3Score == other.f3Score &&
                accepted == other.accepted &&
                coveragePct == other.coveragePct
        }

        override fun hashCode(): Int {
            var result = params9.contentHashCode()
            result = 31 * result + f3Score.hashCode()
            result = 31 * result + accepted.hashCode()
            result = 31 * result + coveragePct.hashCode()
            return result
        }
    }

    data class FrameAlignmentRecord(
        val frameStem: String,
        val rgbFileName: String,
        val rawFileName: String?,
        val matFileName: String?,
        val syncSkewMs: Long?,
        val imuDeltaDeg: Double,
        val rgbSharpness: Double,
        val thermalInvert180: Boolean,
        val keyframeScore: Double,
        val stage1: Stage1Alignment2D,
        val stage2F3: Stage2Alignment3DF3? = null,
    )

    data class AlignmentSummaryRow(
        val rank: Int,
        val frameIndex: Int,
        val frameStem: String,
        val keyframeScore: Double,
        val rgbSharpness: Double,
        val syncSkewMs: Long?,
        val imuDeltaDeg: Double,
        val edgeScore2d: Double,
        val coveragePct: Double,
        val f3Score: Double?,
        val f3Accepted: Boolean?,
        val isRecommendedKf: Boolean,
    )

    /**
     * Computes strided luminance 4-neighbor Laplacian variance as a fast RGB sharpness metric.
     */
    fun computeRgbSharpness(rgbU8: ByteArray, h: Int, w: Int, stride: Int = 4): Double {
        if (h <= 0 || w <= 0 || rgbU8.size < h * w * 3) return 0.0
        val reqStep = max(1, stride)
        val step = if ((h + reqStep - 1) / reqStep >= 3 && (w + reqStep - 1) / reqStep >= 3) reqStep else 1
        val gh = (h + step - 1) / step
        val gw = (w + step - 1) / step
        if (gh < 3 || gw < 3) return 0.0

        val lum = DoubleArray(gh * gw)
        for (gy in 0 until gh) {
            val y = min(h - 1, gy * step)
            for (gx in 0 until gw) {
                val x = min(w - 1, gx * step)
                val fIdx = y * w + x
                val r = (rgbU8[3 * fIdx].toInt() and 0xFF).toDouble()
                val g = (rgbU8[3 * fIdx + 1].toInt() and 0xFF).toDouble()
                val b = (rgbU8[3 * fIdx + 2].toInt() and 0xFF).toDouble()
                lum[gy * gw + gx] = 0.299 * r + 0.587 * g + 0.114 * b
            }
        }

        var sum = 0.0
        var sumSq = 0.0
        var count = 0
        for (gy in 1 until gh - 1) {
            val rowM = (gy - 1) * gw
            val row0 = gy * gw
            val rowP = (gy + 1) * gw
            for (gx in 1 until gw - 1) {
                val lap = lum[row0 + gx - 1] + lum[row0 + gx + 1] +
                    lum[rowM + gx] + lum[rowP + gx] -
                    4.0 * lum[row0 + gx]
                sum += lap
                sumSq += lap * lap
                count++
            }
        }
        if (count == 0) return 0.0
        val mean = sum / count.toDouble()
        return max(0.0, (sumSq / count.toDouble()) - mean * mean)
    }

    /**
     * Computes geodesic rotation angle in degrees between two 3x3 rotation matrices.
     */
    fun computeImuRotationDeltaDeg(prevRot3x3: FloatArray?, curRot3x3: FloatArray?): Double {
        if (prevRot3x3 == null || curRot3x3 == null || prevRot3x3.size < 9 || curRot3x3.size < 9) return 0.0
        var trace = 0.0
        for (i in 0 until 9) {
            val a = prevRot3x3[i].toDouble()
            val b = curRot3x3[i].toDouble()
            if (!a.isFinite() || !b.isFinite()) return 0.0
            trace += a * b
        }
        val cosTheta = ((trace - 1.0) * 0.5).coerceIn(-1.0, 1.0)
        return acos(cosTheta) * (180.0 / PI)
    }

    /**
     * Stage-1 2D RGB-Thermal structural-edge alignment on the strided RGB pinhole grid.
     * Coordinates a coarse-to-fine search over rig rotation offsets `(dRx, dRy, dRz)` within `±4°`
     * and thermal principal-point offsets `(du, dv)` within `±4 px`.
     */
    fun estimateStage1Alignment2D(
        rgbU8: ByteArray,
        rawTempC: FloatArray,
        h: Int = ThermalGeometryEngine.MOGE_OUT_H,
        w: Int = ThermalGeometryEngine.MOGE_OUT_W,
        rgbCalib: ThermalGeometryEngine.RgbCalibration = ThermalGeometryEngine.RgbCalibration(),
        baseCalib: ThermalGeometryEngine.DepthF2Calibration = ThermalGeometryEngine.DepthF2Calibration(),
        invert180: Boolean = false,
        stride: Int = 4,
        precomputedRgbEdges: FloatArray? = null,
        precomputedThermalEdges: FloatArray? = null,
    ): Stage1Alignment2D {
        val orientedTemp = ThermalGeometryEngine.orientRawThermalTempC(rawTempC, invert180)
        val finiteTemps = FloatArray(orientedTemp.size)
        var finiteCount = 0
        var tMinVal = Float.POSITIVE_INFINITY
        var tMaxVal = Float.NEGATIVE_INFINITY
        for (t in orientedTemp) {
            if (t.isFinite()) {
                finiteTemps[finiteCount++] = t
                if (t < tMinVal) tMinVal = t
                if (t > tMaxVal) tMaxVal = t
            }
        }
        val finiteSliced = if (finiteCount > 0) finiteTemps.copyOf(finiteCount) else floatArrayOf(20f)
        val tMinC = if (finiteCount > 0) tMinVal.toDouble() else 20.0
        val tMaxC = if (finiteCount > 0) tMaxVal.toDouble() else 20.0
        val tP01 = ThermalGeometryEngine.percentileOf(finiteSliced, 1.0)
        val tP02C = ThermalGeometryEngine.percentileOf(finiteSliced, 2.0).toDouble()
        val tP98C = ThermalGeometryEngine.percentileOf(finiteSliced, 98.0).toDouble()
        val tP99 = ThermalGeometryEngine.percentileOf(finiteSliced, 99.0)

        val step = max(1, stride)
        val gh = max(1, (h + step - 1) / step)
        val gw = max(1, (w + step - 1) / step)
        val gridN = gh * gw

        val reRaw = if (precomputedRgbEdges != null && precomputedRgbEdges.size == gridN) {
            precomputedRgbEdges
        } else {
            val graySub = FloatArray(gridN)
            for (gy in 0 until gh) {
                val y = min(h - 1, gy * step)
                for (gx in 0 until gw) {
                    val x = min(w - 1, gx * step)
                    val sIdx = gy * gw + gx
                    val fIdx = y * w + x
                    if (3 * fIdx + 2 < rgbU8.size) {
                        val r = (rgbU8[3 * fIdx].toInt() and 0xFF).toFloat()
                        val g = (rgbU8[3 * fIdx + 1].toInt() and 0xFF).toFloat()
                        val b = (rgbU8[3 * fIdx + 2].toInt() and 0xFF).toFloat()
                        graySub[sIdx] = 0.299f * r + 0.587f * g + 0.114f * b
                    }
                }
            }
            ThermalGeometryEngine.sobelMag(ThermalGeometryEngine.boxSmooth3x3(graySub, gh, gw), gh, gw)
        }
        val p98R = max(ThermalGeometryEngine.percentileOf(reRaw, 98.0), 1e-6f)
        val reNorm = FloatArray(gridN) { k -> (reRaw[k] / p98R).coerceIn(0f, 2f) }

        val teRaw = if (precomputedThermalEdges != null && precomputedThermalEdges.size == ThermalGeometryEngine.RAW_PIXELS) {
            precomputedThermalEdges
        } else {
            val tSpan = max(tP99 - tP01, 0.5f)
            val thNorm = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { i ->
                val v = orientedTemp[i]
                if (v.isFinite()) (((v - tP01) / tSpan) * 255f).coerceIn(0f, 255f) else 0f
            }
            ThermalGeometryEngine.sobelMag(
                ThermalGeometryEngine.boxSmooth3x3(thNorm, ThermalGeometryEngine.RAW_H, ThermalGeometryEngine.RAW_W),
                ThermalGeometryEngine.RAW_H,
                ThermalGeometryEngine.RAW_W,
            )
        }
        val p98T = max(ThermalGeometryEngine.percentileOf(teRaw, 98.0), 1e-6f)
        val teNorm = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { i -> (teRaw[i] / p98T).coerceIn(0f, 2f) }

        val scaleH = h.toDouble() / ThermalGeometryEngine.MOGE_OUT_H.toDouble()
        val fRgbEff = rgbCalib.fx * scaleH
        val cxRgbEff = if (w == ThermalGeometryEngine.MOGE_OUT_W) rgbCalib.cx else w * 0.5
        val cyRgbEff = if (h == ThermalGeometryEngine.MOGE_OUT_H) rgbCalib.cy else h * 0.5
        val k1Rgb = rgbCalib.k1
        val rayX = DoubleArray(gridN)
        val rayY = DoubleArray(gridN)
        for (gy in 0 until gh) {
            val y = min(h - 1, gy * step)
            val ry0 = (y - cyRgbEff) / fRgbEff
            for (gx in 0 until gw) {
                val x = min(w - 1, gx * step)
                val rx0 = (x - cxRgbEff) / fRgbEff
                val sc = 1.0 / (1.0 + k1Rgb * (rx0 * rx0 + ry0 * ry0))
                val k = gy * gw + gx
                rayX[k] = rx0 * sc
                rayY[k] = ry0 * sc
            }
        }

        val p9 = baseCalib.params9
        val fTh = p9[0]
        val cxTh = p9[1]
        val cyTh = p9[2]
        val baseRx = p9[3]
        val baseRy = p9[4]
        val baseRz = p9[5]
        val dist4 = baseCalib.dist4

        fun evalPose2D(rx: Double, ry: Double, rz: Double, du: Double, dv: Double): Pair<Double, Double> {
            val rRig = ThermalGeometryEngine.eulerRotMat(rx, ry, rz)
            val r00 = rRig[0][0]; val r01 = rRig[0][1]; val r02 = rRig[0][2]
            val r10 = rRig[1][0]; val r11 = rRig[1][1]; val r12 = rRig[1][2]
            val r20 = rRig[2][0]; val r21 = rRig[2][1]; val r22 = rRig[2][2]
            val cxCur = cxTh + du
            val cyCur = cyTh + dv
            var dot = 0.0
            var sumT2 = 0.0
            var sumR2 = 0.0
            var inFov = 0
            for (k in 0 until gridN) {
                val px = rayX[k]
                val py = rayY[k]
                val ptz = r20 * px + r21 * py + r22
                if (ptz <= 0.08) continue
                val ptx = r00 * px + r01 * py + r02
                val pty = r10 * px + r11 * py + r12
                val proj = ThermalGeometryEngine.projectThermalBrownConrady(
                    ptx / ptz,
                    pty / ptz,
                    fTh,
                    cxCur,
                    cyCur,
                    dist4,
                )
                if (!proj.inR ||
                    proj.u < 0.5 || proj.u > ThermalGeometryEngine.RAW_W - 1.5 ||
                    proj.v < 0.5 || proj.v > ThermalGeometryEngine.RAW_H - 1.5
                ) {
                    continue
                }
                inFov++
                val ts = ThermalGeometryEngine.bilinearSample(
                    teNorm,
                    ThermalGeometryEngine.RAW_H,
                    ThermalGeometryEngine.RAW_W,
                    proj.u,
                    proj.v,
                ).toDouble()
                val re = reNorm[k].toDouble()
                dot += ts * re
                sumT2 += ts * ts
                sumR2 += re * re
            }
            val covPct = (inFov.toDouble() / max(gridN, 1).toDouble()) * 100.0
            val score = if (inFov >= 100 && sumT2 > 1e-8 && sumR2 > 1e-8) {
                dot / (sqrt(sumT2 * sumR2) + 1e-6)
            } else {
                0.0
            }
            return Pair(score, covPct)
        }

        val (baseScore, baseCov) = evalPose2D(baseRx, baseRy, baseRz, 0.0, 0.0)
        var bestRx = baseRx
        var bestRy = baseRy
        var bestRz = baseRz
        var bestDu = 0.0
        var bestDv = 0.0
        var bestScore = baseScore
        var bestCov = baseCov

        val maxAngRad = 4.0 * (PI / 180.0)
        val coarseAngRad = 1.2 * (PI / 180.0)
        val fineAngRad = 0.4 * (PI / 180.0)
        val maxShiftPx = 4.0

        fun sweepAxis(axis: Int, offsets: DoubleArray, isAngle: Boolean) {
            val baseCenter = when (axis) {
                0 -> bestRx
                1 -> bestRy
                2 -> bestRz
                3 -> bestDu
                else -> bestDv
            }
            for (delta in offsets) {
                if (delta == 0.0) continue
                val candVal = if (isAngle) {
                    val b = when (axis) {
                        0 -> baseRx
                        1 -> baseRy
                        else -> baseRz
                    }
                    (baseCenter + delta).coerceIn(b - maxAngRad, b + maxAngRad)
                } else {
                    (baseCenter + delta).coerceIn(-maxShiftPx, maxShiftPx)
                }
                val rxC = if (axis == 0) candVal else bestRx
                val ryC = if (axis == 1) candVal else bestRy
                val rzC = if (axis == 2) candVal else bestRz
                val duC = if (axis == 3) candVal else bestDu
                val dvC = if (axis == 4) candVal else bestDv
                val (s, cov) = evalPose2D(rxC, ryC, rzC, duC, dvC)
                if (s > bestScore) {
                    bestScore = s
                    bestCov = cov
                    bestRx = rxC
                    bestRy = ryC
                    bestRz = rzC
                    bestDu = duC
                    bestDv = dvC
                }
            }
        }

        val coarseAngOffsets = doubleArrayOf(
            -3.0 * coarseAngRad, -2.0 * coarseAngRad, -coarseAngRad,
            coarseAngRad, 2.0 * coarseAngRad, 3.0 * coarseAngRad,
        )
        val coarseShiftOffsets = doubleArrayOf(-4.0, -2.0, 2.0, 4.0)
        val fineAngOffsets = doubleArrayOf(-2.0 * fineAngRad, -fineAngRad, fineAngRad, 2.0 * fineAngRad)
        val fineShiftOffsets = doubleArrayOf(-1.5, -0.75, 0.75, 1.5)

        // Coarse pass: rotations (±4°, 1.2° step) and thermal principal-point offsets (±4 px, 2 px step)
        sweepAxis(0, coarseAngOffsets, isAngle = true)
        sweepAxis(1, coarseAngOffsets, isAngle = true)
        sweepAxis(2, coarseAngOffsets, isAngle = true)
        sweepAxis(3, coarseShiftOffsets, isAngle = false)
        sweepAxis(4, coarseShiftOffsets, isAngle = false)

        // Fine coordinate refinement (0.4° / 0.75 px steps)
        repeat(2) {
            sweepAxis(0, fineAngOffsets, isAngle = true)
            sweepAxis(1, fineAngOffsets, isAngle = true)
            sweepAxis(2, fineAngOffsets, isAngle = true)
            sweepAxis(3, fineShiftOffsets, isAngle = false)
            sweepAxis(4, fineShiftOffsets, isAngle = false)
        }

        val accepted = bestScore >= baseScore + 0.01
        return if (accepted) {
            Stage1Alignment2D(
                rx = bestRx,
                ry = bestRy,
                rz = bestRz,
                duPx = bestDu,
                dvPx = bestDv,
                edgeScore2d = bestScore,
                coveragePct = bestCov,
                tMinC = tMinC,
                tP02C = tP02C,
                tP98C = tP98C,
                tMaxC = tMaxC,
                accepted = true,
            )
        } else {
            Stage1Alignment2D(
                rx = baseRx,
                ry = baseRy,
                rz = baseRz,
                duPx = 0.0,
                dvPx = 0.0,
                edgeScore2d = baseScore,
                coveragePct = baseCov,
                tMinC = tMinC,
                tP02C = tP02C,
                tP98C = tP98C,
                tMaxC = tMaxC,
                accepted = false,
            )
        }
    }

    /**
     * Builds the 9-parameter warm start vector for Stage-2 F3 optimization from a cached alignment record.
     */
    fun buildWarmStartParams9(
        baseCalib: ThermalGeometryEngine.DepthF2Calibration,
        record: FrameAlignmentRecord?,
    ): DoubleArray {
        val f3 = record?.stage2F3
        if (f3 != null && f3.accepted && f3.params9.size == 9) {
            return f3.params9.copyOf()
        }
        val st1 = record?.stage1
        if (st1 != null) {
            val out = baseCalib.params9.copyOf()
            out[1] = baseCalib.params9[1] + st1.duPx
            out[2] = baseCalib.params9[2] + st1.dvPx
            out[3] = st1.rx
            out[4] = st1.ry
            out[5] = st1.rz
            return out
        }
        return baseCalib.params9.copyOf()
    }

    /**
     * Scores a captured frame for smart keyframe selection based on sharpness, 2D thermal-RGB edge score,
     * RGB-thermal synchronization skew, and raw radiometric payload availability.
     */
    fun computeKeyframeScore(
        rgbSharpness: Double,
        medianSharpness: Double,
        edgeScore2d: Double,
        syncSkewMs: Long?,
        hasRaw: Boolean,
    ): Double {
        val sharpSafe = if (rgbSharpness.isFinite() && rgbSharpness >= 0.0) rgbSharpness else 0.0
        val medSafe = if (medianSharpness.isFinite() && medianSharpness > 1e-3) medianSharpness else 1.0
        val sharpRatio = sharpSafe / medSafe
        val sharpNorm = (sharpRatio.coerceIn(0.0, 2.0)) * 0.5
        val edgeNorm = if (edgeScore2d.isFinite()) edgeScore2d.coerceIn(0.0, 1.0) else 0.0
        val skewPenalty = if (syncSkewMs == null) {
            0.15
        } else {
            (abs(syncSkewMs.toDouble()) / 250.0).coerceIn(0.0, 0.45)
        }
        val rawBonus = if (hasRaw) 0.20 else 0.0
        val blurPenalty = if (medianSharpness.isFinite() && medianSharpness > 1e-3 && sharpRatio < 0.35) 0.25 else 0.0
        return (0.45 * sharpNorm + 0.35 * edgeNorm + rawBonus - skewPenalty - blurPenalty).coerceIn(0.0, 1.0)
    }

    /**
     * Temporal-bucket + IMU-spacing smart keyframe selection that rejects motion-blurred or high-skew frames
     * while spanning the sweep evenly across `targetViews`.
     */
    fun selectSmartKeyframeIndices(
        records: List<FrameAlignmentRecord>,
        targetViews: Int,
        minImuStepDeg: Double = 3.0,
    ): IntArray {
        val n = records.size
        if (n == 0 || targetViews <= 0) return IntArray(0)
        if (n <= targetViews) return IntArray(n) { it }

        val sharpArr = DoubleArray(n) { i -> records[i].rgbSharpness }
        val medianSharpness = ThermalGeometryEngine.medianOf(sharpArr)
        val eligibleMask = BooleanArray(n) { i ->
            val r = records[i]
            val sharpOk = medianSharpness <= 1e-6 || r.rgbSharpness >= 0.35 * medianSharpness
            val skewOk = r.syncSkewMs == null || abs(r.syncSkewMs) <= 150L
            sharpOk && skewOk
        }

        val eligibleList = ArrayList<Int>(n)
        for (i in 0 until n) {
            if (eligibleMask[i]) eligibleList.add(i)
        }

        val cumImu = DoubleArray(n)
        for (i in 1 until n) {
            val d = records[i].imuDeltaDeg
            cumImu[i] = cumImu[i - 1] + if (d.isFinite() && d > 0.0) d else 0.0
        }

        if (targetViews == 1) {
            val candidates = if (eligibleList.isNotEmpty()) eligibleList else (0 until n).toList()
            var bestIdx = candidates[0]
            var bestScore = records[bestIdx].keyframeScore
            for (idx in candidates) {
                if (records[idx].keyframeScore > bestScore) {
                    bestScore = records[idx].keyframeScore
                    bestIdx = idx
                }
            }
            return intArrayOf(bestIdx)
        }

        val pool = if (eligibleList.size >= targetViews) eligibleList.toIntArray() else IntArray(n) { it }
        val picked = BooleanArray(n)
        val selected = IntArray(targetViews)
        var lastImu = Double.NEGATIVE_INFINITY

        for (b in 0 until targetViews) {
            val bStart = (b * pool.size) / targetViews
            val bEnd = max(bStart + 1, ((b + 1) * pool.size) / targetViews)

            var bestIdx = -1
            var bestScore = Double.NEGATIVE_INFINITY
            var bestEligible = false

            // Pass 1: prefer unpicked candidate in bucket satisfying minImuStepDeg (and eligible)
            for (pi in bStart until bEnd) {
                val idx = pool[pi]
                if (picked[idx]) continue
                val imuOk = b == 0 || !lastImu.isFinite() || abs(cumImu[idx] - lastImu) >= minImuStepDeg
                if (!imuOk) continue
                val isElig = eligibleMask[idx]
                val sc = records[idx].keyframeScore
                if (bestIdx < 0 || (isElig && !bestEligible) || (isElig == bestEligible && sc > bestScore)) {
                    bestIdx = idx
                    bestScore = sc
                    bestEligible = isElig
                }
            }

            // Pass 2: relax minImuStepDeg inside bucket if all frames had small IMU delta
            if (bestIdx < 0) {
                for (pi in bStart until bEnd) {
                    val idx = pool[pi]
                    if (picked[idx]) continue
                    val isElig = eligibleMask[idx]
                    val sc = records[idx].keyframeScore
                    if (bestIdx < 0 || (isElig && !bestEligible) || (isElig == bestEligible && sc > bestScore)) {
                        bestIdx = idx
                        bestScore = sc
                        bestEligible = isElig
                    }
                }
            }

            // Pass 3: global fallback if bucket was somehow exhausted
            if (bestIdx < 0) {
                for (idx in 0 until n) {
                    if (picked[idx]) continue
                    val isElig = eligibleMask[idx]
                    val sc = records[idx].keyframeScore
                    if (bestIdx < 0 || (isElig && !bestEligible) || (isElig == bestEligible && sc > bestScore)) {
                        bestIdx = idx
                        bestScore = sc
                        bestEligible = isElig
                    }
                }
            }

            picked[bestIdx] = true
            selected[b] = bestIdx
            lastImu = cumImu[bestIdx]
        }

        selected.sort()
        return selected
    }

    /**
     * Partitions keyframe indices into overlapping sliding-window chunks for bounded-memory LoopViM inference.
     */
    fun buildSlidingWindowChunks(
        keyframeIndices: IntArray,
        windowSize: Int = 4,
        overlap: Int = 2,
    ): List<IntArray> {
        if (keyframeIndices.isEmpty()) return emptyList()
        val wSize = max(1, windowSize)
        if (keyframeIndices.size <= wSize) return listOf(keyframeIndices.copyOf())
        val ov = overlap.coerceIn(0, wSize - 1)
        val step = max(1, wSize - ov)

        val chunks = ArrayList<IntArray>()
        var start = 0
        var prevStart = -1
        while (start < keyframeIndices.size) {
            val end = min(keyframeIndices.size, start + wSize)
            if (end - start < wSize) {
                val tailStart = max(0, keyframeIndices.size - wSize)
                if (tailStart > prevStart) {
                    chunks.add(keyframeIndices.sliceArray(tailStart until keyframeIndices.size))
                }
                break
            }
            chunks.add(keyframeIndices.sliceArray(start until end))
            prevStart = start
            if (end == keyframeIndices.size) break
            start += step
        }
        return chunks
    }

    /**
     * Chains overlapping LoopViM sliding-window outputs into Window 0's global frame via robust
     * Umeyama Sim(3) alignment over shared high-confidence (`conf >= p30`) `worldPtsGl` points.
     */
    fun stitchSlidingWindowPoses(
        windowChunks: List<IntArray>,
        windowOutputs: List<List<ThermalGeometryEngine.LoopViMPoseView>>,
        sampleStride: Int = 4,
    ): Map<Int, ThermalGeometryEngine.LoopViMPoseView> {
        val stitched = LinkedHashMap<Int, ThermalGeometryEngine.LoopViMPoseView>()
        val winCount = min(windowChunks.size, windowOutputs.size)
        if (winCount == 0) return stitched

        val chunk0 = windowChunks[0]
        val out0 = windowOutputs[0]
        val count0 = min(chunk0.size, out0.size)
        for (i in 0 until count0) {
            stitched[chunk0[i]] = out0[i]
        }

        val stepReq = max(1, sampleStride)
        for (m in 1 until winCount) {
            val chunk = windowChunks[m]
            val views = windowOutputs[m]
            val localCount = min(chunk.size, views.size)
            if (localCount == 0) continue

            val sharedPairs = ArrayList<Pair<ThermalGeometryEngine.LoopViMPoseView, ThermalGeometryEngine.LoopViMPoseView>>()
            for (li in 0 until localCount) {
                val kfIdx = chunk[li]
                val anchor = stitched[kfIdx]
                if (anchor != null) {
                    sharedPairs.add(Pair(views[li], anchor))
                }
            }

            val sim = if (sharedPairs.isNotEmpty()) {
                val srcList = ArrayList<Double>()
                val dstList = ArrayList<Double>()
                val wList = ArrayList<Double>()

                fun collectPairs(strideVal: Int, useP30Filter: Boolean) {
                    srcList.clear()
                    dstList.clear()
                    wList.clear()
                    for ((srcView, dstView) in sharedPairs) {
                        val nPts = min(
                            min(srcView.conf.size, dstView.conf.size),
                            min(srcView.worldPtsGl.size / 3, dstView.worldPtsGl.size / 3),
                        )
                        if (nPts <= 0) continue
                        val p30Src = if (useP30Filter) ThermalGeometryEngine.percentileOf(srcView.conf, 30.0) else Float.NEGATIVE_INFINITY
                        val p30Dst = if (useP30Filter) ThermalGeometryEngine.percentileOf(dstView.conf, 30.0) else Float.NEGATIVE_INFINITY
                        var p = 0
                        while (p < nPts) {
                            val cs = srcView.conf[p]
                            val cd = dstView.conf[p]
                            if (cs.isFinite() && cd.isFinite() && (!useP30Filter || (cs >= p30Src && cd >= p30Dst))) {
                                val sx = srcView.worldPtsGl[3 * p].toDouble()
                                val sy = srcView.worldPtsGl[3 * p + 1].toDouble()
                                val sz = srcView.worldPtsGl[3 * p + 2].toDouble()
                                val dx = dstView.worldPtsGl[3 * p].toDouble()
                                val dy = dstView.worldPtsGl[3 * p + 1].toDouble()
                                val dz = dstView.worldPtsGl[3 * p + 2].toDouble()
                                if (sx.isFinite() && sy.isFinite() && sz.isFinite() &&
                                    dx.isFinite() && dy.isFinite() && dz.isFinite()
                                ) {
                                    srcList.add(sx); srcList.add(sy); srcList.add(sz)
                                    dstList.add(dx); dstList.add(dy); dstList.add(dz)
                                    wList.add(min(cs, cd).toDouble().coerceAtLeast(1e-3))
                                }
                            }
                            p += strideVal
                        }
                    }
                }

                collectPairs(stepReq, useP30Filter = true)
                if (wList.size < 15 && stepReq > 1) {
                    collectPairs(1, useP30Filter = true)
                }
                if (wList.size < 15) {
                    collectPairs(1, useP30Filter = false)
                }

                if (wList.size >= 3) {
                    ThermalGeometryEngine.solveRobustUmeyamaSim3(
                        srcList.toDoubleArray(),
                        dstList.toDoubleArray(),
                        wList.toDoubleArray(),
                    )
                } else {
                    identitySim3()
                }
            } else {
                identitySim3()
            }

            for (li in 0 until localCount) {
                val kfIdx = chunk[li]
                if (stitched.containsKey(kfIdx)) continue
                stitched[kfIdx] = transformPoseView(views[li], sim)
            }
        }
        return stitched
    }

    private fun identitySim3(): ThermalGeometryEngine.Sim3Result {
        val eye = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
        return ThermalGeometryEngine.Sim3Result(1.0, eye, doubleArrayOf(0.0, 0.0, 0.0))
    }

    private fun transformPoseView(
        view: ThermalGeometryEngine.LoopViMPoseView,
        sim: ThermalGeometryEngine.Sim3Result,
    ): ThermalGeometryEngine.LoopViMPoseView {
        val nPts = view.worldPtsGl.size / 3
        val outPts = FloatArray(view.worldPtsGl.size)
        val s = sim.scale
        val r = sim.r
        val t = sim.t
        for (i in 0 until nPts) {
            val sx = view.worldPtsGl[3 * i].toDouble()
            val sy = view.worldPtsGl[3 * i + 1].toDouble()
            val sz = view.worldPtsGl[3 * i + 2].toDouble()
            if (sx.isFinite() && sy.isFinite() && sz.isFinite()) {
                outPts[3 * i] = (s * (r[0][0] * sx + r[0][1] * sy + r[0][2] * sz) + t[0]).toFloat()
                outPts[3 * i + 1] = (s * (r[1][0] * sx + r[1][1] * sy + r[1][2] * sz) + t[1]).toFloat()
                outPts[3 * i + 2] = (s * (r[2][0] * sx + r[2][1] * sy + r[2][2] * sz) + t[2]).toFloat()
            } else {
                outPts[3 * i] = view.worldPtsGl[3 * i]
                outPts[3 * i + 1] = view.worldPtsGl[3 * i + 1]
                outPts[3 * i + 2] = view.worldPtsGl[3 * i + 2]
            }
        }
        val outDepth = FloatArray(view.depth.size) { i ->
            val d = view.depth[i]
            if (d.isFinite()) (d * s).toFloat() else d
        }
        return ThermalGeometryEngine.LoopViMPoseView(
            depth = outDepth,
            conf = view.conf.copyOf(),
            poseEnc = view.poseEnc.copyOf(),
            worldPtsGl = outPts,
        )
    }

    /**
     * Serializes a per-frame alignment record into pure-ASCII locale-safe `.txt` format.
     */
    fun serializeFrameAlignmentTxt(
        record: FrameAlignmentRecord,
        rgbCalib: ThermalGeometryEngine.RgbCalibration = ThermalGeometryEngine.RgbCalibration(),
        baseCalib: ThermalGeometryEngine.DepthF2Calibration = ThermalGeometryEngine.DepthF2Calibration(),
    ): String {
        val sb = StringBuilder(512)
        sb.append(ALIGN_HEADER).append('\n')
        sb.append("frame_stem=").append(record.frameStem).append('\n')
        sb.append("rgb_file=").append(record.rgbFileName).append('\n')
        sb.append("raw_file=").append(record.rawFileName ?: "none").append('\n')
        sb.append("mat_file=").append(record.matFileName ?: "none").append('\n')
        sb.append("sync_skew_ms=").append(record.syncSkewMs?.toString() ?: "none").append('\n')
        sb.append("imu_delta_deg=").append(fmt(record.imuDeltaDeg)).append('\n')
        sb.append("rgb_sharpness=").append(fmt(record.rgbSharpness)).append('\n')
        sb.append("thermal_invert_180=").append(record.thermalInvert180).append('\n')
        sb.append("keyframe_score=").append(fmt(record.keyframeScore)).append('\n')

        sb.append("rgb_intrinsics=")
            .append("fx:").append(fmt(rgbCalib.fx))
            .append(",cx:").append(fmt(rgbCalib.cx))
            .append(",cy:").append(fmt(rgbCalib.cy))
            .append(",k1:").append(fmt(rgbCalib.k1)).append('\n')

        val bp = baseCalib.params9
        val bd = baseCalib.dist4
        sb.append("thermal_base=")
            .append("f_th:").append(fmt(bp.getOrElse(0) { 296.03216 }))
            .append(",cx_th:").append(fmt(bp.getOrElse(1) { 131.9643 }))
            .append(",cy_th:").append(fmt(bp.getOrElse(2) { 99.99364 }))
            .append(",rx:").append(fmt(bp.getOrElse(3) { 0.0 }))
            .append(",ry:").append(fmt(bp.getOrElse(4) { 0.0 }))
            .append(",rz:").append(fmt(bp.getOrElse(5) { 0.0 }))
            .append(",bx:").append(fmt(bp.getOrElse(6) { 0.0 }))
            .append(",by:").append(fmt(bp.getOrElse(7) { 0.0 }))
            .append(",bz:").append(fmt(bp.getOrElse(8) { 0.0 }))
            .append(",dist4:")
            .append(fmt(bd.getOrElse(0) { 0.0 })).append(';')
            .append(fmt(bd.getOrElse(1) { 0.0 })).append(';')
            .append(fmt(bd.getOrElse(2) { 0.0 })).append(';')
            .append(fmt(bd.getOrElse(3) { 0.0 })).append('\n')

        val s1 = record.stage1
        sb.append("stage1_2d=")
            .append("rx:").append(fmt(s1.rx))
            .append(",ry:").append(fmt(s1.ry))
            .append(",rz:").append(fmt(s1.rz))
            .append(",du_px:").append(fmt(s1.duPx))
            .append(",dv_px:").append(fmt(s1.dvPx))
            .append(",edge_score_2d:").append(fmt(s1.edgeScore2d))
            .append(",coverage_pct:").append(fmt(s1.coveragePct))
            .append(",t_min_c:").append(fmt(s1.tMinC))
            .append(",t_p02_c:").append(fmt(s1.tP02C))
            .append(",t_p98_c:").append(fmt(s1.tP98C))
            .append(",t_max_c:").append(fmt(s1.tMaxC))
            .append(",accepted:").append(s1.accepted).append('\n')

        val s2 = record.stage2F3
        if (s2 == null) {
            sb.append("stage2_3d_f3=pending\n")
        } else {
            val p = s2.params9
            sb.append("stage2_3d_f3=")
                .append("f_th:").append(fmt(p.getOrElse(0) { bp.getOrElse(0) { 296.03216 } }))
                .append(",cx_th:").append(fmt(p.getOrElse(1) { bp.getOrElse(1) { 131.9643 } }))
                .append(",cy_th:").append(fmt(p.getOrElse(2) { bp.getOrElse(2) { 99.99364 } }))
                .append(",rx:").append(fmt(p.getOrElse(3) { 0.0 }))
                .append(",ry:").append(fmt(p.getOrElse(4) { 0.0 }))
                .append(",rz:").append(fmt(p.getOrElse(5) { 0.0 }))
                .append(",bx:").append(fmt(p.getOrElse(6) { 0.0 }))
                .append(",by:").append(fmt(p.getOrElse(7) { 0.0 }))
                .append(",bz:").append(fmt(p.getOrElse(8) { 0.0 }))
                .append(",score:").append(fmt(s2.f3Score))
                .append(",coverage_pct:").append(fmt(s2.coveragePct))
                .append(",accepted:").append(s2.accepted).append('\n')
        }
        return sb.toString()
    }

    /**
     * Parses a serialized per-frame alignment `.txt` back into [FrameAlignmentRecord], or returns `null` if invalid.
     */
    fun parseFrameAlignmentTxt(text: String): FrameAlignmentRecord? {
        val lines = text.lineSequence().map { it.trim() }.filter { it.isNotEmpty() }.toList()
        if (lines.isEmpty() || !lines.any { it.startsWith("# visloc-moge-thermal-align") }) return null

        val kv = HashMap<String, String>()
        for (line in lines) {
            if (line.startsWith("#")) continue
            val eq = line.indexOf('=')
            if (eq <= 0) continue
            kv[line.substring(0, eq).trim()] = line.substring(eq + 1).trim()
        }

        val frameStem = kv["frame_stem"]?.takeIf { it.isNotEmpty() } ?: return null
        val rgbFile = kv["rgb_file"]?.takeIf { it.isNotEmpty() } ?: return null
        val rawFile = kv["raw_file"]?.takeIf { it.isNotEmpty() && it != "none" && it != "null" }
        val matFile = kv["mat_file"]?.takeIf { it.isNotEmpty() && it != "none" && it != "null" }
        val syncSkewMs = kv["sync_skew_ms"]?.takeIf { it != "none" && it != "null" }?.toLongOrNull()
        val imuDeltaDeg = kv["imu_delta_deg"]?.toDoubleOrNull() ?: 0.0
        val rgbSharpness = kv["rgb_sharpness"]?.toDoubleOrNull() ?: 0.0
        val thermalInvert180 = kv["thermal_invert_180"]?.toBooleanStrictOrNull() ?: false
        val keyframeScore = kv["keyframe_score"]?.toDoubleOrNull() ?: 0.0

        val baseDefaults = ThermalGeometryEngine.DepthF2Calibration().params9
        val baseMap = parseColonPairs(kv["thermal_base"])
        val baseFTh = baseMap["f_th"]?.toDoubleOrNull() ?: baseDefaults[0]
        val baseCxTh = baseMap["cx_th"]?.toDoubleOrNull() ?: baseDefaults[1]
        val baseCyTh = baseMap["cy_th"]?.toDoubleOrNull() ?: baseDefaults[2]

        val s1Raw = kv["stage1_2d"] ?: return null
        val s1Map = parseColonPairs(s1Raw)
        val stage1 = Stage1Alignment2D(
            rx = s1Map["rx"]?.toDoubleOrNull() ?: return null,
            ry = s1Map["ry"]?.toDoubleOrNull() ?: return null,
            rz = s1Map["rz"]?.toDoubleOrNull() ?: return null,
            duPx = s1Map["du_px"]?.toDoubleOrNull() ?: 0.0,
            dvPx = s1Map["dv_px"]?.toDoubleOrNull() ?: 0.0,
            edgeScore2d = s1Map["edge_score_2d"]?.toDoubleOrNull() ?: 0.0,
            coveragePct = s1Map["coverage_pct"]?.toDoubleOrNull() ?: 0.0,
            tMinC = s1Map["t_min_c"]?.toDoubleOrNull() ?: 0.0,
            tP02C = s1Map["t_p02_c"]?.toDoubleOrNull() ?: 0.0,
            tP98C = s1Map["t_p98_c"]?.toDoubleOrNull() ?: 0.0,
            tMaxC = s1Map["t_max_c"]?.toDoubleOrNull() ?: 0.0,
            accepted = s1Map["accepted"]?.toBooleanStrictOrNull() ?: false,
        )

        val s2Raw = kv["stage2_3d_f3"]
        val stage2F3 = if (s2Raw == null || s2Raw == "pending" || s2Raw == "none") {
            null
        } else {
            val s2Map = parseColonPairs(s2Raw)
            val rx = s2Map["rx"]?.toDoubleOrNull()
            val ry = s2Map["ry"]?.toDoubleOrNull()
            val rz = s2Map["rz"]?.toDoubleOrNull()
            val bx = s2Map["bx"]?.toDoubleOrNull()
            val by = s2Map["by"]?.toDoubleOrNull()
            val bz = s2Map["bz"]?.toDoubleOrNull()
            if (rx != null && ry != null && rz != null && bx != null && by != null && bz != null) {
                val fTh = s2Map["f_th"]?.toDoubleOrNull() ?: baseFTh
                val cxTh = s2Map["cx_th"]?.toDoubleOrNull() ?: (baseCxTh + stage1.duPx)
                val cyTh = s2Map["cy_th"]?.toDoubleOrNull() ?: (baseCyTh + stage1.dvPx)
                Stage2Alignment3DF3(
                    params9 = doubleArrayOf(fTh, cxTh, cyTh, rx, ry, rz, bx, by, bz),
                    f3Score = s2Map["score"]?.toDoubleOrNull() ?: 0.0,
                    accepted = s2Map["accepted"]?.toBooleanStrictOrNull() ?: false,
                    coveragePct = s2Map["coverage_pct"]?.toDoubleOrNull() ?: stage1.coveragePct,
                )
            } else {
                null
            }
        }

        return FrameAlignmentRecord(
            frameStem = frameStem,
            rgbFileName = rgbFile,
            rawFileName = rawFile,
            matFileName = matFile,
            syncSkewMs = syncSkewMs,
            imuDeltaDeg = imuDeltaDeg,
            rgbSharpness = rgbSharpness,
            thermalInvert180 = thermalInvert180,
            keyframeScore = keyframeScore,
            stage1 = stage1,
            stage2F3 = stage2F3,
        )
    }

    /**
     * Serializes ranked frame alignment summaries and recommended keyframe selections into a TSV `.txt` table.
     */
    fun serializeAlignmentSummaryTxt(
        records: List<FrameAlignmentRecord>,
        selectedKeyframeIndices: IntArray,
    ): String {
        val kfSet = HashSet<Int>(selectedKeyframeIndices.size * 2 + 1)
        for (idx in selectedKeyframeIndices) kfSet.add(idx)

        val indexed = records.indices.sortedWith { a, b ->
            val cmp = records[b].keyframeScore.compareTo(records[a].keyframeScore)
            if (cmp != 0) cmp else a.compareTo(b)
        }

        val sb = StringBuilder(512 + records.size * 96)
        sb.append(SUMMARY_HEADER).append('\n')
        sb.append("# total_frames=").append(records.size)
            .append(" recommended_kf_count=").append(selectedKeyframeIndices.size)
            .append(" recommended_indices=").append(selectedKeyframeIndices.joinToString(","))
            .append('\n')
        sb.append("# rank\tframe_idx\tframe_stem\tkf_score\trgb_sharpness\tsync_skew_ms\timu_delta_deg\tedge_score_2d\tcoverage_pct\tf3_score\tf3_accepted\trecommended_kf\n")

        for ((rankIdx, origIdx) in indexed.withIndex()) {
            val r = records[origIdx]
            val f3 = r.stage2F3
            sb.append(rankIdx + 1).append('\t')
                .append(origIdx).append('\t')
                .append(r.frameStem).append('\t')
                .append(fmt(r.keyframeScore)).append('\t')
                .append(fmt(r.rgbSharpness)).append('\t')
                .append(r.syncSkewMs?.toString() ?: "none").append('\t')
                .append(fmt(r.imuDeltaDeg)).append('\t')
                .append(fmt(r.stage1.edgeScore2d)).append('\t')
                .append(fmt(r.stage1.coveragePct)).append('\t')
                .append(f3?.let { fmt(it.f3Score) } ?: "none").append('\t')
                .append(f3?.accepted?.toString() ?: "none").append('\t')
                .append(kfSet.contains(origIdx)).append('\n')
        }
        return sb.toString()
    }

    /**
     * Parses `alignment_summary.txt` back into [AlignmentSummaryRow] entries.
     */
    fun parseAlignmentSummaryTxt(text: String): List<AlignmentSummaryRow> {
        val rows = ArrayList<AlignmentSummaryRow>()
        for (rawLine in text.lineSequence()) {
            val line = rawLine.trim()
            if (line.isEmpty() || line.startsWith("#")) continue
            val cols = if (line.contains('\t')) line.split('\t') else line.split(Regex("\\s+"))
            if (cols.size < 12) continue
            val rank = cols[0].trim().toIntOrNull() ?: continue
            val frameIndex = cols[1].trim().toIntOrNull() ?: continue
            val frameStem = cols[2].trim()
            val keyframeScore = cols[3].trim().toDoubleOrNull() ?: continue
            val rgbSharpness = cols[4].trim().toDoubleOrNull() ?: continue
            val skewStr = cols[5].trim()
            val syncSkewMs = if (skewStr == "none" || skewStr == "null") null else skewStr.toLongOrNull()
            val imuDeltaDeg = cols[6].trim().toDoubleOrNull() ?: continue
            val edgeScore2d = cols[7].trim().toDoubleOrNull() ?: continue
            val coveragePct = cols[8].trim().toDoubleOrNull() ?: continue
            val f3ScoreStr = cols[9].trim()
            val f3Score = if (f3ScoreStr == "none" || f3ScoreStr == "null") null else f3ScoreStr.toDoubleOrNull()
            val f3AccStr = cols[10].trim()
            val f3Accepted = if (f3AccStr == "none" || f3AccStr == "null") null else f3AccStr.toBooleanStrictOrNull()
            val isRecommendedKf = cols[11].trim().toBooleanStrictOrNull() ?: false
            rows.add(
                AlignmentSummaryRow(
                    rank = rank,
                    frameIndex = frameIndex,
                    frameStem = frameStem,
                    keyframeScore = keyframeScore,
                    rgbSharpness = rgbSharpness,
                    syncSkewMs = syncSkewMs,
                    imuDeltaDeg = imuDeltaDeg,
                    edgeScore2d = edgeScore2d,
                    coveragePct = coveragePct,
                    f3Score = f3Score,
                    f3Accepted = f3Accepted,
                    isRecommendedKf = isRecommendedKf,
                ),
            )
        }
        return rows
    }

    private fun parseColonPairs(raw: String?): Map<String, String> {
        if (raw.isNullOrBlank()) return emptyMap()
        val out = HashMap<String, String>()
        for (token in raw.split(',')) {
            val idx = token.indexOf(':')
            if (idx <= 0) continue
            out[token.substring(0, idx).trim()] = token.substring(idx + 1).trim()
        }
        return out
    }

    private fun fmt(v: Double, decimals: Int = 6): String {
        if (!v.isFinite()) return "0"
        val absV = abs(v)
        if (absV > 1e11) return v.toString()
        var pow10 = 1L
        repeat(decimals) { pow10 *= 10L }
        val scaled = (absV * pow10.toDouble()).roundToLong()
        if (scaled == 0L) {
            return if (decimals <= 0) "0" else "0." + "0".repeat(decimals)
        }
        val intPart = scaled / pow10
        val fracPart = scaled % pow10
        val sign = if (v < 0.0) "-" else ""
        if (decimals <= 0) return "$sign$intPart"
        val fracStr = fracPart.toString().padStart(decimals, '0')
        return "$sign$intPart.$fracStr"
    }
}
