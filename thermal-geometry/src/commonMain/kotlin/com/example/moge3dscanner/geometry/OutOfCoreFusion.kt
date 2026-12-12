package com.example.moge3dscanner.geometry

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Pure Kotlin Multiplatform out-of-core streaming multi-view fusion, Tier-1/Tier-2 thermal Z-buffer
 * chunk processing, thermal-only chunk compaction, and incremental Sim(3) window stitching.
 *
 * Keeps peak JVM RAM bounded to a single active [ThermalGeometryEngine.UnprojectedView] / view chunk
 * instead of materializing all views simultaneously while matching [ThermalGeometryEngine.runMultiViewFusionPanoramic]
 * and [ThermalGeometryEngine.fuseDualTierThermalMesh] mathematically.
 */
object OutOfCoreFusion {

    data class ViewThermalZbufMeta(
        val perViewP9: DoubleArray,
        val f3Accepted: Boolean,
        val f3Score: Double,
        val fMoge: Double,
        val fRgbEff: Double,
        val zbWorld: FloatArray,
    ) {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is ViewThermalZbufMeta) return false
            return perViewP9.contentEquals(other.perViewP9) &&
                f3Accepted == other.f3Accepted &&
                f3Score == other.f3Score &&
                fMoge == other.fMoge &&
                fRgbEff == other.fRgbEff &&
                zbWorld.contentEquals(other.zbWorld)
        }

        override fun hashCode(): Int {
            var result = perViewP9.contentHashCode()
            result = 31 * result + f3Accepted.hashCode()
            result = 31 * result + f3Score.hashCode()
            result = 31 * result + fMoge.hashCode()
            result = 31 * result + fRgbEff.hashCode()
            result = 31 * result + zbWorld.contentHashCode()
            return result
        }
    }

    data class StreamedViewMeshChunk(
        val viewIdx: Int,
        val vertOffset: Int,
        val positions: FloatArray,
        val normals: FloatArray,
        val colorsRgbU8: ByteArray,
        val indices: IntArray,
        val ownTempC: FloatArray,
    ) {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is StreamedViewMeshChunk) return false
            return viewIdx == other.viewIdx &&
                vertOffset == other.vertOffset &&
                positions.contentEquals(other.positions) &&
                normals.contentEquals(other.normals) &&
                colorsRgbU8.contentEquals(other.colorsRgbU8) &&
                indices.contentEquals(other.indices) &&
                ownTempC.contentEquals(other.ownTempC)
        }

        override fun hashCode(): Int {
            var result = viewIdx
            result = 31 * result + vertOffset
            result = 31 * result + positions.contentHashCode()
            result = 31 * result + normals.contentHashCode()
            result = 31 * result + colorsRgbU8.contentHashCode()
            result = 31 * result + indices.contentHashCode()
            result = 31 * result + ownTempC.contentHashCode()
            return result
        }
    }

    data class ThermalChunkSubmesh(
        val positions: FloatArray,
        val normals: FloatArray,
        val colorsU8: ByteArray,
        val indices: IntArray,
    ) {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is ThermalChunkSubmesh) return false
            return positions.contentEquals(other.positions) &&
                normals.contentEquals(other.normals) &&
                colorsU8.contentEquals(other.colorsU8) &&
                indices.contentEquals(other.indices)
        }

        override fun hashCode(): Int {
            var result = positions.contentHashCode()
            result = 31 * result + normals.contentHashCode()
            result = 31 * result + colorsU8.contentHashCode()
            result = 31 * result + indices.contentHashCode()
            return result
        }
    }

    /**
     * Streaming counterpart of [ThermalGeometryEngine.runMultiViewFusionPanoramic] that loads one
     * `(UnprojectedView, LoopViMPoseView)` pair in Pass 1 (Stage A) and one `UnprojectedView` at a
     * time in Pass 2 (Stage B + Stage C), letting each view go out of scope immediately.
     */
    fun runMultiViewFusionStreamed(
        sCount: Int,
        loadSimPair: (Int) -> Pair<ThermalGeometryEngine.UnprojectedView, ThermalGeometryEngine.LoopViMPoseView>,
        loadCloudView: (Int) -> ThermalGeometryEngine.UnprojectedView,
        sampleStep: Int = 5,
        cloudStride: Int = 3,
        svH: Int = ThermalGeometryEngine.SOLV_H,
        svW: Int = ThermalGeometryEngine.SOLV_W,
    ): ThermalGeometryEngine.MultiViewFusionResult {
        require(sCount > 0) { "sCount must be > 0" }

        val simAs = ArrayList<ThermalGeometryEngine.Sim3Result>(sCount)
        val initScales = DoubleArray(sCount)

        for (s in 0 until sCount) {
            val (uv, sv) = loadSimPair(s)
            val p10 = ThermalGeometryEngine.percentileOf(sv.conf, 10.0)
            val p30 = ThermalGeometryEngine.percentileOf(sv.conf, 30.0)
            val p90 = ThermalGeometryEngine.percentileOf(sv.conf, 90.0)
            val confSpan = max((p90 - p10).toDouble(), 1e-4)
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

            val simA = ThermalGeometryEngine.solveRobustUmeyamaSim3(
                srcArr.copyOf(cnt * 3),
                dstArr.copyOf(cnt * 3),
                wArr.copyOf(cnt),
                doubleArrayOf(0.05, 50.0),
            )
            simAs.add(simA)
            initScales[s] = simA.scale
        }

        val globalMetricScale = 1.0 / max(ThermalGeometryEngine.medianOf(initScales), 1e-4)
        val fwds = Array(sCount) { s ->
            val r = simAs[s].r
            val vx = -r[0][2]
            val vy = -r[1][2]
            val vz = -r[2][2]
            val vn = sqrt(vx * vx + vy * vy + vz * vz).let { if (it > 0.0) it else 1.0 }
            doubleArrayOf(vx / vn, vy / vn, vz / vn)
        }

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
        var hash: ThermalGeometryEngine.SpatialHash3D? = null
        var ovRad = 0.6
        val gh = 18
        val gw = 24
        val viewTransforms = arrayOfNulls<ThermalGeometryEngine.ViewTransform>(sCount)
        val effCvXforms = arrayOfNulls<ThermalGeometryEngine.EffCvTransform>(sCount)
        val dAList = ArrayList<Double>(sCount)
        val dBList = ArrayList<Double>(sCount)
        val dCList = ArrayList<Double>(sCount)

        for (stepIdx in order.indices) {
            val s = order[stepIdx]
            val simA = simAs[s]
            var sTot = simA.scale * globalMetricScale
            var tTot = doubleArrayOf(
                simA.t[0] * globalMetricScale,
                simA.t[1] * globalMetricScale,
                simA.t[2] * globalMetricScale,
            )
            var rTot = Array(3) { r -> DoubleArray(3) { c -> simA.r[r][c] } }
            var viewSmoothD: FloatArray? = null

            val posCur: FloatArray
            val subUvs: FloatArray
            val nSub: Int
            run {
                val uv = loadCloudView(s)
                val nTotal = uv.ptsCamGltf.size / 3
                nSub = (nTotal + cloudStride - 1) / cloudStride
                posCur = FloatArray(nSub * 3)
                subUvs = FloatArray(nSub * 2)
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
                    val mx = ThermalGeometryEngine.medianOf(xs, aCnt)
                    val my = ThermalGeometryEngine.medianOf(ys, aCnt)
                    val mz = ThermalGeometryEngine.medianOf(zs, aCnt)
                    val rads = DoubleArray(aCnt) { idx ->
                        val dx = xs[idx] - mx; val dy = ys[idx] - my; val dz = zs[idx] - mz
                        sqrt(dx * dx + dy * dy + dz * dz)
                    }
                    val sceneSpan = max(0.15, ThermalGeometryEngine.percentileOf(rads, aCnt, 90.0))
                    ovRad = max(0.14 * sceneSpan, if (sceneSpan < 1.5) 0.035 else 0.35)
                }
                hash = ThermalGeometryEngine.SpatialHash3D(anchorPts.toFloatArray(), ovRad)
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
                        inlCnt >= 20 -> ThermalGeometryEngine.medianOf(inl, inlCnt) * 100.0
                        allCnt > 0 -> ThermalGeometryEngine.medianOf(all, allCnt) * 100.0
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
                        val su = ThermalGeometryEngine.solveWeightedUmeyamaSim3(
                            srcB.copyOf(bCnt * 3),
                            dstB.copyOf(bCnt * 3),
                            wB.copyOf(bCnt),
                            doubleArrayOf(0.70, 1.45),
                        )
                        val tr = (0.5 * (su.r[0][0] + su.r[1][1] + su.r[2][2] - 1.0)).coerceIn(-1.0, 1.0)
                        val angDeg = (acos(tr) * 180.0) / PI
                        if (su.scale in 0.82..1.22 && angDeg <= 8.0) {
                            sTot *= su.scale
                            rTot = ThermalGeometryEngine.mulMat3(su.r, rTot)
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
                    val smoothD = ThermalGeometryEngine.smoothWarpGrid(gridD, gridW, gh, gw, 1.35, 2)
                    viewSmoothD = smoothD
                    for (p in 0 until nSub) {
                        val warp = ThermalGeometryEngine.sampleGridWarp(
                            smoothD, gh, gw, subUvs[2 * p].toDouble(), subUvs[2 * p + 1].toDouble(),
                        )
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
                    hash = ThermalGeometryEngine.SpatialHash3D(anchorPts.toFloatArray(), ovRad)
                }
            }

            viewTransforms[s] = ThermalGeometryEngine.ViewTransform(sTot, rTot, tTot, viewSmoothD, gh, gw)
            val (rCv, tCv) = ThermalGeometryEngine.c2wCvToGltf3x3(rTot, tTot)
            effCvXforms[s] = ThermalGeometryEngine.EffCvTransform(sTot, rCv, tCv)
        }

        val vtArray = Array(sCount) { viewTransforms[it]!! }
        val effArray = Array(sCount) { effCvXforms[it]!! }
        val rMatsGl = vtArray.map { it.rTot }
        fun round2(v: Double): Double = (v * 100.0).roundToInt() / 100.0

        return ThermalGeometryEngine.MultiViewFusionResult(
            viewTransforms = vtArray,
            effCvXforms = effArray,
            registrationOrder = order,
            globalMetricScale = globalMetricScale,
            yawSpanDeg = ThermalGeometryEngine.computeYawSpanDeg(rMatsGl),
            stageAMedianCm = if (dAList.isNotEmpty()) round2(ThermalGeometryEngine.medianOf(dAList.toDoubleArray())) else 0.0,
            stageBMedianCm = if (dBList.isNotEmpty()) round2(ThermalGeometryEngine.medianOf(dBList.toDoubleArray())) else 0.0,
            stageCMedianCm = if (dCList.isNotEmpty()) round2(ThermalGeometryEngine.medianOf(dCList.toDoubleArray())) else 0.0,
        )
    }

    /**
     * Pass-1 per-view out-of-core mesh + Tier-1 Z-buffered radiometric thermal assignment.
     * Holds only a single view in memory while emitting its [StreamedViewMeshChunk] and compact [ViewThermalZbufMeta].
     */
    fun prepareSingleViewMeshAndThermal(
        viewIdx: Int,
        view: ThermalGeometryEngine.UnprojectedView,
        viewTransform: ThermalGeometryEngine.ViewTransform,
        effCvXform: ThermalGeometryEngine.EffCvTransform,
        rawTempC: FloatArray?,
        vertOffset: Int,
        meshStride: Int,
        enableF3: Boolean,
        panoCrop: Boolean,
        rgbCalib: ThermalGeometryEngine.RgbCalibration,
        baseCalib: ThermalGeometryEngine.DepthF2Calibration,
        initialP9: DoubleArray?,
    ): Pair<StreamedViewMeshChunk, ViewThermalZbufMeta> {
        val dist4 = baseCalib.dist4
        val k1 = if (dist4.size > 0) dist4[0] else 0.0
        val k2 = if (dist4.size > 1) dist4[1] else 0.0
        val p1 = if (dist4.size > 2) dist4[2] else 0.0
        val p2 = if (dist4.size > 3) dist4[3] else 0.0

        val cal = ThermalGeometryEngine.calibrateMogePtsToRgbRays(
            ptsCv = view.ptsGridCv,
            validMask = view.validMask,
            h = view.h,
            w = view.w,
            rgbCalib = rgbCalib,
        )
        val ptsCal = cal.ptsCal
        val fMoge = cal.fMoge
        val fRgbEff = cal.fRgbEff

        val validRaw = rawTempC?.takeIf { it.size >= ThermalGeometryEngine.RAW_PIXELS }
        val p9: DoubleArray
        val f3Accepted: Boolean
        val f3Score: Double
        if (enableF3 && validRaw != null) {
            val f3Res = ThermalGeometryEngine.optimizeF3PerViewRot(
                ptsCalAll = arrayOf(ptsCal),
                validMasks = arrayOf(view.validMask),
                rgbU8All = arrayOf(view.rgbU8),
                rawTempsAll = arrayOf(validRaw),
                baseP9 = baseCalib.params9,
                dist4 = dist4,
                h = view.h,
                w = view.w,
                depthSafeAll = arrayOf(view.depthSafe),
                fMogeAll = doubleArrayOf(fMoge),
                rgbCalib = rgbCalib,
                optimizeBaseline = true,
                initialPerViewP9 = if (initialP9 != null) arrayOf(initialP9) else null,
            )
            p9 = f3Res.perViewP9[0]
            f3Accepted = f3Res.accepted[0]
            f3Score = f3Res.scores[0]
        } else {
            p9 = initialP9?.takeIf { it.size == 9 }?.copyOf() ?: baseCalib.params9.copyOf()
            f3Accepted = false
            f3Score = 0.0
        }

        val grid = ThermalGeometryEngine.buildViewGridMesh(view, viewTransform, meshStride, vertOffset, panoCrop)
        val localVerts = grid.positions.size / 3
        val ownTempC = FloatArray(localVerts) { Float.NaN }
        val zbWorld = FloatArray(ThermalGeometryEngine.RAW_PIXELS) { 1e6f }

        if (validRaw != null) {
            val fTh = p9[0]; val cxTh = p9[1]; val cyTh = p9[2]
            val rRig = ThermalGeometryEngine.eulerRotMat(p9[3], p9[4], p9[5])
            val r00 = rRig[0][0]; val r01 = rRig[0][1]; val r02 = rRig[0][2]
            val r10 = rRig[1][0]; val r11 = rRig[1][1]; val r12 = rRig[1][2]
            val r20 = rRig[2][0]; val r21 = rRig[2][1]; val r22 = rRig[2][2]
            val tx = p9[6]; val ty = p9[7]; val tz = p9[8]
            val uvH = view.h
            val uvW = view.w
            val nPix = uvH * uvW

            val (ptsOcc, occMask) = ThermalGeometryEngine.buildHoleFreeOcclusionPts(view.depthSafe, uvH, uvW, fMoge, rgbCalib)
            val zbMin = ThermalGeometryEngine.buildThermalOcclusionZBuffer(ptsOcc, occMask, nPix, p9, dist4)

            val uArr = FloatArray(nPix) { -10f }
            val vArr = FloatArray(nPix) { -10f }
            val zThArr = FloatArray(nPix) { 1e6f }
            val fovFlag = ByteArray(nPix)

            for (p in 0 until nPix) {
                if (view.validMask[p].toInt() == 0) continue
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
                if (u < 0.5 || u > ThermalGeometryEngine.RAW_W - 1.5 || v < 0.5 || v > ThermalGeometryEngine.RAW_H - 1.5) continue

                uArr[p] = u.toFloat()
                vArr[p] = v.toFloat()
                zThArr[p] = ptz.toFloat()
                fovFlag[p] = 1
            }

            for (v in 0 until localVerts) {
                val sp = grid.srcMap[v]
                if (fovFlag[sp].toInt() == 0) continue
                val ui = uArr[sp].roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_W - 1)
                val vi = vArr[sp].roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_H - 1)
                if (zThArr[sp] <= zbMin[vi * ThermalGeometryEngine.RAW_W + ui] * 1.10f + 0.06f) {
                    ownTempC[v] = ThermalGeometryEngine.bilinearSample(
                        validRaw, ThermalGeometryEngine.RAW_H, ThermalGeometryEngine.RAW_W,
                        uArr[sp].toDouble(), vArr[sp].toDouble(),
                    )
                }
            }

            val si = effCvXform.s.toFloat()
            for (q in 0 until ThermalGeometryEngine.RAW_PIXELS) {
                zbWorld[q] = if (zbMin[q] < 1e5f) zbMin[q] * si else 1e6f
            }
        }

        val chunk = StreamedViewMeshChunk(
            viewIdx = viewIdx,
            vertOffset = vertOffset,
            positions = grid.positions,
            normals = grid.normals,
            colorsRgbU8 = grid.colorsRgbU8,
            indices = grid.indices,
            ownTempC = ownTempC,
        )
        val meta = ViewThermalZbufMeta(
            perViewP9 = p9,
            f3Accepted = f3Accepted,
            f3Score = f3Score,
            fMoge = fMoge,
            fRgbEff = fRgbEff,
            zbWorld = zbWorld,
        )
        return Pair(chunk, meta)
    }

    /**
     * Pass-2 Tier-2 cross-view radiometric blending over a single chunk's [positions] and [ownTempC].
     * Matches [ThermalGeometryEngine.fuseDualTierThermalMesh] bit-for-bit without keeping all views' meshes in RAM.
     */
    fun blendCrossViewThermalForChunk(
        viewIdx: Int,
        positions: FloatArray,
        ownTempC: FloatArray,
        effCvXforms: Array<ThermalGeometryEngine.EffCvTransform>,
        zbufMetas: List<ViewThermalZbufMeta>,
        rawTempsAll: List<FloatArray>,
        dist4: DoubleArray,
    ): Pair<FloatArray, DoubleArray> {
        val localVerts = positions.size / 3
        val sCount = effCvXforms.size
        if (sCount <= 1 || localVerts == 0) {
            return Pair(ownTempC.copyOf(), DoubleArray(0))
        }

        val k1 = if (dist4.size > 0) dist4[0] else 0.0
        val k2 = if (dist4.size > 1) dist4[1] else 0.0
        val p1 = if (dist4.size > 2) dist4[2] else 0.0
        val p2 = if (dist4.size > 3) dist4[3] else 0.0

        val crossTSum = DoubleArray(localVerts)
        val crossWSum = DoubleArray(localVerts)
        val dtDiffs = ArrayList<Double>()

        for (j in 0 until sCount) {
            if (j >= zbufMetas.size || j >= rawTempsAll.size) continue
            val rawJ = rawTempsAll[j]
            if (rawJ.size < ThermalGeometryEngine.RAW_PIXELS) continue

            val eff = effCvXforms[j]
            val sj = eff.s
            val rt = ThermalGeometryEngine.transpose3(eff.rCv)
            val tcvJ = eff.tCv
            val meta = zbufMetas[j]
            val p9 = meta.perViewP9
            val fTh = p9[0]; val cxTh = p9[1]; val cyTh = p9[2]
            val rRig = ThermalGeometryEngine.eulerRotMat(p9[3], p9[4], p9[5])
            val rr00 = rRig[0][0]; val rr01 = rRig[0][1]; val rr02 = rRig[0][2]
            val rr10 = rRig[1][0]; val rr11 = rRig[1][1]; val rr12 = rRig[1][2]
            val rr20 = rRig[2][0]; val rr21 = rRig[2][1]; val rr22 = rRig[2][2]
            val tx = p9[6]; val ty = p9[7]; val tz = p9[8]
            val focalScale = meta.fRgbEff / meta.fMoge
            val zbJ = meta.zbWorld

            for (v in 0 until localVerts) {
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
                if (u < 0.5 || u > ThermalGeometryEngine.RAW_W - 1.5 || vv < 0.5 || vv > ThermalGeometryEngine.RAW_H - 1.5) continue
                val ui = u.roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_W - 1)
                val vi = vv.roundToInt().coerceIn(0, ThermalGeometryEngine.RAW_H - 1)
                val zb = zbJ[vi * ThermalGeometryEngine.RAW_W + ui]
                val zWorld = ptz * sj
                if (!(zb < 1e5f && zWorld <= zb * 1.22 + 0.40)) continue

                val tSamp = ThermalGeometryEngine.bilinearSample(rawJ, ThermalGeometryEngine.RAW_H, ThermalGeometryEngine.RAW_W, u, vv)
                if (ownTempC[v].isFinite() && j != viewIdx) {
                    dtDiffs.add(abs(tSamp - ownTempC[v]).toDouble())
                }
                val rc2x = (u - 128.0) / 128.0
                val rc2y = (vv - 96.0) / 96.0
                val w = exp(-1.5 * (rc2x * rc2x + rc2y * rc2y)) / max(zWorld, 1.0)
                crossTSum[v] += tSamp * w
                crossWSum[v] += w
            }
        }

        val blended = FloatArray(localVerts) { v ->
            when {
                ownTempC[v].isFinite() -> ownTempC[v]
                crossWSum[v] > 0.0 -> (crossTSum[v] / crossWSum[v]).toFloat()
                else -> Float.NaN
            }
        }
        return Pair(blended, dtDiffs.toDoubleArray())
    }

    /**
     * Extracts and compacts only triangles whose 3 vertices all carry finite thermal readings for one
     * streamed view chunk, offsetting emitted triangle indices by [thVertOffset].
     */
    fun extractThermalChunkSubmesh(
        positions: FloatArray,
        normals: FloatArray,
        colorsThermalU8: ByteArray,
        globalIndices: IntArray,
        viewVertOffset: Int,
        tempC: FloatArray,
        thVertOffset: Int,
    ): ThermalChunkSubmesh {
        val localVerts = positions.size / 3
        val thFacesTmp = IntArray(globalIndices.size)
        var thFaceLen = 0
        var tIdx = 0
        while (tIdx + 2 < globalIndices.size) {
            val a = globalIndices[tIdx] - viewVertOffset
            val b = globalIndices[tIdx + 1] - viewVertOffset
            val c = globalIndices[tIdx + 2] - viewVertOffset
            if (a in 0 until localVerts &&
                b in 0 until localVerts &&
                c in 0 until localVerts &&
                tempC[a].isFinite() && tempC[b].isFinite() && tempC[c].isFinite()
            ) {
                thFacesTmp[thFaceLen++] = a
                thFacesTmp[thFaceLen++] = b
                thFacesTmp[thFaceLen++] = c
            }
            tIdx += 3
        }

        val usedTh = IntArray(localVerts) { -1 }
        var thVertCount = 0
        for (k in 0 until thFaceLen) {
            val vi = thFacesTmp[k]
            if (usedTh[vi] < 0) usedTh[vi] = thVertCount++
        }
        val thOnlyPositions = FloatArray(thVertCount * 3)
        val thOnlyNormals = FloatArray(thVertCount * 3)
        val thOnlyColorsU8 = ByteArray(thVertCount * 3)
        for (v in 0 until localVerts) {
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
        val thOnlyIndices = IntArray(thFaceLen) { k -> usedTh[thFacesTmp[k]] + thVertOffset }
        return ThermalChunkSubmesh(thOnlyPositions, thOnlyNormals, thOnlyColorsU8, thOnlyIndices)
    }

    /**
     * Incrementally chains a single LoopViM window's output into [existingAnchors] via robust Umeyama
     * Sim(3) over shared high-confidence (`conf >= p30`) points, returning ONLY newly transformed poses.
     */
    fun stitchWindowIntoAnchors(
        chunk: IntArray,
        windowPoses: List<ThermalGeometryEngine.LoopViMPoseView>,
        existingAnchors: Map<Int, ThermalGeometryEngine.LoopViMPoseView>,
        sampleStride: Int = 4,
    ): Map<Int, ThermalGeometryEngine.LoopViMPoseView> {
        val out = LinkedHashMap<Int, ThermalGeometryEngine.LoopViMPoseView>()
        val localCount = kotlin.math.min(chunk.size, windowPoses.size)
        if (localCount == 0) return out

        if (existingAnchors.isEmpty()) {
            for (li in 0 until localCount) {
                out[chunk[li]] = windowPoses[li]
            }
            return out
        }

        val sharedPairs = ArrayList<Pair<ThermalGeometryEngine.LoopViMPoseView, ThermalGeometryEngine.LoopViMPoseView>>()
        for (li in 0 until localCount) {
            val anchor = existingAnchors[chunk[li]]
            if (anchor != null) {
                sharedPairs.add(Pair(windowPoses[li], anchor))
            }
        }

        val stepReq = max(1, sampleStride)
        val sim = if (sharedPairs.isNotEmpty()) {
            val srcList = ArrayList<Double>()
            val dstList = ArrayList<Double>()
            val wList = ArrayList<Double>()

            fun collectPairs(strideVal: Int, useP30Filter: Boolean) {
                srcList.clear()
                dstList.clear()
                wList.clear()
                for ((srcView, dstView) in sharedPairs) {
                    val nPts = kotlin.math.min(
                        kotlin.math.min(srcView.conf.size, dstView.conf.size),
                        kotlin.math.min(srcView.worldPtsGl.size / 3, dstView.worldPtsGl.size / 3),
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
                                wList.add(kotlin.math.min(cs, cd).toDouble().coerceAtLeast(1e-3))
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
            if (existingAnchors.containsKey(kfIdx)) continue
            out[kfIdx] = transformPoseView(windowPoses[li], sim)
        }
        return out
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
}
