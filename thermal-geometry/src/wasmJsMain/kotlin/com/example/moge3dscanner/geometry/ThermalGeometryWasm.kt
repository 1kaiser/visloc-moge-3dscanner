@file:OptIn(ExperimentalWasmJsInterop::class, ExperimentalJsExport::class)

package com.example.moge3dscanner.geometry

import kotlin.js.ExperimentalJsExport
import kotlin.js.ExperimentalWasmJsInterop
import kotlin.js.JsAny
import kotlin.js.JsArray
import kotlin.js.JsExport
import kotlin.js.JsReference
import kotlin.js.get
import kotlin.js.js
import kotlin.js.toJsReference

// -----------------------------------------------------------------------------
// Standard ES TypedArray Interop (zero external dependency on kotlinx-browser)
// -----------------------------------------------------------------------------

external class Uint8Array(length: Int) : JsAny {
    val length: Int
}

external class Int32Array(length: Int) : JsAny {
    val length: Int
}

external class Float32Array(length: Int) : JsAny {
    val length: Int
}

external class Float64Array(length: Int) : JsAny {
    val length: Int
}

private fun u8Get(arr: Uint8Array, i: Int): Int = js("arr[i]")
private fun u8Set(arr: Uint8Array, i: Int, v: Int): Unit = js("{ arr[i] = v; }")
private fun i32Get(arr: Int32Array, i: Int): Int = js("arr[i]")
private fun i32Set(arr: Int32Array, i: Int, v: Int): Unit = js("{ arr[i] = v; }")
private fun f32Get(arr: Float32Array, i: Int): Float = js("arr[i]")
private fun f32Set(arr: Float32Array, i: Int, v: Float): Unit = js("{ arr[i] = v; }")
private fun f64Get(arr: Float64Array, i: Int): Double = js("arr[i]")
private fun f64Set(arr: Float64Array, i: Int, v: Double): Unit = js("{ arr[i] = v; }")

internal fun Uint8Array.toByteArray(): ByteArray {
    val n = length
    val out = ByteArray(n)
    for (i in 0 until n) out[i] = u8Get(this, i).toByte()
    return out
}

internal fun ByteArray.toUint8Array(): Uint8Array {
    val out = Uint8Array(size)
    for (i in indices) u8Set(out, i, this[i].toInt() and 0xFF)
    return out
}

internal fun Int32Array.toIntArray(): IntArray {
    val n = length
    val out = IntArray(n)
    for (i in 0 until n) out[i] = i32Get(this, i)
    return out
}

internal fun IntArray.toInt32Array(): Int32Array {
    val out = Int32Array(size)
    for (i in indices) i32Set(out, i, this[i])
    return out
}

internal fun Float32Array.toFloatArray(): FloatArray {
    val n = length
    val out = FloatArray(n)
    for (i in 0 until n) out[i] = f32Get(this, i)
    return out
}

internal fun FloatArray.toFloat32Array(): Float32Array {
    val out = Float32Array(size)
    for (i in indices) f32Set(out, i, this[i])
    return out
}

internal fun Float64Array.toDoubleArray(): DoubleArray {
    val n = length
    val out = DoubleArray(n)
    for (i in 0 until n) out[i] = f64Get(this, i)
    return out
}

internal fun DoubleArray.toFloat64Array(): Float64Array {
    val out = Float64Array(size)
    for (i in indices) f64Set(out, i, this[i])
    return out
}

private fun flatten3x3(m: Array<DoubleArray>): Float64Array {
    val out = DoubleArray(9)
    var k = 0
    for (r in 0 until 3) {
        val row = m[r]
        for (c in 0 until 3) out[k++] = row[c]
    }
    return out.toFloat64Array()
}

private fun <T : Any> unwrapRefList(refs: JsArray<JsReference<T>>): List<T> {
    val n = refs.length
    val out = ArrayList<T>(n)
    for (i in 0 until n) {
        val ref = refs[i] ?: throw IllegalArgumentException("Null JsReference at index $i")
        out.add(ref.get())
    }
    return out
}

// -----------------------------------------------------------------------------
// Structured JS Return Objects
// -----------------------------------------------------------------------------

external interface JsRgbCalibration : JsAny {
    val fx: Double
    val cx: Double
    val cy: Double
    val k1: Double
}

external interface JsDepthF2Calibration : JsAny {
    val params9: Float64Array
    val dist4: Float64Array
}

external interface JsRawThermalFrame : JsAny {
    val rawU16: Int32Array
    val tempC: Float32Array
    val minC: Float
    val medianC: Float
    val maxC: Float
}

external interface JsFocalShiftResult : JsAny {
    val focal: Double
    val shift: Double
    val fovXDeg: Double
    val fovYDeg: Double
}

external interface JsCalibratedRaysResult : JsAny {
    val ptsCal: Float32Array
    val fMoge: Double
    val fRgbEff: Double
}

external interface JsThermalProj : JsAny {
    val u: Double
    val v: Double
    val inR: Boolean
}

external interface JsPoseExtriIntri : JsAny {
    val rCv: Float64Array
    val tCv: Float64Array
    val rGl: Float64Array
    val tGl: Float64Array
    val fx: Double
    val fy: Double
    val cx: Double
    val cy: Double
}

external interface JsUnprojectedViewSummary : JsAny {
    val h: Int
    val w: Int
    val depthSafe: Float32Array
    val validMask: Uint8Array
    val ptsGridGltf: Float32Array
    val ptsGridCv: Float32Array
    val rgbU8: Uint8Array
    val farCap: Float
    val focal: Double
    val shift: Double
    val fovXDeg: Double
    val fovYDeg: Double
    val ptsCamGltf: Float32Array
    val uvs: Float32Array
    val cols: Float32Array
}

external interface JsMultiViewFusionSummary : JsAny {
    val registrationOrder: Int32Array
    val globalMetricScale: Double
    val yawSpanDeg: Double
    val stageAMedianCm: Double
    val stageBMedianCm: Double
    val stageCMedianCm: Double
}

external interface JsFusedThermalMesh : JsAny {
    val positions: Float32Array
    val normals: Float32Array
    val colorsRgbU8: Uint8Array
    val colorsFusedU8: Uint8Array
    val colorsThermalU8: Uint8Array
    val indicesRgb: Int32Array
    val tempC: Float32Array
    val thOnlyPositions: Float32Array
    val thOnlyNormals: Float32Array
    val thOnlyColorsU8: Uint8Array
    val thOnlyIndices: Int32Array
    val vertexCount: Int
    val triCountRgb: Int
    val thOnlyVertCount: Int
    val triCountThOnly: Int
    val coveragePct: Double
    val medianAbsDt: Double?
    val tLo: Double
    val tHi: Double
}

external interface JsSingleViewThermalResult : JsAny {
    val glPositions: Float32Array
    val rawCvPositions: Float32Array
    val rgbColorsFloat: Float32Array
    val fusedColorsFloat: Float32Array
    val thermalOnlyPositions: Float32Array
    val thermalOnlyColorsFloat: Float32Array
    val fused2DRgbU8: Uint8Array
    val mesh: JsFusedThermalMesh
}

private fun makeJsRgbCalibration(fx: Double, cx: Double, cy: Double, k1: Double): JsRgbCalibration =
    js("({ fx: fx, cx: cx, cy: cy, k1: k1 })")

private fun makeJsDepthF2Calibration(params9: Float64Array, dist4: Float64Array): JsDepthF2Calibration =
    js("({ params9: params9, dist4: dist4 })")

private fun makeJsRawThermalFrame(
    rawU16: Int32Array,
    tempC: Float32Array,
    minC: Float,
    medianC: Float,
    maxC: Float,
): JsRawThermalFrame =
    js("({ rawU16: rawU16, tempC: tempC, minC: minC, medianC: medianC, maxC: maxC })")

private fun makeJsFocalShiftResult(
    focal: Double,
    shift: Double,
    fovXDeg: Double,
    fovYDeg: Double,
): JsFocalShiftResult =
    js("({ focal: focal, shift: shift, fovXDeg: fovXDeg, fovYDeg: fovYDeg })")

private fun makeJsCalibratedRaysResult(
    ptsCal: Float32Array,
    fMoge: Double,
    fRgbEff: Double,
): JsCalibratedRaysResult =
    js("({ ptsCal: ptsCal, fMoge: fMoge, fRgbEff: fRgbEff })")

private fun makeJsThermalProj(u: Double, v: Double, inR: Boolean): JsThermalProj =
    js("({ u: u, v: v, inR: inR })")

private fun makeJsPoseExtriIntri(
    rCv: Float64Array,
    tCv: Float64Array,
    rGl: Float64Array,
    tGl: Float64Array,
    fx: Double,
    fy: Double,
    cx: Double,
    cy: Double,
): JsPoseExtriIntri =
    js("({ rCv: rCv, tCv: tCv, rGl: rGl, tGl: tGl, fx: fx, fy: fy, cx: cx, cy: cy })")

private fun makeJsUnprojectedViewSummary(
    h: Int,
    w: Int,
    depthSafe: Float32Array,
    validMask: Uint8Array,
    ptsGridGltf: Float32Array,
    ptsGridCv: Float32Array,
    rgbU8: Uint8Array,
    farCap: Float,
    focal: Double,
    shift: Double,
    fovXDeg: Double,
    fovYDeg: Double,
    ptsCamGltf: Float32Array,
    uvs: Float32Array,
    cols: Float32Array,
): JsUnprojectedViewSummary =
    js(
        "({ h: h, w: w, depthSafe: depthSafe, validMask: validMask, ptsGridGltf: ptsGridGltf, " +
            "ptsGridCv: ptsGridCv, rgbU8: rgbU8, farCap: farCap, focal: focal, shift: shift, " +
            "fovXDeg: fovXDeg, fovYDeg: fovYDeg, ptsCamGltf: ptsCamGltf, uvs: uvs, cols: cols })"
    )

private fun makeJsMultiViewFusionSummary(
    registrationOrder: Int32Array,
    globalMetricScale: Double,
    yawSpanDeg: Double,
    stageAMedianCm: Double,
    stageBMedianCm: Double,
    stageCMedianCm: Double,
): JsMultiViewFusionSummary =
    js(
        "({ registrationOrder: registrationOrder, globalMetricScale: globalMetricScale, " +
            "yawSpanDeg: yawSpanDeg, stageAMedianCm: stageAMedianCm, " +
            "stageBMedianCm: stageBMedianCm, stageCMedianCm: stageCMedianCm })"
    )

private fun makeJsFusedThermalMesh(
    positions: Float32Array,
    normals: Float32Array,
    colorsRgbU8: Uint8Array,
    colorsFusedU8: Uint8Array,
    colorsThermalU8: Uint8Array,
    indicesRgb: Int32Array,
    tempC: Float32Array,
    thOnlyPositions: Float32Array,
    thOnlyNormals: Float32Array,
    thOnlyColorsU8: Uint8Array,
    thOnlyIndices: Int32Array,
    vertexCount: Int,
    triCountRgb: Int,
    thOnlyVertCount: Int,
    triCountThOnly: Int,
    coveragePct: Double,
    medianAbsDt: Double?,
    tLo: Double,
    tHi: Double,
): JsFusedThermalMesh =
    js(
        "({ positions: positions, normals: normals, colorsRgbU8: colorsRgbU8, colorsFusedU8: colorsFusedU8, " +
            "colorsThermalU8: colorsThermalU8, indicesRgb: indicesRgb, tempC: tempC, " +
            "thOnlyPositions: thOnlyPositions, thOnlyNormals: thOnlyNormals, thOnlyColorsU8: thOnlyColorsU8, " +
            "thOnlyIndices: thOnlyIndices, vertexCount: vertexCount, triCountRgb: triCountRgb, " +
            "thOnlyVertCount: thOnlyVertCount, triCountThOnly: triCountThOnly, coveragePct: coveragePct, " +
            "medianAbsDt: medianAbsDt, tLo: tLo, tHi: tHi })"
    )

private fun makeJsSingleViewThermalResult(
    glPositions: Float32Array,
    rawCvPositions: Float32Array,
    rgbColorsFloat: Float32Array,
    fusedColorsFloat: Float32Array,
    thermalOnlyPositions: Float32Array,
    thermalOnlyColorsFloat: Float32Array,
    fused2DRgbU8: Uint8Array,
    mesh: JsFusedThermalMesh,
): JsSingleViewThermalResult =
    js(
        "({ glPositions: glPositions, rawCvPositions: rawCvPositions, rgbColorsFloat: rgbColorsFloat, " +
            "fusedColorsFloat: fusedColorsFloat, thermalOnlyPositions: thermalOnlyPositions, " +
            "thermalOnlyColorsFloat: thermalOnlyColorsFloat, fused2DRgbU8: fused2DRgbU8, mesh: mesh })"
    )

private fun ThermalGeometryEngine.FusedThermalMeshResult.toJs(): JsFusedThermalMesh =
    makeJsFusedThermalMesh(
        positions = positions.toFloat32Array(),
        normals = normals.toFloat32Array(),
        colorsRgbU8 = colorsRgbU8.toUint8Array(),
        colorsFusedU8 = colorsFusedU8.toUint8Array(),
        colorsThermalU8 = colorsThermalU8.toUint8Array(),
        indicesRgb = indicesRgb.toInt32Array(),
        tempC = tempC.toFloat32Array(),
        thOnlyPositions = thOnlyPositions.toFloat32Array(),
        thOnlyNormals = thOnlyNormals.toFloat32Array(),
        thOnlyColorsU8 = thOnlyColorsU8.toUint8Array(),
        thOnlyIndices = thOnlyIndices.toInt32Array(),
        vertexCount = stats.vertexCount,
        triCountRgb = stats.triCountRgb,
        thOnlyVertCount = stats.thOnlyVertCount,
        triCountThOnly = stats.triCountThOnly,
        coveragePct = stats.coveragePct,
        medianAbsDt = stats.medianAbsDt,
        tLo = stats.tLo,
        tHi = stats.tHi,
    )

private fun buildBaseF2Calib(
    f2Params9: Float64Array?,
    f2Dist4: Float64Array?,
): ThermalGeometryEngine.DepthF2Calibration {
    val def = ThermalGeometryEngine.DepthF2Calibration()
    return ThermalGeometryEngine.DepthF2Calibration(
        params9 = f2Params9?.toDoubleArray() ?: def.params9,
        dist4 = f2Dist4?.toDoubleArray() ?: def.dist4,
    )
}

// -----------------------------------------------------------------------------
// Exported WebAssembly ES Module Functions
// -----------------------------------------------------------------------------

@JsExport
fun getRgbCalibration(): JsRgbCalibration {
    val c = ThermalGeometryEngine.RgbCalibration()
    return makeJsRgbCalibration(c.fx, c.cx, c.cy, c.k1)
}

@JsExport
fun getDepthF2Calibration(): JsDepthF2Calibration {
    val c = ThermalGeometryEngine.DepthF2Calibration()
    return makeJsDepthF2Calibration(c.params9.toFloat64Array(), c.dist4.toFloat64Array())
}

@JsExport
fun rawToCelsius(rawU16Val: Int): Float =
    ThermalGeometryEngine.rawToCelsius(rawU16Val)

@JsExport
fun parseRawThermalU16(bytes: Uint8Array): JsRawThermalFrame {
    val parsed = ThermalGeometryEngine.parseRawThermalU16(bytes.toByteArray())
    return makeJsRawThermalFrame(
        rawU16 = parsed.rawU16.toInt32Array(),
        tempC = parsed.tempC.toFloat32Array(),
        minC = parsed.minC,
        medianC = parsed.medianC,
        maxC = parsed.maxC,
    )
}

@JsExport
fun ironbowWhiteBgColor(tNorm: Double): Uint8Array {
    val c = ThermalGeometryEngine.ironbowWhiteBgColor(tNorm)
    return byteArrayOf(c[0].toByte(), c[1].toByte(), c[2].toByte()).toUint8Array()
}

@JsExport
fun applyIronbowWhiteBg(tempC: Float32Array, tLo: Double, tHi: Double): Uint8Array =
    ThermalGeometryEngine.applyIronbowWhiteBg(tempC.toFloatArray(), tLo, tHi).toUint8Array()

@JsExport
fun unitVectorNormDeviation(vec3Array: Float32Array, stride: Int): Double =
    ThermalGeometryEngine.unitVectorNormDeviation(vec3Array.toFloatArray(), stride)

@JsExport
fun recoverFocalShift(points: Float32Array, mask: Float32Array?, h: Int, w: Int): JsFocalShiftResult {
    val res = ThermalGeometryEngine.recoverFocalShift(
        points = points.toFloatArray(),
        mask = mask?.toFloatArray(),
        h = h,
        w = w,
    )
    return makeJsFocalShiftResult(res.focal, res.shift, res.fovXDeg, res.fovYDeg)
}

@JsExport
fun safeUnprojectMoGeGltf(
    points: Float32Array,
    normal: Float32Array?,
    mask: Float32Array?,
    metricScale: Float,
    rgbU8: Uint8Array,
    h: Int,
    w: Int,
    alreadyMetric: Boolean,
): JsReference<ThermalGeometryEngine.UnprojectedView> =
    ThermalGeometryEngine.safeUnprojectMoGeGltf(
        points = points.toFloatArray(),
        normal = normal?.toFloatArray(),
        mask = mask?.toFloatArray(),
        metricScale = metricScale,
        rgbU8 = rgbU8.toByteArray(),
        h = h,
        w = w,
        alreadyMetric = alreadyMetric,
    ).toJsReference()

@JsExport
fun unpackUnprojectedView(ref: JsReference<ThermalGeometryEngine.UnprojectedView>): JsUnprojectedViewSummary {
    val v = ref.get()
    return makeJsUnprojectedViewSummary(
        h = v.h,
        w = v.w,
        depthSafe = v.depthSafe.toFloat32Array(),
        validMask = v.validMask.toUint8Array(),
        ptsGridGltf = v.ptsGridGltf.toFloat32Array(),
        ptsGridCv = v.ptsGridCv.toFloat32Array(),
        rgbU8 = v.rgbU8.toUint8Array(),
        farCap = v.farCap,
        focal = v.focal,
        shift = v.shift,
        fovXDeg = v.fovXDeg,
        fovYDeg = v.fovYDeg,
        ptsCamGltf = v.ptsCamGltf.toFloat32Array(),
        uvs = v.uvs.toFloat32Array(),
        cols = v.cols.toFloat32Array(),
    )
}

@JsExport
fun calibrateMogePtsToRgbRays(
    ptsCv: Float32Array,
    validMask: Uint8Array,
    h: Int,
    w: Int,
    fx: Double,
    cx: Double,
    cy: Double,
    k1: Double,
): JsCalibratedRaysResult {
    val res = ThermalGeometryEngine.calibrateMogePtsToRgbRays(
        ptsCv = ptsCv.toFloatArray(),
        validMask = validMask.toByteArray(),
        h = h,
        w = w,
        rgbCalib = ThermalGeometryEngine.RgbCalibration(fx = fx, cx = cx, cy = cy, k1 = k1),
    )
    return makeJsCalibratedRaysResult(res.ptsCal.toFloat32Array(), res.fMoge, res.fRgbEff)
}

@JsExport
fun projectThermalBrownConrady(
    xn: Double,
    yn: Double,
    fTh: Double,
    cxTh: Double,
    cyTh: Double,
    dist4: Float64Array,
): JsThermalProj {
    val p = ThermalGeometryEngine.projectThermalBrownConrady(
        xn = xn,
        yn = yn,
        fTh = fTh,
        cxTh = cxTh,
        cyTh = cyTh,
        dist4 = dist4.toDoubleArray(),
    )
    return makeJsThermalProj(p.u, p.v, p.inR)
}

@JsExport
fun projectSingleViewThermal(
    unprojRef: JsReference<ThermalGeometryEngine.UnprojectedView>,
    rawTempC: Float32Array?,
    enableF3: Boolean,
    meshStride: Int,
    rgbFx: Double,
    rgbCx: Double,
    rgbCy: Double,
    rgbK1: Double,
    f2Params9: Float64Array?,
    f2Dist4: Float64Array?,
): JsSingleViewThermalResult {
    val res = ThermalGeometryEngine.projectSingleViewThermal(
        view = unprojRef.get(),
        rawTempC = rawTempC?.toFloatArray(),
        stride = meshStride,
        enableF3 = enableF3,
        rgbCalib = ThermalGeometryEngine.RgbCalibration(fx = rgbFx, cx = rgbCx, cy = rgbCy, k1 = rgbK1),
        baseCalib = buildBaseF2Calib(f2Params9, f2Dist4),
    )
    return makeJsSingleViewThermalResult(
        glPositions = res.glPositions.toFloat32Array(),
        rawCvPositions = res.rawCvPositions.toFloat32Array(),
        rgbColorsFloat = res.rgbColorsFloat.toFloat32Array(),
        fusedColorsFloat = res.fusedColorsFloat.toFloat32Array(),
        thermalOnlyPositions = res.thermalOnlyPositions.toFloat32Array(),
        thermalOnlyColorsFloat = res.thermalOnlyColorsFloat.toFloat32Array(),
        fused2DRgbU8 = res.fused2DRgbU8.toUint8Array(),
        mesh = res.mesh.toJs(),
    )
}

@JsExport
fun selectLoopViMViewIndices(totalViews: Int, targetViews: Int): Int32Array =
    ThermalGeometryEngine.selectLoopViMViewIndices(totalViews, targetViews).toInt32Array()

@JsExport
fun poseEncToExtriIntri(poseEnc9: Float32Array, h: Int, w: Int): JsPoseExtriIntri {
    val p = ThermalGeometryEngine.poseEncToExtriIntri(poseEnc9.toFloatArray(), h, w)
    return makeJsPoseExtriIntri(
        rCv = flatten3x3(p.rCv),
        tCv = p.tCv.toFloat64Array(),
        rGl = flatten3x3(p.rGl),
        tGl = p.tGl.toFloat64Array(),
        fx = p.fx,
        fy = p.fy,
        cx = p.cx,
        cy = p.cy,
    )
}

@JsExport
fun unprojectLoopViMViewGltf(depth: Float32Array, poseEnc9: Float32Array, h: Int, w: Int): Float32Array =
    ThermalGeometryEngine.unprojectLoopViMViewGltf(
        depth = depth.toFloatArray(),
        poseEnc9 = poseEnc9.toFloatArray(),
        h = h,
        w = w,
    ).toFloat32Array()

@JsExport
fun createLoopViMPoseView(
    depth: Float32Array,
    conf: Float32Array,
    poseEnc9: Float32Array,
    h: Int,
    w: Int,
): JsReference<ThermalGeometryEngine.LoopViMPoseView> {
    val depthArr = depth.toFloatArray()
    val poseArr = poseEnc9.toFloatArray()
    val worldPtsGl = ThermalGeometryEngine.unprojectLoopViMViewGltf(depthArr, poseArr, h, w)
    return ThermalGeometryEngine.LoopViMPoseView(
        depth = depthArr,
        conf = conf.toFloatArray(),
        poseEnc = poseArr,
        worldPtsGl = worldPtsGl,
    ).toJsReference()
}

@JsExport
fun runMultiViewFusionPanoramic(
    unprojRefs: JsArray<JsReference<ThermalGeometryEngine.UnprojectedView>>,
    poseRefs: JsArray<JsReference<ThermalGeometryEngine.LoopViMPoseView>>,
    sampleStep: Int,
    cloudStride: Int,
    svH: Int,
    svW: Int,
): JsReference<ThermalGeometryEngine.MultiViewFusionResult> =
    ThermalGeometryEngine.runMultiViewFusionPanoramic(
        unprojViews = unwrapRefList(unprojRefs),
        poseViews = unwrapRefList(poseRefs),
        sampleStep = sampleStep,
        cloudStride = cloudStride,
        svH = svH,
        svW = svW,
    ).toJsReference()

@JsExport
fun getFusionSummary(fusionRef: JsReference<ThermalGeometryEngine.MultiViewFusionResult>): JsMultiViewFusionSummary {
    val f = fusionRef.get()
    return makeJsMultiViewFusionSummary(
        registrationOrder = f.registrationOrder.toInt32Array(),
        globalMetricScale = f.globalMetricScale,
        yawSpanDeg = f.yawSpanDeg,
        stageAMedianCm = f.stageAMedianCm,
        stageBMedianCm = f.stageBMedianCm,
        stageCMedianCm = f.stageCMedianCm,
    )
}

@JsExport
fun fuseDualTierThermalMesh(
    unprojRefs: JsArray<JsReference<ThermalGeometryEngine.UnprojectedView>>,
    fusionRef: JsReference<ThermalGeometryEngine.MultiViewFusionResult>,
    rawTempsAll: JsArray<Float32Array>?,
    meshStride: Int,
    enableF3: Boolean,
    panoCrop: Boolean,
    rgbFx: Double,
    rgbCx: Double,
    rgbCy: Double,
    rgbK1: Double,
    f2Params9: Float64Array?,
    f2Dist4: Float64Array?,
): JsFusedThermalMesh {
    val rawList: List<FloatArray>? = rawTempsAll?.let { arr ->
        val n = arr.length
        val list = ArrayList<FloatArray>(n)
        for (i in 0 until n) {
            val item = arr[i] ?: throw IllegalArgumentException("Null thermal array at index $i")
            list.add(item.toFloatArray())
        }
        list
    }
    val res = ThermalGeometryEngine.fuseDualTierThermalMesh(
        unprojViews = unwrapRefList(unprojRefs),
        fusionRes = fusionRef.get(),
        rawTempsAll = rawList,
        meshStride = meshStride,
        enableF3 = enableF3,
        panoCrop = panoCrop,
        rgbCalib = ThermalGeometryEngine.RgbCalibration(fx = rgbFx, cx = rgbCx, cy = rgbCy, k1 = rgbK1),
        baseCalib = buildBaseF2Calib(f2Params9, f2Dist4),
    )
    return res.toJs()
}

@JsExport
fun exportMeshToGlb(
    positions: Float32Array,
    colorsU8: Uint8Array,
    indices: Int32Array,
    normals: Float32Array?,
    nodeName: String,
    generator: String,
    latitude: Double?,
    longitude: Double?,
): Uint8Array =
    ThermalGeometryEngine.exportMeshToGlb(
        positions = positions.toFloatArray(),
        colorsU8 = colorsU8.toByteArray(),
        indices = indices.toIntArray(),
        normals = normals?.toFloatArray(),
        nodeName = nodeName,
        generator = generator,
        latitude = latitude,
        longitude = longitude,
    ).toUint8Array()

@JsExport
fun exportRadiometricPly(
    positions: Float32Array,
    colorsU8: Uint8Array,
    tempC: Float32Array,
    latitude: Double?,
    longitude: Double?,
): Uint8Array =
    ThermalGeometryEngine.exportRadiometricPly(
        positions = positions.toFloatArray(),
        colorsU8 = colorsU8.toByteArray(),
        tempC = tempC.toFloatArray(),
        latitude = latitude,
        longitude = longitude,
    ).toUint8Array()
