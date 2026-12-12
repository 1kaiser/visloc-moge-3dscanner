package com.example.moge3dscanner.ui.main

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Fill
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-Kotlin 3D projection math, rotation-matrix helpers, painter's-algorithm scene builder,
 * and standalone SVG snapshot renderer for the synchronized virtual mobile orientation widget.
 *
 * Uses zero Android framework APIs so every math and SVG path runs directly on the JVM.
 */
object VirtualMobile3DMath {

    const val PHONE_HALF_W = 0.36f
    const val PHONE_HALF_H = 0.72f
    const val PHONE_HALF_T = 0.06f

    const val DONGLE_HALF_W = 0.22f
    const val DONGLE_TOP_Y = -0.76f
    const val DONGLE_BOTTOM_Y = -0.94f
    const val DONGLE_HALF_T = 0.07f

    private const val NECK_HALF_W = 0.085f
    private const val NECK_TOP_Y = -0.72f
    private const val NECK_BOTTOM_Y = -0.76f
    private const val NECK_HALF_T = 0.035f

    private const val VIEW_AZIMUTH_RAD = 0.28f
    private const val CAMERA_DISTANCE = 3.6f
    private const val COMPASS_RADIUS = 0.94f
    private const val NORMALIZED_SCENE_SCALE = 0.96f

    private val IDENTITY_MATRIX = floatArrayOf(
        1f, 0f, 0f,
        0f, 1f, 0f,
        0f, 0f, 1f
    )

    internal data class Vec3(val x: Float, val y: Float, val z: Float)

    internal data class ProjectedPolygon(
        val points: List<Pair<Float, Float>>,
        val fillArgb: Int,
        val strokeArgb: Int? = null,
        val strokeWidthPx: Float = 0.9f
    )

    internal data class ProjectedLine(
        val x1: Float,
        val y1: Float,
        val x2: Float,
        val y2: Float,
        val colorArgb: Int,
        val widthPx: Float = 1.4f
    )

    internal sealed class SceneItem(val avgDepth: Float) {
        class FaceGroup(
            avgDepth: Float,
            val polygons: List<ProjectedPolygon>,
            val lines: List<ProjectedLine> = emptyList()
        ) : SceneItem(avgDepth)

        class AxisLine(
            avgDepth: Float,
            val line: ProjectedLine,
            val tipCenter: Pair<Float, Float>,
            val tipColorArgb: Int
        ) : SceneItem(avgDepth)
    }

    internal data class ScenePrimitives(
        val compassRing: List<Pair<Float, Float>>,
        val compassCrosshairs: List<ProjectedLine>,
        val northMarker: ProjectedPolygon,
        val northGlyph: List<ProjectedLine>,
        val sortedItems: List<SceneItem>
    )

    /**
     * Maps a device-body vertex `(vx, vy, vz)` (X=right, Y=top, Z=screen normal) via row-major
     * `rotMatrix3x3` into world ENU, then projects from an angled isometric elevation `viewPitchRad`
     * (~32 deg) with perspective `fovScale` and returns normalized `(sx, sy, depth)`.
     *
     * `sy` follows screen-Y-down convention (`-camY * persp`) and `depth` is positive distance from
     * the virtual camera (`CAMERA_DISTANCE - camZ`, so larger `depth` is farther away).
     */
    fun projectVertex(
        vx: Float,
        vy: Float,
        vz: Float,
        rotMatrix3x3: FloatArray,
        viewPitchRad: Float = 0.55f,
        fovScale: Float = 2.6f
    ): Triple<Float, Float, Float> {
        val r = sanitizeMatrix(rotMatrix3x3)
        val x = if (vx.isFinite()) vx else 0f
        val y = if (vy.isFinite()) vy else 0f
        val z = if (vz.isFinite()) vz else 0f
        val pitch = if (viewPitchRad.isFinite()) viewPitchRad else 0.55f
        val fov = if (fovScale.isFinite() && fovScale > 0.05f) fovScale else 2.6f

        val wx = r[0] * x + r[1] * y + r[2] * z
        val wy = r[3] * x + r[4] * y + r[5] * z
        val wz = r[6] * x + r[7] * y + r[8] * z

        val cosAz = cos(VIEW_AZIMUTH_RAD)
        val sinAz = sin(VIEW_AZIMUTH_RAD)
        val xr = wx * cosAz + wy * sinAz
        val yr = -wx * sinAz + wy * cosAz
        val zr = wz

        val cosP = cos(pitch)
        val sinP = sin(pitch)
        val camX = xr
        val camY = yr * sinP + zr * cosP
        val camZ = -yr * cosP + zr * sinP

        val depth = max(0.35f, CAMERA_DISTANCE - camZ)
        val persp = fov / depth
        val sx = camX * persp
        val sy = -camY * persp
        return Triple(sx, sy, depth)
    }

    /**
     * Builds a 3x3 row-major device-to-world ENU rotation matrix matching Android's
     * `SensorManager.getOrientation` convention:
     * `R = Rz(-yaw) * Rx(-pitch) * Ry(roll)`.
     * Used as fallback when `rotMatrix` is identity or unavailable.
     */
    fun buildRotationFromEulerDeg(
        rollDeg: Float,
        pitchDeg: Float,
        yawDeg: Float
    ): FloatArray {
        val rDeg = if (rollDeg.isFinite()) rollDeg else 0f
        val pDeg = if (pitchDeg.isFinite()) pitchDeg else 0f
        val yDeg = if (yawDeg.isFinite()) yawDeg else 0f

        val phi = (rDeg * (PI / 180.0)).toFloat()
        val theta = (pDeg * (PI / 180.0)).toFloat()
        val psi = (yDeg * (PI / 180.0)).toFloat()

        val cr = cos(phi)
        val sr = sin(phi)
        val cp = cos(theta)
        val sp = sin(theta)
        val cy = cos(psi)
        val sy = sin(psi)

        return floatArrayOf(
            cy * cr - sy * sp * sr, sy * cp, cy * sr + sy * sp * cr,
            -sy * cr - cy * sp * sr, cy * cp, -sy * sr + cy * sp * cr,
            -cp * sr, -sp, cp * cr
        )
    }

    /**
     * Removes heading yaw (`yawDeg` clockwise from North) from a row-major 3x3 rotation matrix
     * via left-multiplication `Rz(+yawRad) * R`, preserving tilt (pitch and roll) for Tilt-Only mode.
     */
    fun stripYawFromRotationMatrix(
        rotMatrix3x3: FloatArray,
        yawDeg: Float
    ): FloatArray {
        val r = sanitizeMatrix(rotMatrix3x3)
        val yDeg = if (yawDeg.isFinite()) yawDeg else 0f
        val psi = (yDeg * (PI / 180.0)).toFloat()
        val c = cos(psi)
        val s = sin(psi)

        return floatArrayOf(
            c * r[0] - s * r[3], c * r[1] - s * r[4], c * r[2] - s * r[5],
            s * r[0] + c * r[3], s * r[1] + c * r[4], s * r[2] + c * r[5],
            r[6], r[7], r[8]
        )
    }

    /**
     * Resolves the effective 3x3 rotation matrix from live `rotMatrix` or Euler fallback,
     * optionally stripping compass yaw for Tilt-Only inspection.
     */
    fun resolveEffectiveRotation(
        rollDeg: Float,
        pitchDeg: Float,
        yawDeg: Float,
        rotMatrix: FloatArray,
        stripYaw: Boolean = false
    ): FloatArray {
        val safeRoll = if (rollDeg.isFinite()) rollDeg else 0f
        val safePitch = if (pitchDeg.isFinite()) pitchDeg else 0f
        val safeYaw = if (yawDeg.isFinite()) yawDeg else 0f

        val validMatrix = isMatrixUsable(rotMatrix)
        val hasNonZeroEuler = abs(safeRoll) > 0.5f || abs(safePitch) > 0.5f || abs(safeYaw) > 0.5f

        return if (!validMatrix || (isNearIdentity(rotMatrix) && hasNonZeroEuler)) {
            buildRotationFromEulerDeg(
                rollDeg = safeRoll,
                pitchDeg = safePitch,
                yawDeg = if (stripYaw) 0f else safeYaw
            )
        } else if (stripYaw) {
            stripYawFromRotationMatrix(rotMatrix, safeYaw)
        } else {
            rotMatrix.copyOf(9)
        }
    }

    /**
     * Emits a clean standalone SVG `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">...</svg>`
     * snapshot containing the projected world compass ring, body axes, smartphone prism faces, and
     * optional USB-C thermal dongle + rear IR lens `<polygon>` elements.
     */
    fun renderSvgSnapshot(
        rollDeg: Float,
        pitchDeg: Float,
        yawDeg: Float,
        rotMatrix: FloatArray,
        isThermalAttached: Boolean = true,
        stripYaw: Boolean = false
    ): String {
        val scene = buildScene(
            rollDeg = rollDeg,
            pitchDeg = pitchDeg,
            yawDeg = yawDeg,
            rotMatrix = rotMatrix,
            isThermalAttached = isThermalAttached,
            stripYaw = stripYaw,
            viewSizePx = 120f
        )
        val sb = StringBuilder(4096)
        sb.append("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 120 120\">")
        sb.append("<rect x=\"0\" y=\"0\" width=\"120\" height=\"120\" rx=\"12\" fill=\"#0D141C\"/>")

        // World compass ellipse ring
        sb.append("<polygon points=\"")
        appendPoints(sb, scene.compassRing)
        val ringStroke = if (stripYaw) "#4A6572" else "#00B8D4"
        sb.append("\" fill=\"#0F1B26\" fill-opacity=\"0.45\" stroke=\"")
            .append(ringStroke)
            .append("\" stroke-opacity=\"0.55\" stroke-width=\"1.0\"/>")

        for (line in scene.compassCrosshairs) {
            appendSvgLine(sb, line)
        }
        appendSvgPolygon(sb, scene.northMarker)
        for (line in scene.northGlyph) {
            appendSvgLine(sb, line)
        }

        // Depth-sorted 3D prism faces & RGB body axes
        for (item in scene.sortedItems) {
            when (item) {
                is SceneItem.FaceGroup -> {
                    for (poly in item.polygons) {
                        appendSvgPolygon(sb, poly)
                    }
                    for (line in item.lines) {
                        appendSvgLine(sb, line)
                    }
                }
                is SceneItem.AxisLine -> {
                    appendSvgLine(sb, item.line)
                    val (rgb, alpha) = argbToSvgColor(item.tipColorArgb)
                    sb.append(
                        String.format(
                            Locale.US,
                            "<circle cx=\"%.2f\" cy=\"%.2f\" r=\"1.9\" fill=\"%s\" fill-opacity=\"%.2f\"/>",
                            item.tipCenter.first,
                            item.tipCenter.second,
                            rgb,
                            alpha
                        )
                    )
                }
            }
        }

        sb.append("</svg>")
        return sb.toString()
    }

    internal fun buildScene(
        rollDeg: Float,
        pitchDeg: Float,
        yawDeg: Float,
        rotMatrix: FloatArray,
        isThermalAttached: Boolean,
        stripYaw: Boolean,
        viewSizePx: Float
    ): ScenePrimitives {
        val effRot = resolveEffectiveRotation(
            rollDeg = rollDeg,
            pitchDeg = pitchDeg,
            yawDeg = yawDeg,
            rotMatrix = rotMatrix,
            stripYaw = stripYaw
        )
        val cx = viewSizePx * 0.5f
        val cy = viewSizePx * 0.5f
        val pxScale = viewSizePx * 0.5f * NORMALIZED_SCENE_SCALE
        val strokeScale = (viewSizePx / 120f).coerceAtLeast(0.75f)

        fun mapPt(vx: Float, vy: Float, vz: Float, r: FloatArray = effRot): Triple<Float, Float, Float> {
            val (sx, sy, d) = projectVertex(vx, vy, vz, r)
            return Triple(cx + sx * pxScale, cy + sy * pxScale, d)
        }

        // 1. World ENU compass ring (R = IDENTITY)
        val ringPts = ArrayList<Pair<Float, Float>>(32)
        for (i in 0 until 32) {
            val a = (2.0 * PI * i / 32.0).toFloat()
            val (px, py, _) = mapPt(COMPASS_RADIUS * cos(a), COMPASS_RADIUS * sin(a), 0f, IDENTITY_MATRIX)
            ringPts.add(px to py)
        }

        val (wx0, wy0, _) = mapPt(-COMPASS_RADIUS, 0f, 0f, IDENTITY_MATRIX)
        val (wx1, wy1, _) = mapPt(COMPASS_RADIUS, 0f, 0f, IDENTITY_MATRIX)
        val (nx0, ny0, _) = mapPt(0f, -COMPASS_RADIUS, 0f, IDENTITY_MATRIX)
        val (nx1, ny1, _) = mapPt(0f, COMPASS_RADIUS, 0f, IDENTITY_MATRIX)
        val crossColor = if (stripYaw) 0x33607D8B else 0x4400E5FF
        val crosshairs = listOf(
            ProjectedLine(wx0, wy0, wx1, wy1, crossColor, 0.9f * strokeScale),
            ProjectedLine(nx0, ny0, nx1, ny1, crossColor, 0.9f * strokeScale)
        )

        val nTip = mapPt(0f, COMPASS_RADIUS + 0.08f, 0f, IDENTITY_MATRIX)
        val nBaseL = mapPt(-0.06f, COMPASS_RADIUS - 0.02f, 0f, IDENTITY_MATRIX)
        val nBaseR = mapPt(0.06f, COMPASS_RADIUS - 0.02f, 0f, IDENTITY_MATRIX)
        val northColor = if (stripYaw) 0x7790A4AE else 0xFF00E5FF.toInt()
        val northMarker = ProjectedPolygon(
            points = listOf(
                nTip.first to nTip.second,
                nBaseR.first to nBaseR.second,
                nBaseL.first to nBaseL.second
            ),
            fillArgb = northColor,
            strokeArgb = null,
            strokeWidthPx = 0f
        )

        // Screen-upright 'N' vector glyph above North arrow
        val nLabelPt = mapPt(0f, COMPASS_RADIUS + 0.17f, 0f, IDENTITY_MATRIX)
        val gHalfW = 2.4f * strokeScale
        val gHalfH = 3.2f * strokeScale
        val gx = nLabelPt.first
        val gy = nLabelPt.second
        val northGlyph = listOf(
            ProjectedLine(gx - gHalfW, gy + gHalfH, gx - gHalfW, gy - gHalfH, northColor, 1.3f * strokeScale),
            ProjectedLine(gx - gHalfW, gy - gHalfH, gx + gHalfW, gy + gHalfH, northColor, 1.3f * strokeScale),
            ProjectedLine(gx + gHalfW, gy + gHalfH, gx + gHalfW, gy - gHalfH, northColor, 1.3f * strokeScale)
        )

        val items = ArrayList<SceneItem>(18)

        fun buildQuad(
            v0: Vec3,
            v1: Vec3,
            v2: Vec3,
            v3: Vec3,
            fillArgb: Int,
            strokeArgb: Int? = null,
            strokeW: Float = 0.9f
        ): Pair<ProjectedPolygon, Float> {
            val p0 = mapPt(v0.x, v0.y, v0.z)
            val p1 = mapPt(v1.x, v1.y, v1.z)
            val p2 = mapPt(v2.x, v2.y, v2.z)
            val p3 = mapPt(v3.x, v3.y, v3.z)
            val avgD = (p0.third + p1.third + p2.third + p3.third) * 0.25f
            val poly = ProjectedPolygon(
                points = listOf(
                    p0.first to p0.second,
                    p1.first to p1.second,
                    p2.first to p2.second,
                    p3.first to p3.second
                ),
                fillArgb = fillArgb,
                strokeArgb = strokeArgb,
                strokeWidthPx = strokeW * strokeScale
            )
            return poly to avgD
        }

        fun buildDiscPoly(
            cxBody: Float,
            cyBody: Float,
            czBody: Float,
            radius: Float,
            segments: Int,
            fillArgb: Int,
            strokeArgb: Int? = null,
            strokeW: Float = 0.7f
        ): ProjectedPolygon {
            val pts = ArrayList<Pair<Float, Float>>(segments)
            for (i in 0 until segments) {
                val a = (2.0 * PI * i / segments).toFloat()
                val (px, py, _) = mapPt(
                    cxBody + radius * cos(a),
                    cyBody + radius * sin(a),
                    czBody
                )
                pts.add(px to py)
            }
            return ProjectedPolygon(
                points = pts,
                fillArgb = fillArgb,
                strokeArgb = strokeArgb,
                strokeWidthPx = strokeW * strokeScale
            )
        }

        fun buildBodyLine(
            a: Vec3,
            b: Vec3,
            colorArgb: Int,
            width: Float
        ): Pair<ProjectedLine, Float> {
            val pa = mapPt(a.x, a.y, a.z)
            val pb = mapPt(b.x, b.y, b.z)
            return ProjectedLine(
                x1 = pa.first,
                y1 = pa.second,
                x2 = pb.first,
                y2 = pb.second,
                colorArgb = colorArgb,
                widthPx = width * strokeScale
            ) to ((pa.third + pb.third) * 0.5f)
        }

        // 2. Smartphone prism faces (halfW=0.36, halfH=0.72, halfT=0.06)
        val pw = PHONE_HALF_W
        val ph = PHONE_HALF_H
        val pt = PHONE_HALF_T

        // +Z Front screen
        if (isFaceVisible(Vec3(0f, 0f, pt), Vec3(0f, 0f, 1f), effRot)) {
            val ndotl = faceLightFactor(Vec3(0f, 0f, 1f), effRot)
            val (bezelPoly, avgD) = buildQuad(
                Vec3(-pw, -ph, pt), Vec3(pw, -ph, pt), Vec3(pw, ph, pt), Vec3(-pw, ph, pt),
                fillArgb = 0xFF0C141D.toInt(),
                strokeArgb = 0xFF00E5FF.toInt(),
                strokeW = 1.25f
            )
            val glassColor = lerpArgb(0xFF0E1B2A.toInt(), 0xFF172C42.toInt(), ndotl)
            val (glassPoly, _) = buildQuad(
                Vec3(-0.315f, -0.655f, pt),
                Vec3(0.315f, -0.655f, pt),
                Vec3(0.315f, 0.655f, pt),
                Vec3(-0.315f, 0.655f, pt),
                fillArgb = glassColor,
                strokeArgb = 0x5500B8D4,
                strokeW = 0.6f
            )
            val (glarePoly, _) = buildQuad(
                Vec3(-0.27f, 0.16f, pt),
                Vec3(0.28f, 0.635f, pt),
                Vec3(0.14f, 0.635f, pt),
                Vec3(-0.27f, 0.34f, pt),
                fillArgb = 0x2680DEEA,
                strokeArgb = null,
                strokeW = 0f
            )
            val (notchPoly, _) = buildQuad(
                Vec3(-0.095f, 0.605f, pt),
                Vec3(0.095f, 0.605f, pt),
                Vec3(0.095f, 0.655f, pt),
                Vec3(-0.095f, 0.655f, pt),
                fillArgb = 0xFF05080C.toInt(),
                strokeArgb = 0x8800B8D4.toInt(),
                strokeW = 0.55f
            )
            val (homeBar, _) = buildBodyLine(
                Vec3(-0.11f, -0.62f, pt),
                Vec3(0.11f, -0.62f, pt),
                colorArgb = 0xAA80DEEA.toInt(),
                width = 1.3f
            )
            items.add(
                SceneItem.FaceGroup(
                    avgDepth = avgD,
                    polygons = listOf(bezelPoly, glassPoly, glarePoly, notchPoly),
                    lines = listOf(homeBar)
                )
            )
        }

        // -Z Matte rear back with dual RGB cameras & LED flash
        if (isFaceVisible(Vec3(0f, 0f, -pt), Vec3(0f, 0f, -1f), effRot)) {
            val ndotl = faceLightFactor(Vec3(0f, 0f, -1f), effRot)
            val backColor = lerpArgb(0xFF1F2732.toInt(), 0xFF313D4D.toInt(), ndotl)
            val (backPoly, avgD) = buildQuad(
                Vec3(pw, -ph, -pt), Vec3(-pw, -ph, -pt), Vec3(-pw, ph, -pt), Vec3(pw, ph, -pt),
                fillArgb = backColor,
                strokeArgb = 0xFF607D8B.toInt(),
                strokeW = 1.15f
            )
            val (islandPoly, _) = buildQuad(
                Vec3(-0.02f, 0.33f, -pt - 0.002f),
                Vec3(-0.30f, 0.33f, -pt - 0.002f),
                Vec3(-0.30f, 0.65f, -pt - 0.002f),
                Vec3(-0.02f, 0.65f, -pt - 0.002f),
                fillArgb = 0xFF11171F.toInt(),
                strokeArgb = 0xFF78909C.toInt(),
                strokeW = 0.8f
            )
            val camUpperRim = buildDiscPoly(-0.19f, 0.555f, -pt - 0.004f, 0.056f, 12, 0xFF37474F.toInt(), 0xFFB0BEC5.toInt(), 0.65f)
            val camUpperGlass = buildDiscPoly(-0.19f, 0.555f, -pt - 0.006f, 0.036f, 12, 0xFF071018.toInt(), 0xFF00E5FF.toInt(), 0.65f)
            val camLowerRim = buildDiscPoly(-0.19f, 0.42f, -pt - 0.004f, 0.056f, 12, 0xFF37474F.toInt(), 0xFFB0BEC5.toInt(), 0.65f)
            val camLowerGlass = buildDiscPoly(-0.19f, 0.42f, -pt - 0.006f, 0.036f, 12, 0xFF071018.toInt(), 0xFF00E5FF.toInt(), 0.65f)
            val flashPoly = buildDiscPoly(-0.08f, 0.488f, -pt - 0.004f, 0.027f, 10, 0xFFFFE082.toInt(), 0xFFFFB300.toInt(), 0.6f)
            val (rigBar, _) = buildBodyLine(
                Vec3(-0.14f, -0.57f, -pt - 0.002f),
                Vec3(0.14f, -0.57f, -pt - 0.002f),
                colorArgb = 0xFF546E7A.toInt(),
                width = 1.1f
            )
            items.add(
                SceneItem.FaceGroup(
                    avgDepth = avgD,
                    polygons = listOf(backPoly, islandPoly, camUpperRim, camUpperGlass, camLowerRim, camLowerGlass, flashPoly),
                    lines = listOf(rigBar)
                )
            )
        }

        // Shaded metallic side rails (+X, -X, +Y, -Y)
        addBoxSideFace(
            items, effRot, Vec3(pw, 0f, 0f), Vec3(1f, 0f, 0f),
            Vec3(pw, -ph, pt), Vec3(pw, -ph, -pt), Vec3(pw, ph, -pt), Vec3(pw, ph, pt),
            baseColor = 0xFF455A64.toInt(), litColor = 0xFF90A4AE.toInt(),
            strokeColor = 0xFF263238.toInt(), buildQuad = ::buildQuad,
            extraLines = listOf(
                buildBodyLine(Vec3(pw, 0.14f, 0f), Vec3(pw, 0.34f, 0f), 0xFFCFD8DC.toInt(), 1.2f).first,
                buildBodyLine(Vec3(pw, -0.06f, 0f), Vec3(pw, 0.05f, 0f), 0xFF00E5FF.toInt(), 1.2f).first
            )
        )
        addBoxSideFace(
            items, effRot, Vec3(-pw, 0f, 0f), Vec3(-1f, 0f, 0f),
            Vec3(-pw, -ph, -pt), Vec3(-pw, -ph, pt), Vec3(-pw, ph, pt), Vec3(-pw, ph, -pt),
            baseColor = 0xFF455A64.toInt(), litColor = 0xFF90A4AE.toInt(),
            strokeColor = 0xFF263238.toInt(), buildQuad = ::buildQuad
        )
        addBoxSideFace(
            items, effRot, Vec3(0f, ph, 0f), Vec3(0f, 1f, 0f),
            Vec3(-pw, ph, pt), Vec3(pw, ph, pt), Vec3(pw, ph, -pt), Vec3(-pw, ph, -pt),
            baseColor = 0xFF546E7A.toInt(), litColor = 0xFFB0BEC5.toInt(),
            strokeColor = 0xFF263238.toInt(), buildQuad = ::buildQuad
        )
        addBoxSideFace(
            items, effRot, Vec3(0f, -ph, 0f), Vec3(0f, -1f, 0f),
            Vec3(-pw, -ph, -pt), Vec3(pw, -ph, -pt), Vec3(pw, -ph, pt), Vec3(-pw, -ph, pt),
            baseColor = 0xFF37474F.toInt(), litColor = 0xFF78909C.toInt(),
            strokeColor = 0xFF263238.toInt(), buildQuad = ::buildQuad
        )

        // 3. Bottom USB-C HT-203U Thermal Dongle (y = -0.72 .. -0.94)
        if (isThermalAttached) {
            // Metallic USB-C neck (-0.72 .. -0.76)
            val nw = NECK_HALF_W
            val nyTop = NECK_TOP_Y
            val nyBot = NECK_BOTTOM_Y
            val nt = NECK_HALF_T
            addBoxSideFace(
                items, effRot, Vec3(0f, (nyTop + nyBot) * 0.5f, nt), Vec3(0f, 0f, 1f),
                Vec3(-nw, nyBot, nt), Vec3(nw, nyBot, nt), Vec3(nw, nyTop, nt), Vec3(-nw, nyTop, nt),
                0xFF78909C.toInt(), 0xFFCFD8DC.toInt(), 0xFF37474F.toInt(), ::buildQuad
            )
            addBoxSideFace(
                items, effRot, Vec3(0f, (nyTop + nyBot) * 0.5f, -nt), Vec3(0f, 0f, -1f),
                Vec3(nw, nyBot, -nt), Vec3(-nw, nyBot, -nt), Vec3(-nw, nyTop, -nt), Vec3(nw, nyTop, -nt),
                0xFF78909C.toInt(), 0xFFCFD8DC.toInt(), 0xFF37474F.toInt(), ::buildQuad
            )
            addBoxSideFace(
                items, effRot, Vec3(nw, (nyTop + nyBot) * 0.5f, 0f), Vec3(1f, 0f, 0f),
                Vec3(nw, nyBot, nt), Vec3(nw, nyBot, -nt), Vec3(nw, nyTop, -nt), Vec3(nw, nyTop, nt),
                0xFF607D8B.toInt(), 0xFFB0BEC5.toInt(), 0xFF37474F.toInt(), ::buildQuad
            )
            addBoxSideFace(
                items, effRot, Vec3(-nw, (nyTop + nyBot) * 0.5f, 0f), Vec3(-1f, 0f, 0f),
                Vec3(-nw, nyBot, -nt), Vec3(-nw, nyBot, nt), Vec3(-nw, nyTop, nt), Vec3(-nw, nyTop, -nt),
                0xFF607D8B.toInt(), 0xFFB0BEC5.toInt(), 0xFF37474F.toInt(), ::buildQuad
            )

            // Main HT-203U Thermal Camera Body (-0.76 .. -0.94)
            val dw = DONGLE_HALF_W
            val dyTop = DONGLE_TOP_Y
            val dyBot = DONGLE_BOTTOM_Y
            val dyMid = (dyTop + dyBot) * 0.5f
            val dt = DONGLE_HALF_T

            // Front (+Z) of dongle: dark gunmetal + amber status trim
            if (isFaceVisible(Vec3(0f, dyMid, dt), Vec3(0f, 0f, 1f), effRot)) {
                val ndotl = faceLightFactor(Vec3(0f, 0f, 1f), effRot)
                val bodyCol = lerpArgb(0xFF1A2028.toInt(), 0xFF2B3542.toInt(), ndotl)
                val (frontPoly, avgD) = buildQuad(
                    Vec3(-dw, dyBot, dt), Vec3(dw, dyBot, dt), Vec3(dw, dyTop, dt), Vec3(-dw, dyTop, dt),
                    fillArgb = bodyCol,
                    strokeArgb = 0xFFFF9100.toInt(),
                    strokeW = 0.9f
                )
                val (amberBar, _) = buildQuad(
                    Vec3(-0.13f, -0.91f, dt), Vec3(0.13f, -0.91f, dt), Vec3(0.13f, -0.875f, dt), Vec3(-0.13f, -0.875f, dt),
                    fillArgb = 0xCCFF8F00.toInt(),
                    strokeArgb = null,
                    strokeW = 0f
                )
                items.add(SceneItem.FaceGroup(avgD, listOf(frontPoly, amberBar)))
            }

            // Rear (-Z) of dongle: glowing amber/orange IR thermal lens co-facing rear RGB cameras
            if (isFaceVisible(Vec3(0f, dyMid, -dt), Vec3(0f, 0f, -1f), effRot)) {
                val ndotl = faceLightFactor(Vec3(0f, 0f, -1f), effRot)
                val rearCol = lerpArgb(0xFF171D24.toInt(), 0xFF28313D.toInt(), ndotl)
                val (rearPoly, avgD) = buildQuad(
                    Vec3(dw, dyBot, -dt), Vec3(-dw, dyBot, -dt), Vec3(-dw, dyTop, -dt), Vec3(dw, dyTop, -dt),
                    fillArgb = rearCol,
                    strokeArgb = 0xFFFFAB00.toInt(),
                    strokeW = 1.05f
                )
                val irGlow = buildDiscPoly(0f, dyMid, -dt - 0.002f, 0.082f, 14, 0x55FF9100, null, 0f)
                val irBezel = buildDiscPoly(0f, dyMid, -dt - 0.005f, 0.064f, 14, 0xFFFF6D00.toInt(), 0xFFFFD180.toInt(), 0.85f)
                val irCore = buildDiscPoly(0f, dyMid, -dt - 0.008f, 0.044f, 12, 0xFFFFAB00.toInt(), 0xFFFFE57F.toInt(), 0.6f)
                val irGlint = buildDiscPoly(-0.015f, dyMid + 0.014f, -dt - 0.010f, 0.016f, 8, 0xFFFFF8E1.toInt(), null, 0f)
                items.add(
                    SceneItem.FaceGroup(
                        avgDepth = avgD,
                        polygons = listOf(rearPoly, irGlow, irBezel, irCore, irGlint)
                    )
                )
            }

            // Dongle side rails (+X, -X, +Y, -Y) with rear amber IR accent line on -Z edge
            addBoxSideFace(
                items, effRot, Vec3(dw, dyMid, 0f), Vec3(1f, 0f, 0f),
                Vec3(dw, dyBot, dt), Vec3(dw, dyBot, -dt), Vec3(dw, dyTop, -dt), Vec3(dw, dyTop, dt),
                0xFF2B3540.toInt(), 0xFF546E7A.toInt(), 0xFF181F26.toInt(), ::buildQuad,
                extraLines = listOf(
                    buildBodyLine(Vec3(dw, dyBot + 0.02f, -dt * 0.7f), Vec3(dw, dyTop - 0.02f, -dt * 0.7f), 0xFFFF9100.toInt(), 1.3f).first
                )
            )
            addBoxSideFace(
                items, effRot, Vec3(-dw, dyMid, 0f), Vec3(-1f, 0f, 0f),
                Vec3(-dw, dyBot, -dt), Vec3(-dw, dyBot, dt), Vec3(-dw, dyTop, dt), Vec3(-dw, dyTop, -dt),
                0xFF2B3540.toInt(), 0xFF546E7A.toInt(), 0xFF181F26.toInt(), ::buildQuad,
                extraLines = listOf(
                    buildBodyLine(Vec3(-dw, dyBot + 0.02f, -dt * 0.7f), Vec3(-dw, dyTop - 0.02f, -dt * 0.7f), 0xFFFF9100.toInt(), 1.3f).first
                )
            )
            addBoxSideFace(
                items, effRot, Vec3(0f, dyTop, 0f), Vec3(0f, 1f, 0f),
                Vec3(-dw, dyTop, dt), Vec3(dw, dyTop, dt), Vec3(dw, dyTop, -dt), Vec3(-dw, dyTop, -dt),
                0xFF37474F.toInt(), 0xFF607D8B.toInt(), 0xFF181F26.toInt(), ::buildQuad
            )
            addBoxSideFace(
                items, effRot, Vec3(0f, dyBot, 0f), Vec3(0f, -1f, 0f),
                Vec3(-dw, dyBot, -dt), Vec3(dw, dyBot, -dt), Vec3(dw, dyBot, dt), Vec3(-dw, dyBot, dt),
                0xFF263238.toInt(), 0xFF455A64.toInt(), 0xFFFF9100.toInt(), ::buildQuad
            )
        }

        // 4. Protruding Body RGB Axes (X=Red, Y=Green, Z=Cyan) sorted in 3D depth with faces
        val (xLine, xDepth) = buildBodyLine(Vec3(pw, 0f, 0f), Vec3(0.62f, 0f, 0f), 0xFFFF5252.toInt(), 1.7f)
        val xTip = mapPt(0.62f, 0f, 0f)
        items.add(SceneItem.AxisLine(xDepth, xLine, xTip.first to xTip.second, 0xFFFF5252.toInt()))

        val (yLine, yDepth) = buildBodyLine(Vec3(0f, ph, 0f), Vec3(0f, 0.96f, 0f), 0xFF69F0AE.toInt(), 1.7f)
        val yTip = mapPt(0f, 0.96f, 0f)
        items.add(SceneItem.AxisLine(yDepth, yLine, yTip.first to yTip.second, 0xFF69F0AE.toInt()))

        val (zLine, zDepth) = buildBodyLine(Vec3(0f, 0f, pt), Vec3(0f, 0f, 0.42f), 0xFF00E5FF.toInt(), 1.7f)
        val zTip = mapPt(0f, 0f, 0.42f)
        items.add(SceneItem.AxisLine(zDepth, zLine, zTip.first to zTip.second, 0xFF00E5FF.toInt()))

        // Painter's algorithm: draw farthest (largest depth) first, nearest last
        items.sortByDescending { it.avgDepth }

        return ScenePrimitives(
            compassRing = ringPts,
            compassCrosshairs = crosshairs,
            northMarker = northMarker,
            northGlyph = northGlyph,
            sortedItems = items
        )
    }

    private fun addBoxSideFace(
        items: MutableList<SceneItem>,
        rot: FloatArray,
        center: Vec3,
        normal: Vec3,
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        v3: Vec3,
        baseColor: Int,
        litColor: Int,
        strokeColor: Int,
        buildQuad: (Vec3, Vec3, Vec3, Vec3, Int, Int?, Float) -> Pair<ProjectedPolygon, Float>,
        extraLines: List<ProjectedLine> = emptyList()
    ) {
        if (!isFaceVisible(center, normal, rot)) return
        val ndotl = faceLightFactor(normal, rot)
        val fill = lerpArgb(baseColor, litColor, ndotl)
        val (poly, avgD) = buildQuad(v0, v1, v2, v3, fill, strokeColor, 0.75f)
        items.add(SceneItem.FaceGroup(avgD, listOf(poly), extraLines))
    }

    private fun toCameraPoint(v: Vec3, r: FloatArray, viewPitchRad: Float = 0.55f): Vec3 {
        val wx = r[0] * v.x + r[1] * v.y + r[2] * v.z
        val wy = r[3] * v.x + r[4] * v.y + r[5] * v.z
        val wz = r[6] * v.x + r[7] * v.y + r[8] * v.z

        val cosAz = cos(VIEW_AZIMUTH_RAD)
        val sinAz = sin(VIEW_AZIMUTH_RAD)
        val xr = wx * cosAz + wy * sinAz
        val yr = -wx * sinAz + wy * cosAz

        val cosP = cos(viewPitchRad)
        val sinP = sin(viewPitchRad)
        return Vec3(
            x = xr,
            y = yr * sinP + wz * cosP,
            z = -yr * cosP + wz * sinP
        )
    }

    private fun isFaceVisible(faceCenter: Vec3, faceNormal: Vec3, r: FloatArray): Boolean {
        val c = toCameraPoint(faceCenter, r)
        val n = toCameraPoint(faceNormal, r)
        val dot = (-c.x) * n.x + (-c.y) * n.y + (CAMERA_DISTANCE - c.z) * n.z
        return dot > 0f
    }

    private fun faceLightFactor(faceNormal: Vec3, r: FloatArray): Float {
        val n = toCameraPoint(faceNormal, r)
        // Upper-left-front key light in camera space: normalize(-0.45, +0.60, +0.66)
        val lx = -0.4508f
        val ly = 0.6011f
        val lz = 0.6612f
        val d = n.x * lx + n.y * ly + n.z * lz
        return d.coerceIn(0f, 1f)
    }

    private fun sanitizeMatrix(m: FloatArray): FloatArray {
        return if (isMatrixUsable(m)) m else IDENTITY_MATRIX
    }

    private fun isMatrixUsable(m: FloatArray): Boolean {
        if (m.size < 9) return false
        for (i in 0 until 9) {
            if (!m[i].isFinite()) return false
        }
        val row0Sq = m[0] * m[0] + m[1] * m[1] + m[2] * m[2]
        val row1Sq = m[3] * m[3] + m[4] * m[4] + m[5] * m[5]
        val row2Sq = m[6] * m[6] + m[7] * m[7] + m[8] * m[8]
        return row0Sq > 0.25f && row1Sq > 0.25f && row2Sq > 0.25f
    }

    private fun isNearIdentity(m: FloatArray): Boolean {
        if (m.size < 9) return false
        var maxDiff = 0f
        for (i in 0 until 9) {
            maxDiff = max(maxDiff, abs(m[i] - IDENTITY_MATRIX[i]))
        }
        return maxDiff < 1e-4f
    }

    private fun lerpArgb(a: Int, b: Int, t: Float): Int {
        val k = t.coerceIn(0f, 1f)
        val aa = (a ushr 24) and 0xFF
        val ar = (a ushr 16) and 0xFF
        val ag = (a ushr 8) and 0xFF
        val ab = a and 0xFF

        val ba = (b ushr 24) and 0xFF
        val br = (b ushr 16) and 0xFF
        val bg = (b ushr 8) and 0xFF
        val bb = b and 0xFF

        val oa = (aa + (ba - aa) * k).roundToInt().coerceIn(0, 255)
        val or = (ar + (br - ar) * k).roundToInt().coerceIn(0, 255)
        val og = (ag + (bg - ag) * k).roundToInt().coerceIn(0, 255)
        val ob = (ab + (bb - ab) * k).roundToInt().coerceIn(0, 255)
        return (oa shl 24) or (or shl 16) or (og shl 8) or ob
    }

    private fun argbToSvgColor(argb: Int): Pair<String, Float> {
        val a = ((argb ushr 24) and 0xFF) / 255f
        val r = (argb ushr 16) and 0xFF
        val g = (argb ushr 8) and 0xFF
        val b = argb and 0xFF
        return String.format(Locale.US, "#%02X%02X%02X", r, g, b) to a
    }

    private fun appendPoints(sb: StringBuilder, points: List<Pair<Float, Float>>) {
        for (i in points.indices) {
            if (i > 0) sb.append(' ')
            sb.append(String.format(Locale.US, "%.2f,%.2f", points[i].first, points[i].second))
        }
    }

    private fun appendSvgPolygon(sb: StringBuilder, poly: ProjectedPolygon) {
        val (fillHex, fillOpacity) = argbToSvgColor(poly.fillArgb)
        sb.append("<polygon points=\"")
        appendPoints(sb, poly.points)
        sb.append(String.format(Locale.US, "\" fill=\"%s\" fill-opacity=\"%.2f\"", fillHex, fillOpacity))
        if (poly.strokeArgb != null && poly.strokeWidthPx > 0f) {
            val (strokeHex, strokeOpacity) = argbToSvgColor(poly.strokeArgb)
            sb.append(
                String.format(
                    Locale.US,
                    " stroke=\"%s\" stroke-opacity=\"%.2f\" stroke-width=\"%.2f\" stroke-linejoin=\"round\"",
                    strokeHex,
                    strokeOpacity,
                    poly.strokeWidthPx
                )
            )
        }
        sb.append("/>")
    }

    private fun appendSvgLine(sb: StringBuilder, line: ProjectedLine) {
        val (strokeHex, strokeOpacity) = argbToSvgColor(line.colorArgb)
        sb.append(
            String.format(
                Locale.US,
                "<line x1=\"%.2f\" y1=\"%.2f\" x2=\"%.2f\" y2=\"%.2f\" stroke=\"%s\" stroke-opacity=\"%.2f\" stroke-width=\"%.2f\" stroke-linecap=\"round\"/>",
                line.x1,
                line.y1,
                line.x2,
                line.y2,
                strokeHex,
                strokeOpacity,
                line.widthPx
            )
        )
    }
}

private fun formatSignedDegrees(deg: Float): String {
    val safe = if (deg.isFinite()) deg.roundToInt() else 0
    return if (safe == 0) "0°" else String.format(Locale.US, "%+d°", safe)
}

/**
 * Compact 60-FPS synchronized 3D virtual smartphone + USB-C thermal dongle orientation widget.
 *
 * Displays live 3D orientation (screen, rear RGB camera island, metallic rails, optional bottom
 * HT-203U thermal dongle with rear amber IR lens, and ENU compass ring) and toggles between
 * `"3D PHONE • WORLD"` (compass-referenced) and `"3D PHONE • TILT"` (yaw-stripped) when tapped.
 */
@Composable
fun VirtualMobileOrientationWidget(
    rollDeg: Float,
    pitchDeg: Float,
    yawDeg: Float,
    rotMatrix: FloatArray,
    isThermalAttached: Boolean = true,
    modifier: Modifier = Modifier,
) {
    var stripYaw by remember { mutableStateOf(false) }

    val cardShape = RoundedCornerShape(12.dp)
    val borderColor = if (stripYaw) {
        Color(0xFFFFB74D).copy(alpha = 0.55f)
    } else {
        Color(0xFF00E5FF).copy(alpha = 0.50f)
    }

    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(2.dp),
        modifier = modifier
            .width(104.dp)
            .clip(cardShape)
            .background(Color(0xFF0D141C).copy(alpha = 0.78f), cardShape)
            .border(1.dp, borderColor, cardShape)
            .clickable { stripYaw = !stripYaw }
            .padding(horizontal = 6.dp, vertical = 5.dp),
    ) {
        Text(
            text = if (stripYaw) "3D PHONE • TILT" else "3D PHONE • WORLD",
            fontFamily = FontFamily.Monospace,
            fontSize = 7.sp,
            fontWeight = FontWeight.Bold,
            color = if (stripYaw) Color(0xFFFFB74D) else Color(0xFF00E5FF),
            maxLines = 1,
            softWrap = false,
            overflow = TextOverflow.Ellipsis,
            textAlign = TextAlign.Center,
            modifier = Modifier.fillMaxWidth(),
        )

        Canvas(modifier = Modifier.size(84.dp)) {
            val viewSize = minOf(size.width, size.height)
            val scene = VirtualMobile3DMath.buildScene(
                rollDeg = rollDeg,
                pitchDeg = pitchDeg,
                yawDeg = yawDeg,
                rotMatrix = rotMatrix,
                isThermalAttached = isThermalAttached,
                stripYaw = stripYaw,
                viewSizePx = viewSize
            )

            // 1. World ENU horizon compass ellipse
            if (scene.compassRing.isNotEmpty()) {
                val ringPath = Path().apply {
                    moveTo(scene.compassRing[0].first, scene.compassRing[0].second)
                    for (i in 1 until scene.compassRing.size) {
                        lineTo(scene.compassRing[i].first, scene.compassRing[i].second)
                    }
                    close()
                }
                drawPath(
                    path = ringPath,
                    color = Color(0xFF0F1B26).copy(alpha = 0.45f),
                    style = Fill
                )
                drawPath(
                    path = ringPath,
                    color = (if (stripYaw) Color(0xFF607D8B) else Color(0xFF00B8D4)).copy(alpha = 0.55f),
                    style = Stroke(width = 1.dp.toPx())
                )
            }

            for (line in scene.compassCrosshairs) {
                drawLine(
                    color = Color(line.colorArgb),
                    start = Offset(line.x1, line.y1),
                    end = Offset(line.x2, line.y2),
                    strokeWidth = line.widthPx,
                    cap = StrokeCap.Round
                )
            }

            drawProjectedPolygon(scene.northMarker)
            for (line in scene.northGlyph) {
                drawLine(
                    color = Color(line.colorArgb),
                    start = Offset(line.x1, line.y1),
                    end = Offset(line.x2, line.y2),
                    strokeWidth = line.widthPx,
                    cap = StrokeCap.Round
                )
            }

            // 2. Depth-sorted smartphone prism + USB-C thermal dongle + protruding body RGB axes
            for (item in scene.sortedItems) {
                when (item) {
                    is VirtualMobile3DMath.SceneItem.FaceGroup -> {
                        for (poly in item.polygons) {
                            drawProjectedPolygon(poly)
                        }
                        for (line in item.lines) {
                            drawLine(
                                color = Color(line.colorArgb),
                                start = Offset(line.x1, line.y1),
                                end = Offset(line.x2, line.y2),
                                strokeWidth = line.widthPx,
                                cap = StrokeCap.Round
                            )
                        }
                    }
                    is VirtualMobile3DMath.SceneItem.AxisLine -> {
                        drawLine(
                            color = Color(item.line.colorArgb),
                            start = Offset(item.line.x1, item.line.y1),
                            end = Offset(item.line.x2, item.line.y2),
                            strokeWidth = item.line.widthPx,
                            cap = StrokeCap.Round
                        )
                        drawCircle(
                            color = Color(item.tipColorArgb),
                            radius = 2.2f,
                            center = Offset(item.tipCenter.first, item.tipCenter.second)
                        )
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(1.dp))

        Text(
            text = "R:${formatSignedDegrees(rollDeg)} P:${formatSignedDegrees(pitchDeg)}",
            fontFamily = FontFamily.Monospace,
            fontSize = 7.5.sp,
            fontWeight = FontWeight.SemiBold,
            color = Color.White,
            maxLines = 1,
            softWrap = false,
            textAlign = TextAlign.Center,
        )
        Text(
            text = "Y:${formatSignedDegrees(yawDeg)}",
            fontFamily = FontFamily.Monospace,
            fontSize = 7.5.sp,
            fontWeight = FontWeight.SemiBold,
            color = Color(0xFF80DEEA),
            maxLines = 1,
            softWrap = false,
            textAlign = TextAlign.Center,
        )
    }
}

private fun androidx.compose.ui.graphics.drawscope.DrawScope.drawProjectedPolygon(
    poly: VirtualMobile3DMath.ProjectedPolygon
) {
    if (poly.points.size < 3) return
    val path = Path().apply {
        moveTo(poly.points[0].first, poly.points[0].second)
        for (i in 1 until poly.points.size) {
            lineTo(poly.points[i].first, poly.points[i].second)
        }
        close()
    }
    drawPath(
        path = path,
        color = Color(poly.fillArgb),
        style = Fill
    )
    if (poly.strokeArgb != null && poly.strokeWidthPx > 0f) {
        drawPath(
            path = path,
            color = Color(poly.strokeArgb),
            style = Stroke(
                width = poly.strokeWidthPx,
                cap = StrokeCap.Round,
                join = StrokeJoin.Round
            )
        )
    }
}
