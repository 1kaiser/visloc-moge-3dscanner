package com.example.moge3dscanner.ui.main

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.xml.sax.InputSource
import java.io.StringReader
import javax.xml.parsers.DocumentBuilderFactory
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.atan2

class VirtualMobileOrientationTest {

    @Test
    fun projectVertex_returnsFiniteProjectionsAcrossCanonicalAndExtremeAngles() {
        val poses = listOf(
            Triple(0f, 0f, 0f),         // flat face-up
            Triple(0f, -90f, 0f),       // upright portrait
            Triple(-90f, 0f, 0f),       // landscape roll
            Triple(0f, -90f, 90f),      // upright rotated East
            Triple(180f, 0f, 0f),       // inverted face-down
            Triple(179.9f, 89.9f, -179.9f),
            Triple(-179.9f, -89.9f, 180f),
        )
        val vertices = listOf(
            Triple(0f, 0f, 0f),
            Triple(VirtualMobile3DMath.PHONE_HALF_W, VirtualMobile3DMath.PHONE_HALF_H, VirtualMobile3DMath.PHONE_HALF_T),
            Triple(-VirtualMobile3DMath.PHONE_HALF_W, -VirtualMobile3DMath.PHONE_HALF_H, -VirtualMobile3DMath.PHONE_HALF_T),
            Triple(0f, VirtualMobile3DMath.DONGLE_BOTTOM_Y, -VirtualMobile3DMath.DONGLE_HALF_T),
        )

        for ((roll, pitch, yaw) in poses) {
            val r = VirtualMobile3DMath.buildRotationFromEulerDeg(roll, pitch, yaw)
            for ((vx, vy, vz) in vertices) {
                val (sx, sy, depth) = VirtualMobile3DMath.projectVertex(vx, vy, vz, r)
                assertTrue("sx must be finite for ($roll,$pitch,$yaw)", sx.isFinite())
                assertTrue("sy must be finite for ($roll,$pitch,$yaw)", sy.isFinite())
                assertTrue("depth must be finite and positive for ($roll,$pitch,$yaw)", depth.isFinite() && depth > 0.3f)
            }
        }

        // Upright phone: top (+Y) must project higher on screen (smaller sy) than bottom (-Y) & thermal dongle
        val uprightR = VirtualMobile3DMath.buildRotationFromEulerDeg(0f, -90f, 0f)
        val (_, syTop, _) = VirtualMobile3DMath.projectVertex(0f, VirtualMobile3DMath.PHONE_HALF_H, 0f, uprightR)
        val (_, syBot, _) = VirtualMobile3DMath.projectVertex(0f, -VirtualMobile3DMath.PHONE_HALF_H, 0f, uprightR)
        val (_, syDongle, _) = VirtualMobile3DMath.projectVertex(0f, VirtualMobile3DMath.DONGLE_BOTTOM_Y, 0f, uprightR)
        assertTrue("Upright top ($syTop) should be above bottom ($syBot)", syTop < syBot)
        assertTrue("Upright dongle ($syDongle) should be below phone bottom ($syBot)", syDongle > syBot)

        // Malformed / NaN matrix falls back gracefully to finite projection
        val (badSx, badSy, badDepth) = VirtualMobile3DMath.projectVertex(0.2f, 0.3f, 0.05f, floatArrayOf(Float.NaN))
        assertTrue(badSx.isFinite() && badSy.isFinite() && badDepth.isFinite() && badDepth > 0.3f)
    }

    @Test
    fun buildRotationFromEulerDeg_isOrthonormalAndMatchesAndroidOrientationConvention() {
        val roll = -63f
        val pitch = -22f
        val yaw = 147f
        val r = VirtualMobile3DMath.buildRotationFromEulerDeg(roll, pitch, yaw)
        assertEquals(9, r.size)

        // Check R^T * R == I
        for (i in 0 until 3) {
            for (j in 0 until 3) {
                val dot = r[i] * r[j] + r[3 + i] * r[3 + j] + r[6 + i] * r[6 + j]
                val expected = if (i == j) 1f else 0f
                assertTrue("Orthonormality mismatch at ($i,$j): $dot", abs(dot - expected) < 1e-4f)
            }
        }

        // Check det(R) == +1 (proper rotation)
        val det =
            r[0] * (r[4] * r[8] - r[5] * r[7]) -
                r[1] * (r[3] * r[8] - r[5] * r[6]) +
                r[2] * (r[3] * r[7] - r[4] * r[6])
        assertTrue("Expected det=+1, got $det", abs(det - 1f) < 1e-4f)

        // Recover Euler angles via SensorManager.getOrientation formulas
        val yawRecovered = Math.toDegrees(atan2(r[1].toDouble(), r[4].toDouble())).toFloat()
        val pitchRecovered = Math.toDegrees(asin((-r[7]).toDouble())).toFloat()
        val rollRecovered = Math.toDegrees(atan2((-r[6]).toDouble(), r[8].toDouble())).toFloat()

        assertEquals(yaw, yawRecovered, 1e-3f)
        assertEquals(pitch, pitchRecovered, 1e-3f)
        assertEquals(roll, rollRecovered, 1e-3f)
    }

    @Test
    fun stripYawFromRotationMatrix_removesHeadingWhilePreservingTilt() {
        val roll = -28f
        val pitch = -42f
        val yaw = 147f
        val rWithYaw = VirtualMobile3DMath.buildRotationFromEulerDeg(roll, pitch, yaw)
        val stripped = VirtualMobile3DMath.stripYawFromRotationMatrix(rWithYaw, yaw)
        val expectedNoYaw = VirtualMobile3DMath.buildRotationFromEulerDeg(roll, pitch, 0f)

        for (i in 0 until 9) {
            assertEquals("Mismatch at entry $i", expectedNoYaw[i], stripped[i], 1e-4f)
        }

        val yawAfter = Math.toDegrees(atan2(stripped[1].toDouble(), stripped[4].toDouble())).toFloat()
        val pitchAfter = Math.toDegrees(asin((-stripped[7]).toDouble())).toFloat()
        val rollAfter = Math.toDegrees(atan2((-stripped[6]).toDouble(), stripped[8].toDouble())).toFloat()

        assertEquals(0f, yawAfter, 1e-3f)
        assertEquals(pitch, pitchAfter, 1e-3f)
        assertEquals(roll, rollAfter, 1e-3f)
    }

    @Test
    fun renderSvgSnapshot_producesValidXmlWithPolygonsForPhoneAndThermalDongle() {
        val frontRot = VirtualMobile3DMath.buildRotationFromEulerDeg(rollDeg = -12f, pitchDeg = -55f, yawDeg = 35f)
        val svgWithDongle = VirtualMobile3DMath.renderSvgSnapshot(
            rollDeg = -12f,
            pitchDeg = -55f,
            yawDeg = 35f,
            rotMatrix = frontRot,
            isThermalAttached = true,
            stripYaw = false
        )
        val svgWithoutDongle = VirtualMobile3DMath.renderSvgSnapshot(
            rollDeg = -12f,
            pitchDeg = -55f,
            yawDeg = 35f,
            rotMatrix = frontRot,
            isThermalAttached = false,
            stripYaw = false
        )
        val svgTiltOnly = VirtualMobile3DMath.renderSvgSnapshot(
            rollDeg = -12f,
            pitchDeg = -55f,
            yawDeg = 35f,
            rotMatrix = frontRot,
            isThermalAttached = true,
            stripYaw = true
        )

        assertTrue(svgWithDongle.startsWith("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 120 120\">"))
        assertTrue(svgWithDongle.endsWith("</svg>"))
        assertTrue("Expected <polygon elements in SVG", svgWithDongle.contains("<polygon"))
        assertTrue("Tilt-only SVG should differ from World SVG when yaw != 0", svgTiltOnly != svgWithDongle)

        val factory = DocumentBuilderFactory.newInstance()
        val builder = factory.newDocumentBuilder()

        val docWith = builder.parse(InputSource(StringReader(svgWithDongle)))
        val docWithout = builder.parse(InputSource(StringReader(svgWithoutDongle)))
        assertEquals("svg", docWith.documentElement.tagName)
        val polyCountWith = docWith.getElementsByTagName("polygon").length
        val polyCountWithout = docWithout.getElementsByTagName("polygon").length
        assertTrue("Expected >= 5 polygons with dongle, got $polyCountWith", polyCountWith >= 5)
        assertTrue(
            "Expected thermal dongle to add polygons ($polyCountWith > $polyCountWithout)",
            polyCountWith > polyCountWithout
        )

        // Rear-facing orientation should render dual RGB lenses and glowing amber/orange IR lens
        val rearSvg = VirtualMobile3DMath.renderSvgSnapshot(
            rollDeg = 180f,
            pitchDeg = 0f,
            yawDeg = 147f,
            rotMatrix = VislocMath.identity3(),
            isThermalAttached = true,
            stripYaw = false
        )
        val docRear = builder.parse(InputSource(StringReader(rearSvg)))
        assertEquals("svg", docRear.documentElement.tagName)
        assertTrue("Rear view should show amber IR lens fill", rearSvg.contains("#FFAB00"))
    }
}
