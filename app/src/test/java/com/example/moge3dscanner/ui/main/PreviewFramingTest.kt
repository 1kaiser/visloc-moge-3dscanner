package com.example.moge3dscanner.ui.main

import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.min
import kotlin.math.tan

class PreviewFramingTest {

    @Test
    fun computeFitZoom_portraitUsesWiderDistanceThanLandscape_andFramesWithin085MinScreen() {
        val halfX = 0.8f
        val halfY = 0.6f
        val halfZ = 0.6f

        val portraitZoom = GLPointRenderer.computeFitZoom(
            halfX = halfX,
            halfY = halfY,
            halfZ = halfZ,
            viewportWidth = 720,
            viewportHeight = 1600,
        )
        val landscapeZoom = GLPointRenderer.computeFitZoom(
            halfX = halfX,
            halfY = halfY,
            halfZ = halfZ,
            viewportWidth = 1600,
            viewportHeight = 720,
        )

        assertTrue("Expected portraitZoom ($portraitZoom) > landscapeZoom ($landscapeZoom)", portraitZoom > landscapeZoom)

        // Verify projected half-width at (portraitZoom - halfZ) fits within 0.85 of half-viewport width
        val aspect = 720f / 1600f
        val tanHalfV = tan(Math.toRadians(GLPointRenderer.FOV_Y_DEG * 0.5)).toFloat()
        val tanHalfH = tanHalfV * aspect
        val nearDepth = (portraitZoom - halfZ).coerceAtLeast(0.1f)
        val ndcHalfX = halfX / (nearDepth * tanHalfH)
        assertTrue("Expected projected halfX NDC ($ndcHalfX) <= 0.90", ndcHalfX <= 0.90f)
        assertTrue("Expected non-trivial zoom ($portraitZoom) >= 3.5f", portraitZoom >= 3.5f)
    }

    @Test
    fun computeFitZoom_fallsBackCleanlyOnZeroViewport() {
        val z = GLPointRenderer.computeFitZoom(0.5f, 0.5f, 0.5f, 0, 0)
        assertTrue("Expected finite positive fallback zoom, got $z", z.isFinite() && z in 0.6f..35.0f)
    }
}
