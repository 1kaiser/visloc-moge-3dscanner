package com.example.moge3dscanner.ui.main

import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DatasetRecorderTest {

    @Test
    fun datasetCaptureRate_hasExpectedLabelsFpsAndIntervals() {
        assertEquals("15 FPS", DatasetCaptureRate.FPS_15.label)
        assertEquals(15, DatasetCaptureRate.FPS_15.targetFps)
        assertEquals(66L, DatasetCaptureRate.FPS_15.minIntervalMs)

        assertEquals("5 FPS", DatasetCaptureRate.FPS_5.label)
        assertEquals(5, DatasetCaptureRate.FPS_5.targetFps)
        assertEquals(200L, DatasetCaptureRate.FPS_5.minIntervalMs)

        assertEquals("1-Shot", DatasetCaptureRate.MANUAL.label)
        assertEquals(0, DatasetCaptureRate.MANUAL.targetFps)
        assertEquals(0L, DatasetCaptureRate.MANUAL.minIntervalMs)

        assertEquals(DatasetCaptureRate.FPS_5, DatasetCaptureRate.FPS_15.next())
        assertEquals(DatasetCaptureRate.MANUAL, DatasetCaptureRate.FPS_5.next())
        assertEquals(DatasetCaptureRate.FPS_15, DatasetCaptureRate.MANUAL.next())
    }

    @Test
    fun shouldAcceptFrame_enforcesIntervalFirstFrameAndManualMode() {
        // First frame (lastAcceptedMs < 0) is always accepted
        assertTrue(DatasetRecorder.shouldAcceptFrame(nowMs = 10L, lastAcceptedMs = -1L, minIntervalMs = 66L))

        // Manual / zero-interval mode always accepts
        assertTrue(DatasetRecorder.shouldAcceptFrame(nowMs = 1000L, lastAcceptedMs = 1000L, minIntervalMs = 0L))

        // 15 FPS (66 ms interval)
        assertFalse(DatasetRecorder.shouldAcceptFrame(nowMs = 1065L, lastAcceptedMs = 1000L, minIntervalMs = 66L))
        assertTrue(DatasetRecorder.shouldAcceptFrame(nowMs = 1066L, lastAcceptedMs = 1000L, minIntervalMs = 66L))
        assertTrue(DatasetRecorder.shouldAcceptFrame(nowMs = 1100L, lastAcceptedMs = 1000L, minIntervalMs = 66L))

        // 5 FPS (200 ms interval)
        assertFalse(DatasetRecorder.shouldAcceptFrame(nowMs = 1199L, lastAcceptedMs = 1000L, minIntervalMs = 200L))
        assertTrue(DatasetRecorder.shouldAcceptFrame(nowMs = 1200L, lastAcceptedMs = 1000L, minIntervalMs = 200L))

        // Non-monotonic timestamp should not trigger premature capture
        assertFalse(DatasetRecorder.shouldAcceptFrame(nowMs = 950L, lastAcceptedMs = 1000L, minIntervalMs = 66L))
    }

    @Test
    fun serializeRawShortsLe_producesExact98304BytesInLittleEndianOrder() {
        val raw = ShortArray(ThermalGeometryEngine.RAW_PIXELS) { i ->
            when (i) {
                0 -> 0x1234.toShort()
                1 -> (-1).toShort()      // 0xFFFF unsigned 65535
                2 -> 0x8001.toShort()    // unsigned 32769
                ThermalGeometryEngine.RAW_PIXELS - 1 -> 0x00AB.toShort()
                else -> (18000 + (i % 500)).toShort()
            }
        }

        val bytes = DatasetRecorder.serializeRawShortsLe(raw)
        assertEquals(98304, bytes.size)

        // Little-endian checks: LSB first, MSB second
        assertEquals(0x34.toByte(), bytes[0])
        assertEquals(0x12.toByte(), bytes[1])
        assertEquals(0xFF.toByte(), bytes[2])
        assertEquals(0xFF.toByte(), bytes[3])
        assertEquals(0x01.toByte(), bytes[4])
        assertEquals(0x80.toByte(), bytes[5])

        val lastOff = (ThermalGeometryEngine.RAW_PIXELS - 1) * 2
        assertEquals(0xAB.toByte(), bytes[lastOff])
        assertEquals(0x00.toByte(), bytes[lastOff + 1])

        // Round-trip via ThermalGeometryEngine.parseRawThermalU16
        val parsed = ThermalGeometryEngine.parseRawThermalU16(bytes)
        assertEquals(0x1234, parsed.rawU16[0])
        assertEquals(0xFFFF, parsed.rawU16[1])
        assertEquals(0x8001, parsed.rawU16[2])
        assertEquals(0x00AB, parsed.rawU16[ThermalGeometryEngine.RAW_PIXELS - 1])
    }

    @Test
    fun formatCsvRow_formatsHeaderAlignedFieldsWithPositiveSkew() {
        assertEquals(9, DatasetRecorder.FRAMES_CSV_HEADER.split(",").size)

        val row = DatasetRecorder.formatCsvRow(
            frameIdx = 7,
            rgbTimestampMs = 1710000000500L,
            thermalTimestampMs = 1710000000492L,
            rgbFile = "00000007.jpg",
            thermalRawFile = "00000007_thermal.raw",
            minC = 21.346f,
            centerC = 28.5f,
            maxC = 37.9f,
        )
        assertEquals(
            "7,1710000000500,1710000000492,8,00000007.jpg,00000007_thermal.raw,21.35,28.50,37.90",
            row,
        )
        assertEquals(9, row.split(",").size)

        // Thermal timestamp slightly ahead of RGB should still yield positive abs skew
        val aheadRow = DatasetRecorder.formatCsvRow(
            frameIdx = 8,
            rgbTimestampMs = 1000L,
            thermalTimestampMs = 1015L,
            rgbFile = "00000008.jpg",
            thermalRawFile = "00000008_thermal.raw",
            minC = 20f,
            centerC = 25f,
            maxC = 30f,
        )
        assertEquals("8,1000,1015,15,00000008.jpg,00000008_thermal.raw,20.00,25.00,30.00", aheadRow)

        // RGB-only capture without thermal snapshot
        val rgbOnlyRow = DatasetRecorder.formatCsvRow(
            frameIdx = 9,
            rgbTimestampMs = 2000L,
            thermalTimestampMs = null,
            rgbFile = "00000009.jpg",
            thermalRawFile = null,
            minC = Float.NaN,
            centerC = 0f,
            maxC = Float.POSITIVE_INFINITY,
        )
        assertEquals("9,2000,-1,-1,00000009.jpg,,,0.00,", rgbOnlyRow)
        assertEquals(9, rgbOnlyRow.split(",").size)
    }
}
