package com.example.moge3dscanner.ui.main

import com.example.moge3dscanner.geometry.ThermalAlignmentTxt
import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import kotlin.math.abs

class ParallelThermalAlignerTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun discoverDatasetFrames_matchesSequencedAndSnapshotNamingAndIgnoresSidecars() {
        val dir = tempFolder.newFolder("dataset_mixed")
        File(dir, "00000001.jpg").writeBytes(byteArrayOf(1, 2))
        File(dir, "00000001_thermal.raw").writeBytes(ByteArray(10))
        File(dir, "00000001_thermal.png").writeBytes(byteArrayOf(3))
        File(dir, "00000001.mat").writeText("1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n")
        File(dir, "00000000.jpg").writeBytes(byteArrayOf(4, 5))
        File(dir, "00000000_fused.png").writeBytes(byteArrayOf(6))
        File(dir, "moge_rgb_999.png").writeBytes(byteArrayOf(7, 8))
        File(dir, "moge_thermal_999.raw").writeBytes(ByteArray(10))
        File(dir, "moge_thermal_999.png").writeBytes(byteArrayOf(9))
        File(dir, "moge_fused_999.png").writeBytes(byteArrayOf(10))
        File(dir, "999.mat").writeText("1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n")

        val specs = ParallelThermalAligner.discoverDatasetFrames(dir)
        assertEquals(3, specs.size)

        assertEquals("00000000.jpg", specs[0].rgbFile.name)
        assertEquals("00000000", specs[0].prefix)
        assertNull(specs[0].rawFile)

        assertEquals("00000001.jpg", specs[1].rgbFile.name)
        assertEquals("00000001", specs[1].prefix)
        assertEquals("00000001_thermal.raw", specs[1].rawFile?.name)
        assertEquals("00000001_thermal.png", specs[1].thermalPngFile?.name)
        assertEquals("00000001.mat", specs[1].matFile?.name)

        assertEquals("moge_rgb_999.png", specs[2].rgbFile.name)
        assertEquals("999", specs[2].prefix)
        assertEquals("moge_thermal_999.raw", specs[2].rawFile?.name)
        assertEquals("moge_thermal_999.png", specs[2].thermalPngFile?.name)
        assertEquals("999.mat", specs[2].matFile?.name)
    }

    @Test
    fun parseFramesCsvSkewMap_indexesFilenameStemAndFrameIndexAndIgnoresMissing() {
        val csv = tempFolder.newFile("frames.csv")
        csv.writeText(
            """
            frame_idx,rgb_timestamp_ms,thermal_timestamp_ms,sync_skew_ms,rgb_file,thermal_raw_file,thermal_min_c,thermal_center_c,thermal_max_c
            0,1000500,1000492,8,00000000.jpg,00000000_thermal.raw,21.30,26.10,33.40
            1,1000600,-1,-1,00000001.jpg,,0.00,0.00,0.00
            2,1000700,1000717,17,moge_rgb_1700.png,moge_thermal_1700.raw,22.00,27.00,34.00
            """.trimIndent() + "\n"
        )

        val map = ParallelThermalAligner.parseFramesCsvSkewMap(csv)
        assertEquals(8L, map["00000000.jpg"])
        assertEquals(8L, map["00000000"])
        assertEquals(8L, map["0"])
        assertFalse(map.containsKey("00000001.jpg"))
        assertFalse(map.containsKey("1"))
        assertEquals(17L, map["moge_rgb_1700.png"])
        assertEquals(17L, map["1700"])
        assertEquals(17L, map["00000002"])
    }

    @Test
    fun parseMatFile3x3_recoversRowMajorMatrixWithDatasetBatchSignConvention() {
        val matFile = tempFolder.newFile("00000000.mat")
        // Matches MainScreen / DatasetRecorder writeMatFile: cols 1 & 2 negated
        matFile.writeText(
            """
            0.866025 0.500000 -0.100000 0.000000
            0.500000 -0.866025 -0.200000 0.000000
            0.050000 -0.250000 -0.950000 0.000000
            0.000000 0.000000 0.000000 1.000000
            """.trimIndent() + "\n"
        )

        val parsed = ParallelThermalAligner.parseMatFile3x3(matFile)
        assertNotNull(parsed)
        val expected = floatArrayOf(
            0.866025f, -0.500000f, 0.100000f,
            0.500000f, 0.866025f, 0.200000f,
            0.050000f, 0.250000f, 0.950000f,
        )
        assertArrayEquals(expected, parsed!!, 1e-5f)
    }

    @Test
    fun updateFrameAlignTxtWithF3_andWriteAlignmentSummaryTxt_andRecursiveZipRoundTrip() {
        val dir = tempFolder.newFolder("dataset_pipeline")
        val alignDir = File(dir, "align").apply { mkdirs() }

        val rgbCalib = ThermalGeometryEngine.RgbCalibration()
        val baseCalib = ThermalGeometryEngine.DepthF2Calibration()
        val stage1 = ThermalAlignmentTxt.Stage1Alignment2D(
            rx = baseCalib.params9[3],
            ry = baseCalib.params9[4],
            rz = baseCalib.params9[5],
            duPx = 1.25,
            dvPx = -0.75,
            edgeScore2d = 0.42,
            coveragePct = 58.3,
            tMinC = 24.1,
            tP02C = 24.8,
            tP98C = 38.2,
            tMaxC = 39.5,
            accepted = true,
        )
        val rec0 = ThermalAlignmentTxt.FrameAlignmentRecord(
            frameStem = "00000000",
            rgbFileName = "00000000.jpg",
            rawFileName = "00000000_thermal.raw",
            matFileName = "00000000.mat",
            syncSkewMs = 11L,
            imuDeltaDeg = 0.0,
            rgbSharpness = 180.5,
            thermalInvert180 = false,
            keyframeScore = 0.91,
            stage1 = stage1,
            stage2F3 = null,
        )
        File(dir, "00000000.jpg").writeBytes(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xD9.toByte()))
        File(alignDir, "00000000_align.txt").writeText(
            ThermalAlignmentTxt.serializeFrameAlignmentTxt(rec0, rgbCalib, baseCalib),
        )

        val f3Params = baseCalib.params9.copyOf().apply {
            this[3] += 0.015
            this[6] = -0.15
        }
        val f3 = ThermalAlignmentTxt.Stage2Alignment3DF3(
            params9 = f3Params,
            f3Score = 0.67,
            accepted = true,
            coveragePct = 56.1,
        )
        val updated = ParallelThermalAligner.updateFrameAlignTxtWithF3(dir, "00000000", rgbCalib, baseCalib, f3)
        assertNotNull(updated)
        assertTrue(updated!!.stage2F3?.accepted == true)

        val reparsed = ThermalAlignmentTxt.parseFrameAlignmentTxt(File(alignDir, "00000000_align.txt").readText())
        assertNotNull(reparsed)
        assertEquals(0.67, reparsed!!.stage2F3!!.f3Score, 1e-4)
        assertEquals(-0.15, reparsed.stage2F3!!.params9[6], 1e-4)

        val summaryFile = ParallelThermalAligner.writeAlignmentSummaryTxt(
            dir,
            listOf(reparsed),
            intArrayOf(0),
        )
        assertTrue(summaryFile.exists())
        val summaryRows = ThermalAlignmentTxt.parseAlignmentSummaryTxt(summaryFile.readText())
        assertEquals(1, summaryRows.size)
        assertTrue(summaryRows[0].isRecommendedKf)

        val countPair = ParallelThermalAligner.countAlignedTxtFiles(dir)
        assertEquals(1, countPair.first)
        assertTrue(countPair.second)

        // Verify recursive STORED ZIP includes nested align/00000000_align.txt and alignment_summary.txt
        val zipFile = tempFolder.newFile("dataset_pipeline.zip")
        val entryCount = DatasetRecorder.writeStoredZipToFile(dir, zipFile)
        assertEquals(3, entryCount)

        val entryMap = HashMap<String, ByteArray>()
        ZipInputStream(zipFile.inputStream()).use { zis ->
            while (true) {
                val entry = zis.nextEntry ?: break
                assertEquals(ZipEntry.STORED, entry.method)
                entryMap[entry.name] = zis.readBytes()
                zis.closeEntry()
            }
        }
        assertTrue(entryMap.containsKey("00000000.jpg"))
        assertTrue(entryMap.containsKey("align/00000000_align.txt"))
        assertTrue(entryMap.containsKey("alignment_summary.txt"))
        assertEquals(
            File(alignDir, "00000000_align.txt").readText(),
            entryMap.getValue("align/00000000_align.txt").toString(Charsets.UTF_8),
        )
        assertEquals(
            summaryFile.readText(),
            entryMap.getValue("alignment_summary.txt").toString(Charsets.UTF_8),
        )
    }

    @Test
    fun alignDatasetWithLoaderToTxt_runsParallelAndUsesCacheOnSecondPass() = runBlocking {
        val dir = tempFolder.newFolder("dataset_parallel_run")
        val radio = RadiometricAlignmentSettings()
        val rawBytes = DatasetRecorder.serializeRawShortsLe(
            ShortArray(ThermalGeometryEngine.RAW_PIXELS) { idx ->
                val x = idx % ThermalGeometryEngine.RAW_W
                val y = idx / ThermalGeometryEngine.RAW_W
                if (x in 80..160 && y in 50..130) 20200 else 18800
            },
        )
        val csvRows = StringBuilder(DatasetRecorder.FRAMES_CSV_HEADER).append('\n')
        for (i in 0 until 4) {
            val prefix = String.format("%08d", i)
            File(dir, "$prefix.jpg").writeBytes(byteArrayOf(1))
            File(dir, "${prefix}_thermal.raw").writeBytes(rawBytes)
            File(dir, "$prefix.mat").writeText("1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n")
            csvRows.append(
                DatasetRecorder.formatCsvRow(
                    frameIdx = i,
                    rgbTimestampMs = 1000L + i * 200L,
                    thermalTimestampMs = 1005L + i * 200L,
                    rgbFile = "$prefix.jpg",
                    thermalRawFile = "${prefix}_thermal.raw",
                    minC = 24f,
                    centerC = 32f,
                    maxC = 40f,
                ),
            ).append('\n')
        }
        File(dir, "frames.csv").writeText(csvRows.toString())

        val specs = ParallelThermalAligner.discoverDatasetFrames(dir)
        val rgbGrid = ByteArray(ParallelThermalAligner.WORK_W * ParallelThermalAligner.WORK_H * 3) { bIdx ->
            val pix = bIdx / 3
            val x = pix % ParallelThermalAligner.WORK_W
            val y = pix / ParallelThermalAligner.WORK_W
            if (x in 50..110 && y in 35..85) 220.toByte() else 35.toByte()
        }

        val res1 = ParallelThermalAligner.alignDatasetWithLoaderToTxt(
            datasetDir = dir,
            frameSpecs = specs,
            radioSettings = radio,
            enableGles = false,
            recommendedKeyframeCount = 2,
            rgbLoader = { _, _ -> rgbGrid },
        )
        assertEquals(4, res1.records.size)
        assertEquals(0, res1.cachedHits)
        assertEquals(4, res1.computedCount)
        assertTrue(res1.summaryFile.exists())
        assertEquals(Pair(4, true), ParallelThermalAligner.countAlignedTxtFiles(dir))

        // Second run with forceRecompute=false should reuse all 4 cached _align.txt files
        val res2 = ParallelThermalAligner.alignDatasetWithLoaderToTxt(
            datasetDir = dir,
            frameSpecs = specs,
            radioSettings = radio,
            enableGles = false,
            forceRecompute = false,
            recommendedKeyframeCount = 2,
            rgbLoader = { _, _ -> error("Should not re-decode RGB when cached") },
        )
        assertEquals(4, res2.records.size)
        assertEquals(4, res2.cachedHits)
        assertEquals(0, res2.computedCount)
    }

    @Test
    fun glesComputeEdgeAccelerator_fallsBackToCpuSafelyOnJvmWithoutThrowing() {
        val gles = GlesComputeEdgeAccelerator()
        try {
            assertFalse(gles.isAvailable)
            val grid = FloatArray(16 * 16) { idx ->
                val x = idx % 16
                val y = idx / 16
                if (x >= 8 && y >= 6) 100f else 10f
            }
            val cpu = GlesComputeEdgeAccelerator.cpuBoxSmoothedSobel(grid, 16, 16)
            val actual = gles.computeSmoothedSobelEdges(grid, 16, 16)
            assertEquals(256, actual.size)
            for (i in actual.indices) {
                assertTrue(abs(cpu[i] - actual[i]) < 1e-6f)
            }
            assertTrue(actual[7 * 16 + 8] > 10f)
        } finally {
            gles.close()
        }
    }
}
