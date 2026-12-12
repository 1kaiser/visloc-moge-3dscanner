package com.example.moge3dscanner.ui.main

import com.example.moge3dscanner.geometry.OutOfCoreFusion
import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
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

class DiskWorkCacheTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun diskWorkCache_roundTripsMogePoseWindowStitchedMeshChunkAndClearsSafely() {
        val dir = tempFolder.newFolder("dataset_cache")
        val alignDir = File(dir, "align").apply { mkdirs() }
        val alignFile = File(alignDir, "00000000_align.txt").apply {
            writeText("# visloc-moge-thermal-align v1\nframe_stem=00000000\n")
        }
        val summaryFile = File(dir, "alignment_summary.txt").apply {
            writeText("# visloc-moge-thermal-alignment-summary v1\n")
        }
        File(dir, "00000000.jpg").writeBytes(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xD9.toByte()))

        val h = 12
        val w = 16
        val n = h * w
        val depthSafe = FloatArray(n) { i -> 0.5f + (i % 10) * 0.1f }
        val validMask = ByteArray(n) { i -> if (i % 7 == 0) 0 else 1 }
        val rgbU8 = ByteArray(n * 3) { i -> ((i * 29) and 0xFF).toByte() }
        val ptsGridCv = FloatArray(n * 3) { i ->
            val p = i / 3
            when (i % 3) {
                0 -> ((p % w) - w * 0.5f) * 0.01f
                1 -> ((p / w) - h * 0.5f) * 0.01f
                else -> depthSafe[p]
            }
        }
        val origView = ThermalGeometryEngine.reconstructUnprojectedViewFromCompact(
            h = h,
            w = w,
            depthSafe = depthSafe,
            validMask = validMask,
            rgbU8 = rgbU8,
            ptsGridCv = ptsGridCv,
            farCap = 12.5f,
            focal = 15.2,
            shift = 0.03,
            fovXDeg = 55.0,
            fovYDeg = 42.0,
        )

        DiskWorkCache.ensureMogeCacheCompatible(dir, "moge2_vits_480x640_int8.tflite", rotatePortraitRgbCcw = true)
        assertFalse(DiskWorkCache.hasMogeView(dir, "00000000"))
        DiskWorkCache.saveMogeView(dir, "00000000", origView)
        assertTrue(DiskWorkCache.hasMogeView(dir, "00000000"))

        val loadedView = DiskWorkCache.loadMogeView(dir, "00000000")
        assertNotNull(loadedView)
        assertEquals(origView.h, loadedView!!.h)
        assertEquals(origView.w, loadedView.w)
        assertEquals(origView.farCap, loadedView.farCap, 1e-6f)
        assertEquals(origView.focal, loadedView.focal, 1e-6)
        assertEquals(origView.shift, loadedView.shift, 1e-6)
        assertArrayEquals(origView.depthSafe, loadedView.depthSafe, 1e-6f)
        assertArrayEquals(origView.validMask, loadedView.validMask)
        assertArrayEquals(origView.rgbU8, loadedView.rgbU8)
        assertArrayEquals(origView.ptsGridCv, loadedView.ptsGridCv, 1e-6f)
        assertArrayEquals(origView.ptsCamGltf, loadedView.ptsCamGltf, 1e-6f)
        assertArrayEquals(origView.uvs, loadedView.uvs, 1e-6f)

        // Manifest mismatch should invalidate stale moge_*.bin files
        DiskWorkCache.ensureMogeCacheCompatible(dir, "moge3_dense.tflite", rotatePortraitRgbCcw = true)
        assertFalse(DiskWorkCache.hasMogeView(dir, "00000000"))
        assertNull(DiskWorkCache.loadMogeView(dir, "00000000"))

        // Re-save MoGe view + save Pose Window + Stitched Pose + Mesh Chunk + Blended Temps
        DiskWorkCache.saveMogeView(dir, "00000000", origView)
        val runKey = DiskWorkCache.computeRunKey(listOf("00000000", "00000001"), loopSteps = 8, targetViews = 20)
        assertEquals(12, runKey.length)
        assertEquals(runKey, DiskWorkCache.computeRunKey(listOf("00000000", "00000001"), loopSteps = 8, targetViews = 20))
        assertNotEquals(runKey, DiskWorkCache.computeRunKey(listOf("00000000", "00000002"), loopSteps = 8, targetViews = 20))

        val solvPix = ThermalGeometryEngine.SOLV_H * ThermalGeometryEngine.SOLV_W
        val poseEnc = floatArrayOf(0.1f, -0.2f, 1.5f, 0f, 0f, 0f, 1f, 0.8f, 0.7f)
        val poseDepth = FloatArray(solvPix) { 1.8f }
        val poseConf = FloatArray(solvPix) { 0.9f }
        val poseWorld = ThermalGeometryEngine.unprojectLoopViMViewGltf(
            poseDepth,
            poseEnc,
            ThermalGeometryEngine.SOLV_H,
            ThermalGeometryEngine.SOLV_W,
        )
        val poseView = ThermalGeometryEngine.LoopViMPoseView(
            depth = poseDepth,
            conf = poseConf,
            poseEnc = poseEnc,
            worldPtsGl = poseWorld,
        )
        DiskWorkCache.savePoseWindow(dir, runKey, 0, listOf(poseView))
        val loadedWin = DiskWorkCache.loadPoseWindow(dir, runKey, 0)
        assertNotNull(loadedWin)
        assertEquals(1, loadedWin!!.size)
        assertArrayEquals(poseEnc, loadedWin[0].poseEnc, 1e-6f)
        assertArrayEquals(poseDepth, loadedWin[0].depth, 1e-6f)
        assertArrayEquals(poseConf, loadedWin[0].conf, 1e-6f)
        assertArrayEquals(poseWorld, loadedWin[0].worldPtsGl, 1e-5f)

        DiskWorkCache.saveStitchedPose(dir, runKey, "00000000", poseView)
        val loadedStitched = DiskWorkCache.loadStitchedPose(dir, runKey, "00000000")
        assertNotNull(loadedStitched)
        assertEquals(0, loadedStitched!!.depth.size)
        assertArrayEquals(poseEnc, loadedStitched.poseEnc, 1e-6f)
        assertArrayEquals(poseConf, loadedStitched.conf, 1e-6f)
        assertArrayEquals(poseWorld, loadedStitched.worldPtsGl, 1e-6f)

        val tmpDir = DiskWorkCache.meshTmpDir(dir)
        val chunk = OutOfCoreFusion.StreamedViewMeshChunk(
            viewIdx = 0,
            vertOffset = 0,
            positions = floatArrayOf(0f, 0f, -1f, 1f, 0f, -1f, 0f, 1f, -1f),
            normals = floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 0f, 0f, 1f),
            colorsRgbU8 = byteArrayOf(10, 20, 30, 40, 50, 60, 70, 80, 90),
            indices = intArrayOf(0, 1, 2),
            ownTempC = floatArrayOf(25.5f, Float.NaN, 31.2f),
        )
        DiskWorkCache.saveMeshChunk(tmpDir, chunk)
        val loadedChunk = DiskWorkCache.loadMeshChunk(tmpDir, 0)
        assertEquals(0, loadedChunk.viewIdx)
        assertEquals(0, loadedChunk.vertOffset)
        assertArrayEquals(chunk.positions, loadedChunk.positions, 1e-6f)
        assertArrayEquals(chunk.normals, loadedChunk.normals, 1e-6f)
        assertArrayEquals(chunk.colorsRgbU8, loadedChunk.colorsRgbU8)
        assertArrayEquals(chunk.indices, loadedChunk.indices)
        assertEquals(25.5f, loadedChunk.ownTempC[0], 1e-5f)
        assertTrue(loadedChunk.ownTempC[1].isNaN())
        assertEquals(31.2f, loadedChunk.ownTempC[2], 1e-5f)

        val temps = floatArrayOf(26.0f, 27.5f, 32.0f)
        DiskWorkCache.saveChunkBlendedTemps(tmpDir, 0, temps)
        assertArrayEquals(temps, DiskWorkCache.loadChunkBlendedTemps(tmpDir, 0), 1e-6f)

        val stats = DiskWorkCache.getCacheStats(dir)
        assertEquals(1, stats.mogeCachedCount)
        assertEquals(1, stats.poseWindowCount)
        assertTrue(stats.totalBytes > 0L)

        // Verify ZIP excludes work_cache/ while retaining align/*.txt and alignment_summary.txt
        val zipFile = tempFolder.newFile("dataset_excl.zip")
        val entryCount = DatasetRecorder.writeStoredZipToFile(dir, zipFile)
        assertEquals(3, entryCount)
        val entryNames = HashSet<String>()
        ZipInputStream(zipFile.inputStream()).use { zis ->
            while (true) {
                val e = zis.nextEntry ?: break
                assertEquals(ZipEntry.STORED, e.method)
                entryNames.add(e.name)
                zis.closeEntry()
            }
        }
        assertTrue(entryNames.contains("00000000.jpg"))
        assertTrue(entryNames.contains("align/00000000_align.txt"))
        assertTrue(entryNames.contains("alignment_summary.txt"))
        assertFalse(entryNames.any { it.contains(DiskWorkCache.WORK_CACHE_DIR_NAME) })

        // clearCache removes ONLY work_cache/ and preserves align/*.txt + alignment_summary.txt
        assertTrue(DiskWorkCache.clearCache(dir))
        assertEquals(WorkCacheStats(0, 0, 0L), DiskWorkCache.getCacheStats(dir))
        assertTrue(alignFile.exists())
        assertTrue(summaryFile.exists())
    }

    @Test
    fun streamingMeshExporter_matchesMonolithicGlbAndRadiometricPlyByteForByte() {
        val dir = tempFolder.newFolder("streaming_parity")
        val tmpDir = DiskWorkCache.meshTmpDir(dir)

        val chunk0 = OutOfCoreFusion.StreamedViewMeshChunk(
            viewIdx = 0,
            vertOffset = 0,
            positions = floatArrayOf(
                0f, 0f, -1f,
                1f, 0f, -1f,
                0f, 1f, -1f,
                1f, 1f, -1.2f,
            ),
            normals = floatArrayOf(
                0f, 0f, 1f,
                0f, 0f, 1f,
                0f, 0f, 1f,
                0f, 0.1f, 0.99f,
            ),
            colorsRgbU8 = byteArrayOf(
                20, 40, 200.toByte(),
                60, 120, 180.toByte(),
                240.toByte(), 80, 30,
                15, 200.toByte(), 90,
            ),
            indices = intArrayOf(0, 1, 2, 2, 1, 3),
            ownTempC = floatArrayOf(24.5f, 28.0f, 35.5f, Float.NaN),
        )
        val chunk1 = OutOfCoreFusion.StreamedViewMeshChunk(
            viewIdx = 1,
            vertOffset = 4,
            positions = floatArrayOf(
                1.5f, 0f, -1.3f,
                2.5f, 0f, -1.3f,
                1.5f, 1f, -1.4f,
                2.5f, 1f, -1.5f,
            ),
            normals = floatArrayOf(
                -0.1f, 0f, 0.99f,
                -0.1f, 0f, 0.99f,
                0f, 0f, 1f,
                0f, 0f, 1f,
            ),
            colorsRgbU8 = byteArrayOf(
                90, 95, 100,
                140.toByte(), 145.toByte(), 150.toByte(),
                190.toByte(), 20, 45,
                255.toByte(), 255.toByte(), 0,
            ),
            indices = intArrayOf(4, 5, 6, 6, 5, 7),
            ownTempC = floatArrayOf(Float.NaN, 29.2f, 33.4f, 38.8f),
        )

        val temp0 = floatArrayOf(24.8f, 28.1f, 35.9f, Float.NaN)
        val temp1 = floatArrayOf(26.2f, 29.5f, 33.4f, 39.1f)
        DiskWorkCache.saveMeshChunk(tmpDir, chunk0)
        DiskWorkCache.saveMeshChunk(tmpDir, chunk1)
        DiskWorkCache.saveChunkBlendedTemps(tmpDir, 0, temp0)
        DiskWorkCache.saveChunkBlendedTemps(tmpDir, 1, temp1)

        val allPos = chunk0.positions + chunk1.positions
        val allNrm = chunk0.normals + chunk1.normals
        val allRgb = chunk0.colorsRgbU8 + chunk1.colorsRgbU8
        val allIdx = chunk0.indices + chunk1.indices
        val allTemp = temp0 + temp1
        val tLo = 24.0
        val tHi = 40.0
        val allThU8 = ThermalGeometryEngine.applyIronbowWhiteBg(allTemp, tLo, tHi)
        val allFusedU8 = ByteArray(allRgb.size) { b ->
            val v = b / 3
            if (allTemp[v].isFinite()) allThU8[b] else allRgb[b]
        }
        val lat = 26.4732648
        val lon = 73.1150827

        // 1. RGB GLB byte-for-byte parity
        val expectedRgbGlb = ThermalGeometryEngine.exportMeshToGlb(
            positions = allPos,
            colorsU8 = allRgb,
            indices = allIdx,
            normals = allNrm,
            nodeName = "LoopViMRgbMesh",
            latitude = lat,
            longitude = lon,
        )
        val outRgb = File(dir, "rgb.glb")
        val statsRgb = StreamingMeshExporter.streamMeshChunksToGlbFile(
            outFile = outRgb,
            chunkCount = 2,
            loadChunk = { DiskWorkCache.loadMeshChunk(tmpDir, it) },
            loadBlendedTemp = { DiskWorkCache.loadChunkBlendedTemps(tmpDir, it) },
            colorKind = StreamingMeshExporter.GlbColorKind.RGB,
            tLo = tLo,
            tHi = tHi,
            nodeName = "LoopViMRgbMesh",
            latitude = lat,
            longitude = lon,
        )
        assertEquals(8, statsRgb.vertexCount)
        assertEquals(4, statsRgb.triangleCount)
        assertArrayEquals(expectedRgbGlb, outRgb.readBytes())

        // 2. FUSED GLB byte-for-byte parity
        val expectedFusedGlb = ThermalGeometryEngine.exportMeshToGlb(
            positions = allPos,
            colorsU8 = allFusedU8,
            indices = allIdx,
            normals = allNrm,
            nodeName = "LoopViMFusedMesh",
            latitude = lat,
            longitude = lon,
        )
        val outFused = File(dir, "fused.glb")
        StreamingMeshExporter.streamMeshChunksToGlbFile(
            outFile = outFused,
            chunkCount = 2,
            loadChunk = { DiskWorkCache.loadMeshChunk(tmpDir, it) },
            loadBlendedTemp = { DiskWorkCache.loadChunkBlendedTemps(tmpDir, it) },
            colorKind = StreamingMeshExporter.GlbColorKind.FUSED,
            tLo = tLo,
            tHi = tHi,
            nodeName = "LoopViMFusedMesh",
            latitude = lat,
            longitude = lon,
        )
        assertArrayEquals(expectedFusedGlb, outFused.readBytes())

        // 3. THERMAL_ONLY GLB byte-for-byte parity
        // Triangles where all 3 vertices have finite tempC: tri(0,1,2) in chunk0; tri(4,5,6) and (6,5,7) in chunk1
        val sub0 = OutOfCoreFusion.extractThermalChunkSubmesh(
            chunk0.positions, chunk0.normals, ThermalGeometryEngine.applyIronbowWhiteBg(temp0, tLo, tHi),
            chunk0.indices, chunk0.vertOffset, temp0, 0,
        )
        val sub1 = OutOfCoreFusion.extractThermalChunkSubmesh(
            chunk1.positions, chunk1.normals, ThermalGeometryEngine.applyIronbowWhiteBg(temp1, tLo, tHi),
            chunk1.indices, chunk1.vertOffset, temp1, sub0.positions.size / 3,
        )
        val expectedThGlb = ThermalGeometryEngine.exportMeshToGlb(
            positions = sub0.positions + sub1.positions,
            colorsU8 = sub0.colorsU8 + sub1.colorsU8,
            indices = sub0.indices + sub1.indices,
            normals = sub0.normals + sub1.normals,
            nodeName = "LoopViMThermalOnlyMesh",
            latitude = lat,
            longitude = lon,
        )
        val outTh = File(dir, "thermal.glb")
        val statsTh = StreamingMeshExporter.streamMeshChunksToGlbFile(
            outFile = outTh,
            chunkCount = 2,
            loadChunk = { DiskWorkCache.loadMeshChunk(tmpDir, it) },
            loadBlendedTemp = { DiskWorkCache.loadChunkBlendedTemps(tmpDir, it) },
            colorKind = StreamingMeshExporter.GlbColorKind.THERMAL_ONLY,
            tLo = tLo,
            tHi = tHi,
            nodeName = "LoopViMThermalOnlyMesh",
            latitude = lat,
            longitude = lon,
        )
        assertEquals(7, statsTh.vertexCount)
        assertEquals(3, statsTh.triangleCount)
        assertArrayEquals(expectedThGlb, outTh.readBytes())

        // 4. Radiometric PLY byte-for-byte parity
        val expectedPly = ThermalGeometryEngine.exportRadiometricPly(
            positions = allPos,
            colorsU8 = allThU8,
            tempC = allTemp,
            latitude = lat,
            longitude = lon,
        )
        val outPly = File(dir, "radiometric.ply")
        val plyLen = StreamingMeshExporter.streamMeshChunksToRadiometricPlyFile(
            outFile = outPly,
            chunkCount = 2,
            loadChunk = { DiskWorkCache.loadMeshChunk(tmpDir, it) },
            loadBlendedTemp = { DiskWorkCache.loadChunkBlendedTemps(tmpDir, it) },
            tLo = tLo,
            tHi = tHi,
            latitude = lat,
            longitude = lon,
        )
        assertEquals(expectedPly.size.toLong(), plyLen)
        assertArrayEquals(expectedPly, outPly.readBytes())
    }
}
