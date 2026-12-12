package com.example.moge3dscanner.ui.main

import android.util.Log
import com.example.moge3dscanner.geometry.OutOfCoreFusion
import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.min

data class WorkCacheStats(
    val mogeCachedCount: Int,
    val poseWindowCount: Int,
    val totalBytes: Long,
)

/**
 * Disk-backed intermediate work cache under `<datasetDir>/work_cache/` for out-of-core
 * multi-view MoGe-2 unprojections, LoopViM sliding-window poses, stitched poses, and
 * per-view mesh chunks. All writes go to `.tmp` files and rename atomically.
 */
object DiskWorkCache {

    private const val TAG = "DiskWorkCache"
    const val WORK_CACHE_DIR_NAME = "work_cache"

    private const val VERSION = 1
    private const val MAGIC_MOGE = 0x4D4F4745       // "MOGE"
    private const val MAGIC_POSE_WIN = 0x5057494E   // "PWIN"
    private const val MAGIC_POSE_STITCH = 0x50535443 // "PSTC"
    private const val MAGIC_MESH_CHUNK = 0x4D43484B // "MCHK"
    private const val MAGIC_CHUNK_TEMP = 0x43544D50 // "CTMP"

    private const val IO_CHUNK_FLOATS = 16384 // 64 KB buffer
    private const val IO_CHUNK_INTS = 16384

    private fun workCacheDir(datasetDir: File): File = File(datasetDir, WORK_CACHE_DIR_NAME)

    private fun sanitizeStem(stem: String): String =
        stem.replace(Regex("[^A-Za-z0-9._-]"), "_")

    fun getCacheStats(datasetDir: File): WorkCacheStats {
        val cacheDir = workCacheDir(datasetDir)
        if (!cacheDir.exists() || !cacheDir.isDirectory) {
            return WorkCacheStats(0, 0, 0L)
        }
        var mogeCount = 0
        var poseWinCount = 0
        var totalBytes = 0L
        cacheDir.walkTopDown().filter { it.isFile }.forEach { f ->
            totalBytes += f.length()
            val parent = f.parentFile
            if (parent == cacheDir && f.name.startsWith("moge_") && f.name.endsWith(".bin")) {
                mogeCount++
            } else if (
                parent != null &&
                parent.parentFile == cacheDir &&
                parent.name.startsWith("poses_") &&
                f.name.startsWith("win_") &&
                f.name.endsWith(".bin")
            ) {
                poseWinCount++
            }
        }
        return WorkCacheStats(mogeCount, poseWinCount, totalBytes)
    }

    fun clearCache(datasetDir: File): Boolean {
        val cacheDir = workCacheDir(datasetDir)
        if (!cacheDir.exists()) return true
        return cacheDir.deleteRecursively()
    }

    fun computeRunKey(frameStems: List<String>, loopSteps: Int, targetViews: Int): String {
        val md = MessageDigest.getInstance("SHA-256")
        md.update("v1|tv=$targetViews|ls=$loopSteps|n=${frameStems.size}|".toByteArray(Charsets.UTF_8))
        for (stem in frameStems) {
            md.update(stem.toByteArray(Charsets.UTF_8))
            md.update('|'.code.toByte())
        }
        val digest = md.digest()
        val hex = StringBuilder(12)
        for (i in 0 until 6) {
            val b = digest[i].toInt() and 0xFF
            hex.append(Character.forDigit((b ushr 4) and 0xF, 16))
            hex.append(Character.forDigit(b and 0xF, 16))
        }
        return hex.toString()
    }

    fun ensureMogeCacheCompatible(
        datasetDir: File,
        modelName: String,
        rotatePortraitRgbCcw: Boolean,
    ) {
        val cacheDir = workCacheDir(datasetDir).apply { mkdirs() }
        val manifestFile = File(cacheDir, "moge_manifest.txt")
        val expected = "model=$modelName\nrotate_portrait_rgb_ccw=$rotatePortraitRgbCcw\n"
        val current = runCatching {
            if (manifestFile.exists()) manifestFile.readText() else null
        }.getOrNull()
        if (current == expected) return

        cacheDir.listFiles { f ->
            f.isFile && f.name.startsWith("moge_") && f.name.endsWith(".bin")
        }?.forEach { stale ->
            runCatching { stale.delete() }
        }
        writeTextAtomic(manifestFile, expected)
    }

    fun hasMogeView(datasetDir: File, frameStem: String): Boolean {
        val f = File(workCacheDir(datasetDir), "moge_${sanitizeStem(frameStem)}.bin")
        return f.exists() && f.isFile && f.length() > 32L
    }

    fun saveMogeView(
        datasetDir: File,
        frameStem: String,
        view: ThermalGeometryEngine.UnprojectedView,
    ) {
        val target = File(workCacheDir(datasetDir), "moge_${sanitizeStem(frameStem)}.bin")
        val n = view.h * view.w
        writeBinaryAtomic(target) { dos ->
            dos.writeInt(MAGIC_MOGE)
            dos.writeInt(VERSION)
            dos.writeInt(view.h)
            dos.writeInt(view.w)
            dos.writeFloat(view.farCap)
            dos.writeDouble(view.focal)
            dos.writeDouble(view.shift)
            dos.writeDouble(view.fovXDeg)
            dos.writeDouble(view.fovYDeg)
            writeFloatArray(dos, view.depthSafe, n)
            writeByteArray(dos, view.validMask, n)
            writeByteArray(dos, view.rgbU8, n * 3)
            writeFloatArray(dos, view.ptsGridCv, n * 3)
        }
    }

    fun loadMogeView(
        datasetDir: File,
        frameStem: String,
    ): ThermalGeometryEngine.UnprojectedView? {
        val target = File(workCacheDir(datasetDir), "moge_${sanitizeStem(frameStem)}.bin")
        if (!target.exists() || !target.isFile) return null
        return try {
            DataInputStream(BufferedInputStream(FileInputStream(target), 65536)).use { dis ->
                if (dis.readInt() != MAGIC_MOGE || dis.readInt() != VERSION) return null
                val h = dis.readInt()
                val w = dis.readInt()
                if (h <= 0 || w <= 0) return null
                val n = h * w
                val farCap = dis.readFloat()
                val focal = dis.readDouble()
                val shift = dis.readDouble()
                val fovXDeg = dis.readDouble()
                val fovYDeg = dis.readDouble()
                val depthSafe = readFloatArray(dis, n)
                val validMask = readByteArray(dis, n)
                val rgbU8 = readByteArray(dis, n * 3)
                val ptsGridCv = readFloatArray(dis, n * 3)
                ThermalGeometryEngine.reconstructUnprojectedViewFromCompact(
                    h = h,
                    w = w,
                    depthSafe = depthSafe,
                    validMask = validMask,
                    rgbU8 = rgbU8,
                    ptsGridCv = ptsGridCv,
                    farCap = farCap,
                    focal = focal,
                    shift = shift,
                    fovXDeg = fovXDeg,
                    fovYDeg = fovYDeg,
                )
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Corrupt MoGe work cache ${target.name}, ignoring", t)
            null
        }
    }

    fun savePoseWindow(
        datasetDir: File,
        runKey: String,
        windowIdx: Int,
        poses: List<ThermalGeometryEngine.LoopViMPoseView>,
    ) {
        val poseDir = File(workCacheDir(datasetDir), "poses_${sanitizeStem(runKey)}")
        val target = File(poseDir, "win_$windowIdx.bin")
        val h = ThermalGeometryEngine.SOLV_H
        val w = ThermalGeometryEngine.SOLV_W
        val pix = h * w
        writeBinaryAtomic(target) { dos ->
            dos.writeInt(MAGIC_POSE_WIN)
            dos.writeInt(VERSION)
            dos.writeInt(poses.size)
            dos.writeInt(h)
            dos.writeInt(w)
            for (pose in poses) {
                writeFloatArray(dos, pose.poseEnc, 9)
                writeFloatArray(dos, pose.depth, pix)
                writeFloatArray(dos, pose.conf, pix)
            }
        }
    }

    fun loadPoseWindow(
        datasetDir: File,
        runKey: String,
        windowIdx: Int,
    ): List<ThermalGeometryEngine.LoopViMPoseView>? {
        val poseDir = File(workCacheDir(datasetDir), "poses_${sanitizeStem(runKey)}")
        val target = File(poseDir, "win_$windowIdx.bin")
        if (!target.exists() || !target.isFile) return null
        return try {
            DataInputStream(BufferedInputStream(FileInputStream(target), 65536)).use { dis ->
                if (dis.readInt() != MAGIC_POSE_WIN || dis.readInt() != VERSION) return null
                val count = dis.readInt()
                val h = dis.readInt()
                val w = dis.readInt()
                if (count < 0 || h <= 0 || w <= 0) return null
                val pix = h * w
                val out = ArrayList<ThermalGeometryEngine.LoopViMPoseView>(count)
                for (i in 0 until count) {
                    val poseEnc = readFloatArray(dis, 9)
                    val depth = readFloatArray(dis, pix)
                    val conf = readFloatArray(dis, pix)
                    val worldPtsGl = ThermalGeometryEngine.unprojectLoopViMViewGltf(depth, poseEnc, h, w)
                    out.add(
                        ThermalGeometryEngine.LoopViMPoseView(
                            depth = depth,
                            conf = conf,
                            poseEnc = poseEnc,
                            worldPtsGl = worldPtsGl,
                        ),
                    )
                }
                out
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Corrupt pose window cache ${target.name}, ignoring", t)
            null
        }
    }

    fun saveStitchedPose(
        datasetDir: File,
        runKey: String,
        frameStem: String,
        pose: ThermalGeometryEngine.LoopViMPoseView,
    ) {
        val poseDir = File(workCacheDir(datasetDir), "poses_${sanitizeStem(runKey)}")
        val target = File(poseDir, "stitched_${sanitizeStem(frameStem)}.bin")
        val nPix = pose.conf.size
        writeBinaryAtomic(target) { dos ->
            dos.writeInt(MAGIC_POSE_STITCH)
            dos.writeInt(VERSION)
            writeFloatArray(dos, pose.poseEnc, 9)
            dos.writeInt(nPix)
            writeFloatArray(dos, pose.conf, nPix)
            writeFloatArray(dos, pose.worldPtsGl, nPix * 3)
        }
    }

    fun loadStitchedPose(
        datasetDir: File,
        runKey: String,
        frameStem: String,
    ): ThermalGeometryEngine.LoopViMPoseView? {
        val poseDir = File(workCacheDir(datasetDir), "poses_${sanitizeStem(runKey)}")
        val target = File(poseDir, "stitched_${sanitizeStem(frameStem)}.bin")
        if (!target.exists() || !target.isFile) return null
        return try {
            DataInputStream(BufferedInputStream(FileInputStream(target), 65536)).use { dis ->
                if (dis.readInt() != MAGIC_POSE_STITCH || dis.readInt() != VERSION) return null
                val poseEnc = readFloatArray(dis, 9)
                val nPix = dis.readInt()
                if (nPix < 0) return null
                val conf = readFloatArray(dis, nPix)
                val worldPtsGl = readFloatArray(dis, nPix * 3)
                ThermalGeometryEngine.LoopViMPoseView(
                    depth = FloatArray(0),
                    conf = conf,
                    poseEnc = poseEnc,
                    worldPtsGl = worldPtsGl,
                )
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Corrupt stitched pose cache ${target.name}, ignoring", t)
            null
        }
    }

    fun meshTmpDir(datasetDir: File): File =
        File(workCacheDir(datasetDir), "mesh_tmp").apply { mkdirs() }

    fun exportsDir(datasetDir: File): File =
        File(workCacheDir(datasetDir), "exports").apply { mkdirs() }

    fun clearMeshTmp(datasetDir: File) {
        File(workCacheDir(datasetDir), "mesh_tmp").deleteRecursively()
    }

    fun saveMeshChunk(tmpDir: File, chunk: OutOfCoreFusion.StreamedViewMeshChunk) {
        val target = File(tmpDir, "chunk_${chunk.viewIdx}.bin")
        writeBinaryAtomic(target) { dos ->
            dos.writeInt(MAGIC_MESH_CHUNK)
            dos.writeInt(VERSION)
            dos.writeInt(chunk.viewIdx)
            dos.writeInt(chunk.vertOffset)
            writeFloatArray(dos, chunk.positions, chunk.positions.size)
            writeFloatArray(dos, chunk.normals, chunk.normals.size)
            writeByteArray(dos, chunk.colorsRgbU8, chunk.colorsRgbU8.size)
            writeIntArray(dos, chunk.indices, chunk.indices.size)
            writeFloatArray(dos, chunk.ownTempC, chunk.ownTempC.size)
        }
    }

    fun loadMeshChunk(tmpDir: File, viewIdx: Int): OutOfCoreFusion.StreamedViewMeshChunk {
        val target = File(tmpDir, "chunk_${viewIdx}.bin")
        DataInputStream(BufferedInputStream(FileInputStream(target), 65536)).use { dis ->
            val magic = dis.readInt()
            val ver = dis.readInt()
            if (magic != MAGIC_MESH_CHUNK || ver != VERSION) {
                throw IOException("Invalid mesh chunk header in ${target.name}")
            }
            val readViewIdx = dis.readInt()
            val vertOffset = dis.readInt()
            val positions = readFloatArray(dis)
            val normals = readFloatArray(dis)
            val colorsRgbU8 = readByteArray(dis)
            val indices = readIntArray(dis)
            val ownTempC = readFloatArray(dis)
            return OutOfCoreFusion.StreamedViewMeshChunk(
                viewIdx = readViewIdx,
                vertOffset = vertOffset,
                positions = positions,
                normals = normals,
                colorsRgbU8 = colorsRgbU8,
                indices = indices,
                ownTempC = ownTempC,
            )
        }
    }

    fun saveChunkBlendedTemps(tmpDir: File, viewIdx: Int, tempC: FloatArray) {
        val target = File(tmpDir, "chunk_${viewIdx}_temp.bin")
        writeBinaryAtomic(target) { dos ->
            dos.writeInt(MAGIC_CHUNK_TEMP)
            dos.writeInt(VERSION)
            dos.writeInt(viewIdx)
            writeFloatArray(dos, tempC, tempC.size)
        }
    }

    fun loadChunkBlendedTemps(tmpDir: File, viewIdx: Int): FloatArray {
        val target = File(tmpDir, "chunk_${viewIdx}_temp.bin")
        DataInputStream(BufferedInputStream(FileInputStream(target), 65536)).use { dis ->
            val magic = dis.readInt()
            val ver = dis.readInt()
            if (magic != MAGIC_CHUNK_TEMP || ver != VERSION) {
                throw IOException("Invalid chunk temp header in ${target.name}")
            }
            dis.readInt() // viewIdx
            return readFloatArray(dis)
        }
    }

    private fun writeBinaryAtomic(target: File, block: (DataOutputStream) -> Unit) {
        target.parentFile?.mkdirs()
        val tmp = File(target.parentFile, ".${target.name}.tmp.${Thread.currentThread().id}")
        try {
            DataOutputStream(BufferedOutputStream(FileOutputStream(tmp), 65536)).use(block)
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
        } catch (t: Throwable) {
            runCatching { tmp.delete() }
            throw t
        }
    }

    private fun writeTextAtomic(target: File, text: String) {
        target.parentFile?.mkdirs()
        val tmp = File(target.parentFile, ".${target.name}.tmp.${Thread.currentThread().id}")
        try {
            tmp.writeText(text)
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
        } catch (t: Throwable) {
            runCatching { tmp.delete() }
            throw t
        }
    }

    private fun writeByteArray(dos: DataOutputStream, arr: ByteArray, count: Int) {
        val len = min(count, arr.size)
        dos.writeInt(len)
        if (len > 0) dos.write(arr, 0, len)
    }

    private fun readByteArray(dis: DataInputStream, expectedLen: Int = -1): ByteArray {
        val len = dis.readInt()
        if (len < 0 || (expectedLen >= 0 && len != expectedLen)) {
            throw IOException("Unexpected byte array length $len (expected $expectedLen)")
        }
        val out = ByteArray(len)
        if (len > 0) dis.readFully(out)
        return out
    }

    private fun writeFloatArray(dos: DataOutputStream, arr: FloatArray, count: Int) {
        val len = min(count, arr.size)
        dos.writeInt(len)
        if (len <= 0) return
        val scratch = ByteArray(min(len, IO_CHUNK_FLOATS) * 4)
        val bb = ByteBuffer.wrap(scratch).order(ByteOrder.LITTLE_ENDIAN)
        var off = 0
        while (off < len) {
            val n = min(IO_CHUNK_FLOATS, len - off)
            bb.clear()
            bb.asFloatBuffer().put(arr, off, n)
            dos.write(scratch, 0, n * 4)
            off += n
        }
    }

    private fun readFloatArray(dis: DataInputStream, expectedLen: Int = -1): FloatArray {
        val len = dis.readInt()
        if (len < 0 || (expectedLen >= 0 && len != expectedLen)) {
            throw IOException("Unexpected float array length $len (expected $expectedLen)")
        }
        val out = FloatArray(len)
        if (len == 0) return out
        val scratch = ByteArray(min(len, IO_CHUNK_FLOATS) * 4)
        val bb = ByteBuffer.wrap(scratch).order(ByteOrder.LITTLE_ENDIAN)
        var off = 0
        while (off < len) {
            val n = min(IO_CHUNK_FLOATS, len - off)
            dis.readFully(scratch, 0, n * 4)
            bb.clear()
            bb.asFloatBuffer().get(out, off, n)
            off += n
        }
        return out
    }

    private fun writeIntArray(dos: DataOutputStream, arr: IntArray, count: Int) {
        val len = min(count, arr.size)
        dos.writeInt(len)
        if (len <= 0) return
        val scratch = ByteArray(min(len, IO_CHUNK_INTS) * 4)
        val bb = ByteBuffer.wrap(scratch).order(ByteOrder.LITTLE_ENDIAN)
        var off = 0
        while (off < len) {
            val n = min(IO_CHUNK_INTS, len - off)
            bb.clear()
            bb.asIntBuffer().put(arr, off, n)
            dos.write(scratch, 0, n * 4)
            off += n
        }
    }

    private fun readIntArray(dis: DataInputStream, expectedLen: Int = -1): IntArray {
        val len = dis.readInt()
        if (len < 0 || (expectedLen >= 0 && len != expectedLen)) {
            throw IOException("Unexpected int array length $len (expected $expectedLen)")
        }
        val out = IntArray(len)
        if (len == 0) return out
        val scratch = ByteArray(min(len, IO_CHUNK_INTS) * 4)
        val bb = ByteBuffer.wrap(scratch).order(ByteOrder.LITTLE_ENDIAN)
        var off = 0
        while (off < len) {
            val n = min(IO_CHUNK_INTS, len - off)
            dis.readFully(scratch, 0, n * 4)
            bb.clear()
            bb.asIntBuffer().get(out, off, n)
            off += n
        }
        return out
    }
}
