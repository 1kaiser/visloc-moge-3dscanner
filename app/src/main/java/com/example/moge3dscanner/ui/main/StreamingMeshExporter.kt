package com.example.moge3dscanner.ui.main

import android.content.ContentValues
import android.content.Context
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import com.example.moge3dscanner.geometry.OutOfCoreFusion
import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.min

/**
 * Out-of-core streaming binary exporter that writes unlit GLB (`KHR_materials_unlit`) and
 * binary little-endian radiometric PLY (`temperature_c`) directly to disk files while holding
 * only a single view chunk in RAM at a time. Output bytes are bit-exact with
 * [ThermalGeometryEngine.exportMeshToGlb] and [ThermalGeometryEngine.exportRadiometricPly].
 */
object StreamingMeshExporter {

    private const val TAG = "StreamingMeshExporter"
    private const val IO_BUF_BYTES = 65536
    private const val STREAM_FLOATS = 16384
    private const val STREAM_INTS = 16384
    private const val STREAM_COLOR_VERTS = 8192 // 8192 * 8 B = 64 KB
    private const val PLY_VERTS_PER_FLUSH = 3400 // 3400 * 19 B = 64,600 B

    enum class GlbColorKind {
        RGB,
        FUSED,
        THERMAL_ONLY,
    }

    data class GlbStreamStats(
        val vertexCount: Int,
        val triangleCount: Int,
        val byteLength: Long,
    )

    fun streamMeshChunksToGlbFile(
        outFile: File,
        chunkCount: Int,
        loadChunk: (Int) -> OutOfCoreFusion.StreamedViewMeshChunk,
        loadBlendedTemp: (Int) -> FloatArray?,
        colorKind: GlbColorKind,
        tLo: Double,
        tHi: Double,
        nodeName: String,
        generator: String = "visloc-moge-loopvim-android-v3",
        latitude: Double? = null,
        longitude: Double? = null,
    ): GlbStreamStats {
        var totalVerts = 0
        var totalIndices = 0
        var allHaveNormals = chunkCount > 0
        val minB = floatArrayOf(Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY)
        val maxB = floatArrayOf(Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY)

        if (colorKind == GlbColorKind.THERMAL_ONLY) {
            var thVertOffset = 0
            for (v in 0 until chunkCount) {
                val chunk = loadChunk(v)
                val tempC = loadBlendedTemp(v) ?: chunk.ownTempC
                val thColors = ThermalGeometryEngine.applyIronbowWhiteBg(tempC, tLo, tHi)
                val sub = OutOfCoreFusion.extractThermalChunkSubmesh(
                    positions = chunk.positions,
                    normals = chunk.normals,
                    colorsThermalU8 = thColors,
                    globalIndices = chunk.indices,
                    viewVertOffset = chunk.vertOffset,
                    tempC = tempC,
                    thVertOffset = thVertOffset,
                )
                val vc = sub.positions.size / 3
                totalVerts += vc
                totalIndices += sub.indices.size
                thVertOffset += vc
                if (sub.normals.size != sub.positions.size) allHaveNormals = false
                updateBounds(sub.positions, vc, minB, maxB)
            }
        } else {
            for (v in 0 until chunkCount) {
                val chunk = loadChunk(v)
                val vc = chunk.positions.size / 3
                totalVerts += vc
                totalIndices += chunk.indices.size
                if (chunk.normals.size != chunk.positions.size) allHaveNormals = false
                updateBounds(chunk.positions, vc, minB, maxB)
            }
        }

        if (totalVerts == 0) {
            minB.fill(0f)
            maxB.fill(0f)
        }
        val hasNormals = allHaveNormals && totalVerts > 0

        val prefixBytes = ThermalGeometryEngine.buildGlbPrefixBytes(
            vCount = totalVerts,
            idxCount = totalIndices,
            hasNormals = hasNormals,
            minB = minB,
            maxB = maxB,
            nodeName = nodeName,
            generator = generator,
            latitude = latitude,
            longitude = longitude,
        )

        val scratch = ByteArray(IO_BUF_BYTES)
        val bb = ByteBuffer.wrap(scratch).order(ByteOrder.LITTLE_ENDIAN)

        outFile.parentFile?.mkdirs()
        val tmpFile = File(outFile.parentFile, ".${outFile.name}.tmp.${Thread.currentThread().id}")
        try {
            BufferedOutputStream(FileOutputStream(tmpFile), IO_BUF_BYTES).use { bos ->
                bos.write(prefixBytes)

                // Pass 1: POSITION (f32 x 3)
                forEachActiveGeometry(
                    chunkCount = chunkCount,
                    colorKind = colorKind,
                    tLo = tLo,
                    tHi = tHi,
                    loadChunk = loadChunk,
                    loadBlendedTemp = loadBlendedTemp,
                ) { positions, _, _, _ ->
                    writeFloatArrayLe(bos, bb, scratch, positions)
                }
                writePad4(bos, totalVerts * 3 * 4)

                // Pass 2: COLOR_0 (linear u16 x 4)
                forEachActiveGeometry(
                    chunkCount = chunkCount,
                    colorKind = colorKind,
                    tLo = tLo,
                    tHi = tHi,
                    loadChunk = loadChunk,
                    loadBlendedTemp = loadBlendedTemp,
                ) { positions, _, colorsU8, _ ->
                    writeLinearColorsU16Le(bos, bb, scratch, colorsU8, positions.size / 3)
                }
                writePad4(bos, totalVerts * 4 * 2)

                // Pass 3: NORMAL (f32 x 3)
                if (hasNormals) {
                    forEachActiveGeometry(
                        chunkCount = chunkCount,
                        colorKind = colorKind,
                        tLo = tLo,
                        tHi = tHi,
                        loadChunk = loadChunk,
                        loadBlendedTemp = loadBlendedTemp,
                    ) { _, normals, _, _ ->
                        writeFloatArrayLe(bos, bb, scratch, normals)
                    }
                    writePad4(bos, totalVerts * 3 * 4)
                }

                // Pass 4: INDICES (u32)
                forEachActiveGeometry(
                    chunkCount = chunkCount,
                    colorKind = colorKind,
                    tLo = tLo,
                    tHi = tHi,
                    loadChunk = loadChunk,
                    loadBlendedTemp = loadBlendedTemp,
                ) { _, _, _, indices ->
                    writeIntArrayLe(bos, bb, scratch, indices)
                }
                writePad4(bos, totalIndices * 4)

                bos.flush()
            }

            if (!tmpFile.renameTo(outFile)) {
                tmpFile.copyTo(outFile, overwrite = true)
                tmpFile.delete()
            }
        } catch (t: Throwable) {
            runCatching { tmpFile.delete() }
            throw t
        }

        return GlbStreamStats(
            vertexCount = totalVerts,
            triangleCount = totalIndices / 3,
            byteLength = outFile.length(),
        )
    }

    fun streamMeshChunksToRadiometricPlyFile(
        outFile: File,
        chunkCount: Int,
        loadChunk: (Int) -> OutOfCoreFusion.StreamedViewMeshChunk,
        loadBlendedTemp: (Int) -> FloatArray,
        tLo: Double,
        tHi: Double,
        latitude: Double? = null,
        longitude: Double? = null,
    ): Long {
        var totalVerts = 0
        for (v in 0 until chunkCount) {
            val chunk = loadChunk(v)
            totalVerts += chunk.positions.size / 3
        }

        val headerBytes = ThermalGeometryEngine.buildRadiometricPlyHeaderBytes(
            vertexCount = totalVerts,
            latitude = latitude,
            longitude = longitude,
        )

        val scratch = ByteArray(IO_BUF_BYTES)
        val bb = ByteBuffer.wrap(scratch).order(ByteOrder.LITTLE_ENDIAN)

        outFile.parentFile?.mkdirs()
        val tmpFile = File(outFile.parentFile, ".${outFile.name}.tmp.${Thread.currentThread().id}")
        try {
            BufferedOutputStream(FileOutputStream(tmpFile), IO_BUF_BYTES).use { bos ->
                bos.write(headerBytes)

                for (v in 0 until chunkCount) {
                    val chunk = loadChunk(v)
                    val tempC = loadBlendedTemp(v)
                    val colorsTh = ThermalGeometryEngine.applyIronbowWhiteBg(tempC, tLo, tHi)
                    val vc = chunk.positions.size / 3
                    var i = 0
                    while (i < vc) {
                        val batch = min(PLY_VERTS_PER_FLUSH, vc - i)
                        bb.clear()
                        for (k in 0 until batch) {
                            val idx = i + k
                            bb.putFloat(chunk.positions[3 * idx])
                            bb.putFloat(chunk.positions[3 * idx + 1])
                            bb.putFloat(chunk.positions[3 * idx + 2])
                            bb.put(colorsTh[3 * idx])
                            bb.put(colorsTh[3 * idx + 1])
                            bb.put(colorsTh[3 * idx + 2])
                            val t = if (idx < tempC.size && tempC[idx].isFinite()) tempC[idx] else Float.NaN
                            bb.putFloat(t)
                        }
                        bos.write(scratch, 0, batch * 19)
                        i += batch
                    }
                }
                bos.flush()
            }

            if (!tmpFile.renameTo(outFile)) {
                tmpFile.copyTo(outFile, overwrite = true)
                tmpFile.delete()
            }
        } catch (t: Throwable) {
            runCatching { tmpFile.delete() }
            throw t
        }

        return outFile.length()
    }

    fun copyFileToDownloads(
        context: Context,
        sourceFile: File,
        displayName: String,
        mimeType: String,
    ): Boolean {
        if (!sourceFile.exists() || !sourceFile.isFile) return false
        val buf = ByteArray(IO_BUF_BYTES)
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val resolver = context.contentResolver
            val contentValues = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, displayName)
                put(MediaStore.MediaColumns.MIME_TYPE, mimeType)
                put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues)
                ?: return false
            try {
                val out = resolver.openOutputStream(uri)
                if (out == null) {
                    resolver.delete(uri, null, null)
                    return false
                }
                out.use { dst ->
                    FileInputStream(sourceFile).use { src ->
                        while (true) {
                            val n = src.read(buf)
                            if (n <= 0) break
                            dst.write(buf, 0, n)
                        }
                    }
                }
                resolver.update(
                    uri,
                    ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) },
                    null,
                    null,
                )
                true
            } catch (e: Exception) {
                Log.e(TAG, "Failed to copy $displayName to Downloads", e)
                runCatching { resolver.delete(uri, null, null) }
                false
            }
        } else {
            try {
                @Suppress("DEPRECATION")
                val downloadsDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
                downloadsDir.mkdirs()
                val dest = File(downloadsDir, displayName)
                FileOutputStream(dest).use { dst ->
                    FileInputStream(sourceFile).use { src ->
                        while (true) {
                            val n = src.read(buf)
                            if (n <= 0) break
                            dst.write(buf, 0, n)
                        }
                    }
                }
                true
            } catch (e: Exception) {
                Log.e(TAG, "Failed to copy legacy $displayName to Downloads", e)
                false
            }
        }
    }

    private inline fun forEachActiveGeometry(
        chunkCount: Int,
        colorKind: GlbColorKind,
        tLo: Double,
        tHi: Double,
        loadChunk: (Int) -> OutOfCoreFusion.StreamedViewMeshChunk,
        loadBlendedTemp: (Int) -> FloatArray?,
        block: (positions: FloatArray, normals: FloatArray, colorsU8: ByteArray, indices: IntArray) -> Unit,
    ) {
        var thVertOffset = 0
        for (v in 0 until chunkCount) {
            val chunk = loadChunk(v)
            when (colorKind) {
                GlbColorKind.RGB -> {
                    block(chunk.positions, chunk.normals, chunk.colorsRgbU8, chunk.indices)
                }
                GlbColorKind.FUSED -> {
                    val tempC = loadBlendedTemp(v) ?: chunk.ownTempC
                    val thColors = ThermalGeometryEngine.applyIronbowWhiteBg(tempC, tLo, tHi)
                    val fusedColors = ByteArray(chunk.colorsRgbU8.size)
                    val vc = chunk.positions.size / 3
                    for (i in 0 until vc) {
                        if (i < tempC.size && tempC[i].isFinite()) {
                            fusedColors[3 * i] = thColors[3 * i]
                            fusedColors[3 * i + 1] = thColors[3 * i + 1]
                            fusedColors[3 * i + 2] = thColors[3 * i + 2]
                        } else {
                            fusedColors[3 * i] = chunk.colorsRgbU8[3 * i]
                            fusedColors[3 * i + 1] = chunk.colorsRgbU8[3 * i + 1]
                            fusedColors[3 * i + 2] = chunk.colorsRgbU8[3 * i + 2]
                        }
                    }
                    block(chunk.positions, chunk.normals, fusedColors, chunk.indices)
                }
                GlbColorKind.THERMAL_ONLY -> {
                    val tempC = loadBlendedTemp(v) ?: chunk.ownTempC
                    val thColors = ThermalGeometryEngine.applyIronbowWhiteBg(tempC, tLo, tHi)
                    val sub = OutOfCoreFusion.extractThermalChunkSubmesh(
                        positions = chunk.positions,
                        normals = chunk.normals,
                        colorsThermalU8 = thColors,
                        globalIndices = chunk.indices,
                        viewVertOffset = chunk.vertOffset,
                        tempC = tempC,
                        thVertOffset = thVertOffset,
                    )
                    thVertOffset += sub.positions.size / 3
                    block(sub.positions, sub.normals, sub.colorsU8, sub.indices)
                }
            }
        }
    }

    private fun updateBounds(positions: FloatArray, vc: Int, minB: FloatArray, maxB: FloatArray) {
        for (i in 0 until vc) {
            for (d in 0 until 3) {
                val p = positions[3 * i + d]
                if (p < minB[d]) minB[d] = p
                if (p > maxB[d]) maxB[d] = p
            }
        }
    }

    private fun writeFloatArrayLe(
        bos: BufferedOutputStream,
        bb: ByteBuffer,
        scratch: ByteArray,
        arr: FloatArray,
    ) {
        var off = 0
        while (off < arr.size) {
            val n = min(STREAM_FLOATS, arr.size - off)
            bb.clear()
            bb.asFloatBuffer().put(arr, off, n)
            bos.write(scratch, 0, n * 4)
            off += n
        }
    }

    private fun writeIntArrayLe(
        bos: BufferedOutputStream,
        bb: ByteBuffer,
        scratch: ByteArray,
        arr: IntArray,
    ) {
        var off = 0
        while (off < arr.size) {
            val n = min(STREAM_INTS, arr.size - off)
            bb.clear()
            bb.asIntBuffer().put(arr, off, n)
            bos.write(scratch, 0, n * 4)
            off += n
        }
    }

    private fun writeLinearColorsU16Le(
        bos: BufferedOutputStream,
        bb: ByteBuffer,
        scratch: ByteArray,
        colorsU8: ByteArray,
        vCount: Int,
    ) {
        var i = 0
        while (i < vCount) {
            val batch = min(STREAM_COLOR_VERTS, vCount - i)
            bb.clear()
            val sb = bb.asShortBuffer()
            for (k in 0 until batch) {
                val idx = i + k
                sb.put(ThermalGeometryEngine.srgbU8ToLinearU16(colorsU8[3 * idx]))
                sb.put(ThermalGeometryEngine.srgbU8ToLinearU16(colorsU8[3 * idx + 1]))
                sb.put(ThermalGeometryEngine.srgbU8ToLinearU16(colorsU8[3 * idx + 2]))
                sb.put(65535.toShort())
            }
            bos.write(scratch, 0, batch * 8)
            i += batch
        }
    }

    private fun writePad4(bos: BufferedOutputStream, byteLen: Int) {
        val rem = byteLen and 3
        if (rem != 0) {
            val pad = 4 - rem
            for (p in 0 until pad) bos.write(0)
        }
    }
}
