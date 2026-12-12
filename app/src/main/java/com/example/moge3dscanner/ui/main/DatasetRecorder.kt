package com.example.moge3dscanner.ui.main

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.OutputStream
import java.util.Locale
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantLock
import java.util.zip.CRC32
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.concurrent.withLock
import kotlin.math.abs

enum class DatasetCaptureRate(
    val label: String,
    val targetFps: Int,
    val minIntervalMs: Long,
) {
    FPS_15("15 FPS", 15, 66L),
    FPS_5("5 FPS", 5, 200L),
    MANUAL("1-Shot", 0, 0L);

    fun next(): DatasetCaptureRate = entries[(ordinal + 1) % entries.size]
}

data class DatasetRecorderStats(
    val isRecording: Boolean = false,
    val datasetName: String = "",
    val framesSaved: Int = 0,
    val rawThermalSaved: Int = 0,
    val droppedFrames: Int = 0,
    val actualFps: Float = 0f,
    val elapsedSec: Float = 0f,
    val rate: DatasetCaptureRate = DatasetCaptureRate.FPS_15,
)

/**
 * Non-blocking asynchronous dataset recorder for synchronized RGB + HT-203U raw thermal +
 * VI-SLAM `.mat` sequences. Uses a bounded [ArrayBlockingQueue] backed by a 2-thread writer
 * pool so CameraX [androidx.camera.core.ImageAnalysis] never stalls at 15 FPS.
 */
class DatasetRecorder(private val context: Context) {

    private data class QueuedFrame(
        val sessionDir: File,
        val frameIdx: Int,
        val rgbTimestampMs: Long,
        val thermalTimestampMs: Long?,
        val rgbBitmap: Bitmap,
        val rawU16: ShortArray?,
        val rotRel3x3: FloatArray,
        val minC: Float,
        val centerC: Float,
        val maxC: Float,
    )

    private val queue = ArrayBlockingQueue<QueuedFrame>(QUEUE_CAPACITY)
    private val executor: ExecutorService = Executors.newFixedThreadPool(WRITER_THREADS) { runnable ->
        Thread(runnable, "DatasetRecorder-Writer").apply { isDaemon = true }
    }

    private val recording = AtomicBoolean(false)
    private val workersStarted = AtomicBoolean(false)
    private val isShutdown = AtomicBoolean(false)

    private val frameIndex = AtomicInteger(0)
    private val framesSaved = AtomicInteger(0)
    private val rawThermalSaved = AtomicInteger(0)
    private val droppedFrames = AtomicInteger(0)
    private val inFlight = AtomicInteger(0)

    private val lastAcceptedMs = AtomicLong(-1L)
    private val sessionStartMs = AtomicLong(0L)
    private val sessionStopMs = AtomicLong(0L)

    private val drainLock = ReentrantLock()
    private val drainedCondition = drainLock.newCondition()
    private val fileMetaLock = Any()

    @Volatile private var activeSessionDir: File? = null
    @Volatile private var activeDatasetName: String = ""
    @Volatile private var activeRate: DatasetCaptureRate = DatasetCaptureRate.FPS_15
    @Volatile private var activeWidth: Int = 480
    @Volatile private var activeHeight: Int = 640

    fun isRecording(): Boolean = recording.get()

    fun getStats(): DatasetRecorderStats {
        val isRec = recording.get()
        val startMs = sessionStartMs.get()
        val saved = framesSaved.get()
        val elapsedMs = when {
            startMs <= 0L -> 0L
            isRec -> (System.currentTimeMillis() - startMs).coerceAtLeast(0L)
            else -> {
                val stopMs = sessionStopMs.get()
                if (stopMs > startMs) stopMs - startMs else 0L
            }
        }
        val elapsedSec = elapsedMs / 1000f
        val actualFps = if (elapsedSec > 0.05f && saved > 0) saved / elapsedSec else 0f
        return DatasetRecorderStats(
            isRecording = isRec,
            datasetName = activeDatasetName,
            framesSaved = saved,
            rawThermalSaved = rawThermalSaved.get(),
            droppedFrames = droppedFrames.get(),
            actualFps = actualFps,
            elapsedSec = elapsedSec,
            rate = activeRate,
        )
    }

    fun startSession(
        rate: DatasetCaptureRate,
        quadCalibration: ThermalCalibration,
        radioSettings: RadiometricAlignmentSettings,
        width: Int = 480,
        height: Int = 640,
    ): File {
        if (isShutdown.get()) {
            throw IllegalStateException("DatasetRecorder has been shut down")
        }
        if (recording.get()) {
            stopSession()
        }

        ensureWorkersStarted()

        val nowMs = System.currentTimeMillis()
        val baseDir = context.getExternalFilesDir("datasets") ?: File(context.filesDir, "datasets")
        val dir = File(baseDir, "dataset_$nowMs").apply { mkdirs() }

        File(dir, "frames.csv").writeText("$FRAMES_CSV_HEADER\n")
        File(dir, "calibration.json").writeText(quadCalibration.toJson())
        File(dir, "radiometric_calibration.json").writeText(radioSettings.toJson())
        File(dir, "rotation.txt").writeText(String.format(Locale.US, "%f\n", 0f))
        writeStateFile(dir, 0, width, height)

        drainLock.withLock {
            frameIndex.set(0)
            framesSaved.set(0)
            rawThermalSaved.set(0)
            droppedFrames.set(0)
            lastAcceptedMs.set(-1L)
            sessionStartMs.set(nowMs)
            sessionStopMs.set(0L)
            activeSessionDir = dir
            activeDatasetName = dir.name
            activeRate = rate
            activeWidth = width
            activeHeight = height
            recording.set(true)
        }

        Log.i(TAG, "Started dataset session ${dir.name} at ${rate.label}")
        return dir
    }

    fun offerFrame(
        rgbBitmap: Bitmap,
        thermalSnapshot: ThermalFrameSnapshot?,
        rotRel3x3: FloatArray,
        minC: Float,
        centerC: Float,
        maxC: Float,
        forceAccept: Boolean = false,
    ): Boolean {
        if (!recording.get()) return false
        val dir = activeSessionDir ?: return false
        val nowMs = System.currentTimeMillis()
        val rate = activeRate
        if (!forceAccept && !shouldAcceptFrame(nowMs, lastAcceptedMs.get(), rate.minIntervalMs)) {
            return false
        }

        val bitmapCopy = rgbBitmap.copy(Bitmap.Config.ARGB_8888, false) ?: return false
        val rawCopy = thermalSnapshot?.rawU16?.copyOf()
        val rotCopy = normalizeRot3x3(rotRel3x3)

        drainLock.withLock {
            if (!recording.get() || activeSessionDir !== dir) {
                bitmapCopy.recycle()
                return false
            }
            val idx = frameIndex.get()
            val item = QueuedFrame(
                sessionDir = dir,
                frameIdx = idx,
                rgbTimestampMs = nowMs,
                thermalTimestampMs = thermalSnapshot?.timestampMs,
                rgbBitmap = bitmapCopy,
                rawU16 = rawCopy,
                rotRel3x3 = rotCopy,
                minC = minC,
                centerC = centerC,
                maxC = maxC,
            )
            if (!queue.offer(item)) {
                droppedFrames.incrementAndGet()
                bitmapCopy.recycle()
                return false
            }
            frameIndex.incrementAndGet()
            inFlight.incrementAndGet()
            lastAcceptedMs.set(nowMs)
        }
        return true
    }

    fun stopSession(): File? {
        val dir: File
        val startMs: Long
        val rate: DatasetCaptureRate
        drainLock.withLock {
            if (!recording.compareAndSet(true, false)) {
                return null
            }
            dir = activeSessionDir ?: return null
            startMs = sessionStartMs.get()
            rate = activeRate
        }

        val deadlineNs = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(STOP_DRAIN_TIMEOUT_MS)
        drainLock.withLock {
            while (queue.isNotEmpty() || inFlight.get() > 0) {
                val remainingNs = deadlineNs - System.nanoTime()
                if (remainingNs <= 0L) {
                    Log.w(
                        TAG,
                        "Timed out draining dataset queue (${queue.size} queued, ${inFlight.get()} in-flight)",
                    )
                    break
                }
                try {
                    drainedCondition.await(remainingNs, TimeUnit.NANOSECONDS)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    break
                }
            }
        }

        val stopMs = System.currentTimeMillis()
        sessionStopMs.set(stopMs)
        writeManifest(dir, rate, startMs, stopMs)
        activeSessionDir = null
        Log.i(
            TAG,
            "Stopped dataset session ${dir.name}: ${framesSaved.get()} RGB, ${rawThermalSaved.get()} RAW, ${droppedFrames.get()} dropped",
        )
        return dir
    }

    fun shutdown() {
        stopSession()
        if (isShutdown.compareAndSet(false, true)) {
            executor.shutdown()
            try {
                if (!executor.awaitTermination(1500L, TimeUnit.MILLISECONDS)) {
                    executor.shutdownNow()
                }
            } catch (_: InterruptedException) {
                executor.shutdownNow()
                Thread.currentThread().interrupt()
            }
        }
    }

    private fun ensureWorkersStarted() {
        if (workersStarted.compareAndSet(false, true)) {
            repeat(WRITER_THREADS) {
                executor.execute(::workerLoop)
            }
        }
    }

    private fun workerLoop() {
        while (!isShutdown.get() || queue.isNotEmpty()) {
            val item = try {
                queue.poll(200L, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                if (isShutdown.get() && queue.isEmpty()) break
                continue
            } ?: continue

            try {
                writeFrame(item)
            } catch (t: Throwable) {
                Log.e(TAG, "Failed to write frame ${item.frameIdx}", t)
            } finally {
                runCatching {
                    if (!item.rgbBitmap.isRecycled) item.rgbBitmap.recycle()
                }
                drainLock.withLock {
                    if (inFlight.decrementAndGet() <= 0 && queue.isEmpty()) {
                        drainedCondition.signalAll()
                    }
                }
            }
        }
    }

    private fun writeFrame(item: QueuedFrame) {
        val prefix = String.format(Locale.US, "%08d", item.frameIdx)
        val rgbFileName = "$prefix.jpg"
        FileOutputStream(File(item.sessionDir, rgbFileName)).use { out ->
            item.rgbBitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out)
        }

        var thermalRawFileName: String? = null
        val rawU16 = item.rawU16
        if (rawU16 != null && rawU16.isNotEmpty()) {
            val normalizedRaw = if (rawU16.size > ThermalGeometryEngine.RAW_PIXELS) {
                rawU16.copyOf(ThermalGeometryEngine.RAW_PIXELS)
            } else {
                rawU16
            }
            thermalRawFileName = "${prefix}_thermal.raw"
            File(item.sessionDir, thermalRawFileName).writeBytes(serializeRawShortsLe(normalizedRaw))
            rawThermalSaved.incrementAndGet()
        }

        writeMatFile(File(item.sessionDir, "$prefix.mat"), item.rotRel3x3)

        val csvRow = formatCsvRow(
            frameIdx = item.frameIdx,
            rgbTimestampMs = item.rgbTimestampMs,
            thermalTimestampMs = item.thermalTimestampMs,
            rgbFile = rgbFileName,
            thermalRawFile = thermalRawFileName,
            minC = item.minC,
            centerC = item.centerC,
            maxC = item.maxC,
        )
        synchronized(fileMetaLock) {
            FileOutputStream(File(item.sessionDir, "frames.csv"), true).bufferedWriter().use { bw ->
                bw.write(csvRow)
                bw.newLine()
            }
            val totalSaved = framesSaved.incrementAndGet()
            writeStateFile(item.sessionDir, totalSaved, item.rgbBitmap.width, item.rgbBitmap.height)
        }
    }

    private fun writeMatFile(matFile: File, r: FloatArray) {
        matFile.printWriter().use { pw ->
            // Matrix 1 (COLOR_CAMERA)
            pw.printf(Locale.US, "%f %f %f 0.000000\n", r[0], -r[1], -r[2])
            pw.printf(Locale.US, "%f %f %f 0.000000\n", r[3], -r[4], -r[5])
            pw.printf(Locale.US, "%f %f %f 0.000000\n", r[6], -r[7], -r[8])
            pw.printf(Locale.US, "0.000000 0.000000 0.000000 1.000000\n")

            // Matrix 2 (OPENGL_CAMERA)
            pw.printf(Locale.US, "%f %f %f 0.000000\n", r[0], -r[1], -r[2])
            pw.printf(Locale.US, "%f %f %f 0.000000\n", r[3], -r[4], -r[5])
            pw.printf(Locale.US, "%f %f %f 0.000000\n", r[6], -r[7], -r[8])
            pw.printf(Locale.US, "0.000000 0.000000 0.000000 1.000000\n")

            // Matrix 3 (SCREEN_CAMERA)
            pw.printf(Locale.US, "%f %f %f 0.000000\n", r[0], r[3], r[6])
            pw.printf(Locale.US, "%f %f %f 0.000000\n", -r[1], -r[4], -r[7])
            pw.printf(Locale.US, "%f %f %f 0.000000\n", -r[2], -r[5], -r[8])
            pw.printf(Locale.US, "0.000000 0.000000 0.000000 1.000000\n")
        }
    }

    private fun writeStateFile(datasetDir: File, count: Int, width: Int, height: Int) {
        try {
            File(datasetDir, "state.txt").printWriter().use { pw ->
                pw.printf(Locale.US, "%d %d %d 259.000000 259.000000 500.000000 500.000000\n", count, width, height)
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to write state.txt", e)
        }
    }

    private fun writeManifest(
        dir: File,
        rate: DatasetCaptureRate,
        startMs: Long,
        stopMs: Long,
    ) {
        try {
            val saved = framesSaved.get()
            val elapsedSec = ((stopMs - startMs).coerceAtLeast(0L)) / 1000f
            val actualFps = if (elapsedSec > 0.05f && saved > 0) saved / elapsedSec else 0f
            val manifest = JSONObject().apply {
                put("dataset_name", dir.name)
                put("capture_rate", rate.name)
                put("capture_rate_label", rate.label)
                put("target_fps", rate.targetFps)
                put("started_at_ms", startMs)
                put("stopped_at_ms", stopMs)
                put("elapsed_sec", elapsedSec.toDouble())
                put("frames_saved", saved)
                put("raw_thermal_saved", rawThermalSaved.get())
                put("dropped_frames", droppedFrames.get())
                put("actual_fps", actualFps.toDouble())
                put("rgb_width", activeWidth)
                put("rgb_height", activeHeight)
                put("thermal_raw_width", ThermalGeometryEngine.RAW_W)
                put("thermal_raw_height", ThermalGeometryEngine.RAW_H)
                put("thermal_raw_bytes", ThermalGeometryEngine.RAW_BYTES)
                put(
                    "files",
                    JSONObject().apply {
                        put("frames_csv", "frames.csv")
                        put("calibration", "calibration.json")
                        put("radiometric_calibration", "radiometric_calibration.json")
                        put("rotation", "rotation.txt")
                        put("state", "state.txt")
                    },
                )
            }
            File(dir, "dataset_manifest.json").writeText(manifest.toString(2))
        } catch (e: Exception) {
            Log.e(TAG, "Failed to write dataset_manifest.json", e)
        }
    }

    private fun normalizeRot3x3(rotRel3x3: FloatArray): FloatArray {
        if (rotRel3x3.size >= 9) return rotRel3x3.copyOf(9)
        return FloatArray(9).apply {
            this[0] = 1f; this[4] = 1f; this[8] = 1f
            System.arraycopy(rotRel3x3, 0, this, 0, rotRel3x3.size)
        }
    }

    companion object {
        private const val TAG = "DatasetRecorder"
        private const val QUEUE_CAPACITY = 12
        private const val WRITER_THREADS = 2
        private const val JPEG_QUALITY = 85
        private const val STOP_DRAIN_TIMEOUT_MS = 3000L
        private const val IO_BUFFER_BYTES = 64 * 1024

        const val FRAMES_CSV_HEADER =
            "frame_idx,rgb_timestamp_ms,thermal_timestamp_ms,sync_skew_ms,rgb_file,thermal_raw_file,thermal_min_c,thermal_center_c,thermal_max_c"

        fun shouldAcceptFrame(
            nowMs: Long,
            lastAcceptedMs: Long,
            minIntervalMs: Long,
        ): Boolean {
            if (minIntervalMs <= 0L) return true
            if (lastAcceptedMs < 0L) return true
            return (nowMs - lastAcceptedMs) >= minIntervalMs
        }

        fun serializeRawShortsLe(raw: ShortArray): ByteArray {
            val out = ByteArray(raw.size * 2)
            for (i in raw.indices) {
                val v = raw[i].toInt() and 0xFFFF
                out[i shl 1] = (v and 0xFF).toByte()
                out[(i shl 1) + 1] = ((v ushr 8) and 0xFF).toByte()
            }
            return out
        }

        fun formatCsvRow(
            frameIdx: Int,
            rgbTimestampMs: Long,
            thermalTimestampMs: Long?,
            rgbFile: String,
            thermalRawFile: String?,
            minC: Float,
            centerC: Float,
            maxC: Float,
        ): String {
            val thTs = thermalTimestampMs ?: -1L
            val skew = if (thermalTimestampMs != null) abs(rgbTimestampMs - thermalTimestampMs) else -1L
            val rawCol = thermalRawFile ?: ""
            val minStr = if (minC.isFinite()) String.format(Locale.US, "%.2f", minC) else ""
            val centerStr = if (centerC.isFinite()) String.format(Locale.US, "%.2f", centerC) else ""
            val maxStr = if (maxC.isFinite()) String.format(Locale.US, "%.2f", maxC) else ""
            return "$frameIdx,$rgbTimestampMs,$thTs,$skew,$rgbFile,$rawCol,$minStr,$centerStr,$maxStr"
        }

        fun writeStoredZipToStream(rawOut: OutputStream, datasetDir: File): Int {
            val files = collectExportFiles(datasetDir)
            if (files.isEmpty()) return 0
            val buf = ByteArray(IO_BUFFER_BYTES)
            writeStoredZipStream(rawOut, datasetDir, files, buf)
            return files.size
        }

        fun writeStoredZipToFile(datasetDir: File, destZipFile: File): Int {
            destZipFile.parentFile?.mkdirs()
            FileOutputStream(destZipFile).use { fos ->
                return writeStoredZipToStream(fos, datasetDir)
            }
        }

        fun exportDatasetZipToDownloads(context: Context, datasetDir: File): String? {
            val files = collectExportFiles(datasetDir)
            if (files.isEmpty()) return null

            val zipName = "${datasetDir.name}.zip"
            val buf = ByteArray(IO_BUFFER_BYTES)

            return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val resolver = context.contentResolver
                val contentValues = ContentValues().apply {
                    put(MediaStore.MediaColumns.DISPLAY_NAME, zipName)
                    put(MediaStore.MediaColumns.MIME_TYPE, "application/zip")
                    put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                    put(MediaStore.MediaColumns.IS_PENDING, 1)
                }
                val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues)
                    ?: return null
                try {
                    val outStream = resolver.openOutputStream(uri)
                    if (outStream == null) {
                        resolver.delete(uri, null, null)
                        return null
                    }
                    outStream.use { rawOut ->
                        writeStoredZipStream(rawOut, datasetDir, files, buf)
                    }
                    val doneValues = ContentValues().apply {
                        put(MediaStore.MediaColumns.IS_PENDING, 0)
                    }
                    resolver.update(uri, doneValues, null, null)
                    val resolvedName = resolver.query(
                        uri,
                        arrayOf(MediaStore.MediaColumns.DISPLAY_NAME),
                        null,
                        null,
                        null,
                    )?.use { cursor ->
                        if (cursor.moveToFirst()) cursor.getString(0) else null
                    }
                    resolvedName ?: zipName
                } catch (e: Exception) {
                    Log.e(TAG, "Failed to export dataset ZIP for ${datasetDir.name}", e)
                    runCatching { resolver.delete(uri, null, null) }
                    null
                }
            } else {
                try {
                    @Suppress("DEPRECATION")
                    val downloadsDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
                    downloadsDir.mkdirs()
                    val destFile = File(downloadsDir, zipName)
                    FileOutputStream(destFile).use { rawOut ->
                        writeStoredZipStream(rawOut, datasetDir, files, buf)
                    }
                    destFile.name
                } catch (e: Exception) {
                    Log.e(TAG, "Failed to export legacy dataset ZIP for ${datasetDir.name}", e)
                    null
                }
            }
        }

        private fun collectExportFiles(datasetDir: File): List<File> {
            if (!datasetDir.exists() || !datasetDir.isDirectory) return emptyList()
            val workPrefix = "${DiskWorkCache.WORK_CACHE_DIR_NAME}/"
            return datasetDir.walkTopDown()
                .onEnter { dir ->
                    dir == datasetDir ||
                        dir.relativeTo(datasetDir).invariantSeparatorsPath != DiskWorkCache.WORK_CACHE_DIR_NAME
                }
                .filter { file ->
                    if (!file.isFile) return@filter false
                    val rel = file.relativeTo(datasetDir).invariantSeparatorsPath
                    rel != DiskWorkCache.WORK_CACHE_DIR_NAME && !rel.startsWith(workPrefix)
                }
                .sortedBy { it.relativeTo(datasetDir).invariantSeparatorsPath }
                .toList()
        }

        private fun writeStoredZipStream(
            rawOut: java.io.OutputStream,
            datasetDir: File,
            files: List<File>,
            buf: ByteArray,
        ) {
            ZipOutputStream(BufferedOutputStream(rawOut)).use { zos ->
                for (file in files) {
                    val relPath = file.relativeTo(datasetDir).invariantSeparatorsPath
                    val fileSize = file.length()
                    val crc = computeCrc32(file, buf)
                    val entry = ZipEntry(relPath).apply {
                        method = ZipEntry.STORED
                        size = fileSize
                        compressedSize = fileSize
                        this.crc = crc
                        time = file.lastModified()
                    }
                    zos.putNextEntry(entry)
                    FileInputStream(file).use { fis ->
                        while (true) {
                            val n = fis.read(buf)
                            if (n <= 0) break
                            zos.write(buf, 0, n)
                        }
                    }
                    zos.closeEntry()
                }
            }
        }

        private fun computeCrc32(file: File, buf: ByteArray): Long {
            val crc = CRC32()
            FileInputStream(file).use { fis ->
                while (true) {
                    val n = fis.read(buf)
                    if (n <= 0) break
                    crc.update(buf, 0, n)
                }
            }
            return crc.value
        }
    }
}
