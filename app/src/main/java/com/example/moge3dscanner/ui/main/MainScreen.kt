package com.example.moge3dscanner.ui.main

import android.content.ContentValues
import com.example.moge3dscanner.R
import com.example.moge3dscanner.geometry.ThermalGeometryEngine
import android.content.Context
import android.graphics.Bitmap
import android.opengl.GLSurfaceView
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.util.Log
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.Manifest
import android.content.pm.PackageManager
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.zIndex
import androidx.compose.material3.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Pause
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.draw.drawBehind
import kotlin.math.roundToInt
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.launch
import androidx.compose.runtime.rememberCoroutineScope
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import androidx.compose.foundation.BorderStroke
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Bundle
import java.nio.ByteBuffer
import java.nio.ByteOrder
import android.graphics.Bitmap as AndroidBitmap

private fun saveSnapshotBitmap(context: Context, bitmap: Bitmap, fileName: String) {
    try {
        val contentValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
            put(MediaStore.MediaColumns.MIME_TYPE, "image/png")
            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues)
        if (uri != null) {
            resolver.openOutputStream(uri)?.use { out ->
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
            }
        }
    } catch (e: Exception) {
        Log.e("MainScreen", "Failed to save snapshot $fileName", e)
    }
}

private fun saveSnapshotRaw(context: Context, rawData: ShortArray, fileName: String) {
    try {
        val contentValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
            put(MediaStore.MediaColumns.MIME_TYPE, "application/octet-stream")
            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues)
        if (uri != null) {
            resolver.openOutputStream(uri)?.use { out ->
                val buf = ByteBuffer.allocate(rawData.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                buf.asShortBuffer().put(rawData)
                out.write(buf.array())
            }
        }
    } catch (e: Exception) {
        Log.e("MainScreen", "Failed to save raw $fileName", e)
    }
}

private fun saveSnapshotGlb(context: Context, glbBytes: ByteArray, fileName: String) {
    try {
        val contentValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
            put(MediaStore.MediaColumns.MIME_TYPE, "model/gltf-binary")
            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues)
        if (uri != null) {
            resolver.openOutputStream(uri)?.use { out ->
                out.write(glbBytes)
            }
        }
    } catch (e: Exception) {
        Log.e("MainScreen", "Failed to save glb $fileName", e)
    }
}

private fun saveSnapshotBinary(
    context: Context,
    bytes: ByteArray,
    fileName: String,
    mimeType: String = "application/octet-stream",
) {
    try {
        val contentValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
            put(MediaStore.MediaColumns.MIME_TYPE, mimeType)
            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues)
        if (uri != null) {
            resolver.openOutputStream(uri)?.use { out ->
                out.write(bytes)
            }
        }
    } catch (e: Exception) {
        Log.e("MainScreen", "Failed to save binary $fileName", e)
    }
}

private fun saveSnapshotText(context: Context, textData: String, fileName: String) {
    try {
        val contentValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
            put(MediaStore.MediaColumns.MIME_TYPE, "text/plain")
            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues)
        if (uri != null) {
            resolver.openOutputStream(uri)?.use { out ->
                out.write(textData.toByteArray(Charsets.UTF_8))
            }
        }
    } catch (e: Exception) {
        Log.e("MainScreen", "Failed to save text $fileName", e)
    }
}

enum class FullscreenMode {
    NONE, THERMAL, CAMERA
}

enum class PointCloudColorMode {
    FUSED, RGB, THERMAL
}

@Composable
fun FullscreenExpandIcon(modifier: Modifier = Modifier, color: Color = Color.White) {
    Canvas(modifier = modifier.size(14.dp)) {
        val stroke = 2.dp.toPx()
        val len = size.width * 0.35f
        val w = size.width
        val h = size.height
        // Top-Left
        drawLine(color, Offset(0f, 0f), Offset(len, 0f), stroke)
        drawLine(color, Offset(0f, 0f), Offset(0f, len), stroke)
        // Top-Right
        drawLine(color, Offset(w, 0f), Offset(w - len, 0f), stroke)
        drawLine(color, Offset(w, 0f), Offset(w, len), stroke)
        // Bottom-Left
        drawLine(color, Offset(0f, h), Offset(len, h), stroke)
        drawLine(color, Offset(0f, h), Offset(0f, h - len), stroke)
        // Bottom-Right
        drawLine(color, Offset(w, h), Offset(w - len, h), stroke)
        drawLine(color, Offset(w, h), Offset(w, h - len), stroke)
    }
}

@Composable
fun FullscreenExitIcon(modifier: Modifier = Modifier, color: Color = Color.White) {
    Canvas(modifier = modifier.size(14.dp)) {
        val stroke = 2.dp.toPx()
        val len = size.width * 0.35f
        val w = size.width
        val h = size.height
        val m = size.width * 0.22f
        // Inward corners
        drawLine(color, Offset(m, m), Offset(m + len, m), stroke)
        drawLine(color, Offset(m, m), Offset(m, m + len), stroke)
        drawLine(color, Offset(w - m, m), Offset(w - m - len, m), stroke)
        drawLine(color, Offset(w - m, m), Offset(w - m, m + len), stroke)
        drawLine(color, Offset(m, h - m), Offset(m + len, h - m), stroke)
        drawLine(color, Offset(m, h - m), Offset(m, h - m - len), stroke)
        drawLine(color, Offset(w - m, h - m), Offset(w - m - len, h - m), stroke)
        drawLine(color, Offset(w - m, h - m), Offset(w - m, h - m - len), stroke)
    }
}

@Composable
fun GeminiSparkleLogo(modifier: Modifier = Modifier) {
    Image(
        painter = painterResource(id = R.drawable.ic_gemini_logo),
        contentDescription = "Gemini",
        modifier = modifier.size(13.dp)
    )
}

@Composable
fun AntigravityLogo(modifier: Modifier = Modifier) {
    Image(
        painter = painterResource(id = R.drawable.ic_antigravity_logo),
        contentDescription = "Google Antigravity",
        modifier = modifier.size(13.dp)
    )
}

@Composable
fun AndroidCliLogo(modifier: Modifier = Modifier) {
    Image(
        painter = painterResource(id = R.drawable.ic_android_cli_logo),
        contentDescription = "Android CLI",
        modifier = modifier.size(13.dp)
    )
}

class InteractiveGLView(context: Context, val renderer: GLPointRenderer) : GLSurfaceView(context) {
    private var previousX: Float = 0f
    private var previousY: Float = 0f

    private var previousMidX = 0f
    private var previousMidY = 0f
    private var previousAngle = 0f
    private var isTwoFingerGesture = false

    private val scaleDetector = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(detector: ScaleGestureDetector): Boolean {
            val scale = detector.scaleFactor
            if (scale > 0.01f) {
                renderer.hasUserZoomed = true
                renderer.targetZoom = (renderer.targetZoom / scale).coerceIn(0.4f, 40.0f)
                requestRender()
            }
            return true
        }
    })

    init {
        setEGLContextClientVersion(2)
        setRenderer(renderer)
        renderMode = RENDERMODE_WHEN_DIRTY
        renderer.requestRenderListener = { requestRender() }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        scaleDetector.onTouchEvent(event)

        val pointerCount = event.pointerCount

        if (pointerCount >= 2) {
            val p0x = event.getX(0)
            val p0y = event.getY(0)
            val p1x = event.getX(1)
            val p1y = event.getY(1)
            val midX = (p0x + p1x) / 2f
            val midY = (p0y + p1y) / 2f
            val curAngle = Math.toDegrees(Math.atan2((p1y - p0y).toDouble(), (p1x - p0x).toDouble())).toFloat()

            when (event.actionMasked) {
                MotionEvent.ACTION_POINTER_DOWN -> {
                    isTwoFingerGesture = true
                    previousMidX = midX
                    previousMidY = midY
                    previousAngle = curAngle
                    renderer.yawVelocity = 0f
                    renderer.pitchVelocity = 0f
                }
                MotionEvent.ACTION_MOVE -> {
                    if (isTwoFingerGesture) {
                        val dx = midX - previousMidX
                        val dy = midY - previousMidY

                        // 2-finger pan scaled by current distance
                        val sensitivity = 0.002f * renderer.zoom
                        renderer.targetPanX += dx * sensitivity
                        renderer.targetPanY -= dy * sensitivity

                        // 2-finger twist roll rotation
                        var dAngle = curAngle - previousAngle
                        if (dAngle > 180f) dAngle -= 360f
                        if (dAngle < -180f) dAngle += 360f
                        renderer.targetRoll += dAngle

                        previousMidX = midX
                        previousMidY = midY
                        previousAngle = curAngle
                        requestRender()
                    }
                }
                MotionEvent.ACTION_POINTER_UP -> {
                    isTwoFingerGesture = false
                    val actionIndex = event.actionIndex
                    val remainingIndex = if (actionIndex == 0) 1 else 0
                    if (remainingIndex < event.pointerCount) {
                        previousX = event.getX(remainingIndex)
                        previousY = event.getY(remainingIndex)
                    }
                }
            }
        } else if (pointerCount == 1) {
            val x = event.x
            val y = event.y

            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    previousX = x
                    previousY = y
                    isTwoFingerGesture = false
                    renderer.isTouching = true
                    renderer.yawVelocity = 0f
                    renderer.pitchVelocity = 0f
                }
                MotionEvent.ACTION_MOVE -> {
                    if (!isTwoFingerGesture && !scaleDetector.isInProgress) {
                        val dx = x - previousX
                        val dy = y - previousY

                        val rotSensitivity = 0.35f
                        val dYaw = dx * rotSensitivity
                        val dPitch = dy * rotSensitivity

                        renderer.targetYaw += dYaw
                        renderer.targetPitch += dPitch // Free unconstrained vertical tilt (no lock)

                        renderer.yawVelocity = dYaw * 0.4f
                        renderer.pitchVelocity = dPitch * 0.4f

                        requestRender()
                    }
                    previousX = x
                    previousY = y
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    renderer.isTouching = false
                    isTwoFingerGesture = false
                    requestRender()
                }
            }
        }
        return true
    }
}

private data class CaptureUiUpdate(
    val activeAccelerator: String,
    val inferenceDurationSec: Float,
    val triple: TripleReconstructionResult,
    val autoFit: Boolean,
)

@Composable
fun MainScreen(
    onShowFileChooser: Any? = null,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()

    val renderer = remember { GLPointRenderer() }
    var interpreter by remember { mutableStateOf<MogeInterpreter?>(null) }
    val cameraExecutor = remember { Executors.newSingleThreadExecutor() }
    val glViewRef = remember { mutableStateOf<InteractiveGLView?>(null) }

    var statusText by remember { mutableStateOf("Initializing system...") }
    var activeAccelerator by remember { mutableStateOf("Detecting...") }

    var lastPositions by remember { mutableStateOf<FloatArray?>(null) }
    var lastColors by remember { mutableStateOf<FloatArray?>(null) }

    val accumulator = remember { PointCloudAccumulator() }
    val rgbAccumulator = remember { PointCloudAccumulator() }
    val thermalAccumulator = remember { PointCloudAccumulator() }
    var isMultiMode by remember { mutableStateOf(false) }
    var hasFirstFrame by remember { mutableStateOf(false) }
    val firstFrameRotationMatrix = remember { FloatArray(9) }
    val captureRotationMatrix = remember { FloatArray(9) }
    val isMultiModeSnapshot = remember { AtomicBoolean(false) }

    val multiFrameBufferLock = remember { Any() }
    val multiFrameBitmaps = remember { ArrayList<Bitmap>() }
    val multiFrameRawTemps = remember { ArrayList<FloatArray?>() }
    var bufferedFrameCount by remember { mutableIntStateOf(0) }
    var isLoopViMMerging by remember { mutableStateOf(false) }
    var loopViMMergeStatus by remember { mutableStateOf("") }

    var isContinuousScanning by remember { mutableStateOf(false) }
    var isProcessingFrame by remember { mutableStateOf(false) }
    val shouldTakeSnapshot = remember { AtomicBoolean(false) }

    var isRecordDatasetMode by remember { mutableStateOf(false) }
    val isRecordDatasetModeActive = remember { AtomicBoolean(false) }
    var preferredAccelerator by remember { mutableStateOf(ThermalCalibrationManager.getPreferredAccelerator(context)) }
    var lastInferenceDurationSec by remember { mutableStateOf<Float?>(null) }
    var captureRate by remember { mutableStateOf(DatasetCaptureRate.FPS_15) }
    val captureRateRef = remember { java.util.concurrent.atomic.AtomicReference(captureRate) }
    LaunchedEffect(captureRate) { captureRateRef.set(captureRate) }
    var recorderStats by remember { mutableStateOf(DatasetRecorderStats()) }
    var isStoppingRecording by remember { mutableStateOf(false) }
    val datasetRecorder = remember { DatasetRecorder(context) }
    val filamentViewerRef = remember { mutableStateOf<Filament3DViewer?>(null) }
    var isDatasetProcessorOpen by remember { mutableStateOf(false) }
    var activeColorMode by remember { mutableStateOf(PointCloudColorMode.FUSED) }
    var lastTripleResult by remember { mutableStateOf<TripleReconstructionResult?>(null) }

    var isViewingModel by remember { mutableStateOf(false) }
    var modelGlbBytes by remember { mutableStateOf<ByteArray?>(null) }

    var isFlashlightOn by remember { mutableStateOf(false) }
    var cameraInstance by remember { mutableStateOf<androidx.camera.core.Camera?>(null) }

    val thermalManager = remember { ThermalCameraManager(context) }
    var isThermalEnabled by remember { mutableStateOf(false) }
    var lastThermalBitmap by remember { mutableStateOf<AndroidBitmap?>(null) }
    val capturedThermalSnapshotRef = remember { java.util.concurrent.atomic.AtomicReference<ThermalFrameSnapshot?>(null) }

    var radioSettings by remember { mutableStateOf(ThermalCalibrationManager.getRadiometricSettings(context)) }
    val radioSettingsRef = remember { java.util.concurrent.atomic.AtomicReference(radioSettings) }
    LaunchedEffect(radioSettings) { radioSettingsRef.set(radioSettings) }

    var isCalibrationMode by remember { mutableStateOf(false) }
    var activeCalibration by remember { mutableStateOf(ThermalCalibrationManager.getActiveCalibration(context)) }
    val activeCalibrationRef = remember { java.util.concurrent.atomic.AtomicReference(activeCalibration) }
    LaunchedEffect(activeCalibration) { activeCalibrationRef.set(activeCalibration) }

    LaunchedEffect(isFlashlightOn) {
        cameraInstance?.cameraControl?.enableTorch(isFlashlightOn)
    }

    var fullscreenMode by remember { mutableStateOf(FullscreenMode.NONE) }
    var inferenceTimeMs by remember { mutableStateOf(0L) }

    LaunchedEffect(isProcessingFrame) {
        if (isProcessingFrame) {
            val startTime = System.currentTimeMillis()
            while (true) {
                inferenceTimeMs = System.currentTimeMillis() - startTime
                kotlinx.coroutines.delay(50)
            }
        } else {
            inferenceTimeMs = 0L
        }
    }

    LaunchedEffect(recorderStats.isRecording) {
        while (recorderStats.isRecording) {
            recorderStats = datasetRecorder.getStats()
            kotlinx.coroutines.delay(200L)
        }
    }

    var vislocTelemetry by remember { mutableStateOf(VislocTelemetrySnapshot()) }
    var isVislocHudExpanded by remember { mutableStateOf(false) }
    val vislocEngine = remember {
        VislocSensorEngine(context) { snap ->
            Handler(Looper.getMainLooper()).post {
                vislocTelemetry = snap
            }
        }
    }
    val rotationMatrix = vislocEngine.currentRotationMatrix

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        )
    }
    var hasLocationPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED ||
                ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { result ->
        hasCameraPermission = result[Manifest.permission.CAMERA] == true ||
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        hasLocationPermission = result[Manifest.permission.ACCESS_FINE_LOCATION] == true ||
            result[Manifest.permission.ACCESS_COARSE_LOCATION] == true ||
            ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED ||
            ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
    }
    val requestScannerPermissions = {
        permissionLauncher.launch(
            arrayOf(
                Manifest.permission.CAMERA,
                Manifest.permission.ACCESS_FINE_LOCATION,
                Manifest.permission.ACCESS_COARSE_LOCATION
            )
        )
    }
    LaunchedEffect(Unit) {
        if (!hasCameraPermission || !hasLocationPermission) {
            requestScannerPermissions()
        }
    }

    BackHandler(enabled = isViewingModel || isCalibrationMode || fullscreenMode != FullscreenMode.NONE) {
        when {
            isViewingModel -> {
                filamentViewerRef.value = null
                modelGlbBytes = null
                isViewingModel = false
            }
            isCalibrationMode -> isCalibrationMode = false
            fullscreenMode != FullscreenMode.NONE -> fullscreenMode = FullscreenMode.NONE
        }
    }

    var currentLatitude by remember { mutableStateOf<Double?>(null) }
    var currentLongitude by remember { mutableStateOf<Double?>(null) }
    LocationTrackingEffect(
        context = context,
        hasLocationPermission = hasLocationPermission,
        onLocationUpdated = { lat, lon ->
            currentLatitude = lat
            currentLongitude = lon
        }
    )

    var modelLoadRetryTick by remember { mutableIntStateOf(0) }
    var modelLoadError by remember { mutableStateOf<String?>(null) }

    LaunchedEffect(modelLoadRetryTick, preferredAccelerator) {
        modelLoadError = null
        statusText = "Loading 3D AI Model (${preferredAccelerator.shortLabel})..."
        activeAccelerator = preferredAccelerator.shortLabel
        try {
            if (modelLoadRetryTick == 0) {
                val existing = interpreter
                if (existing != null) {
                    val switched = withContext(Dispatchers.IO) {
                        existing.switchAccelerator(preferredAccelerator)
                    }
                    if (switched) {
                        activeAccelerator = existing.activeAccelerator
                        modelLoadError = null
                        statusText = if (cameraInstance != null) "Scanning" else "Ready"
                        return@LaunchedEffect
                    }
                }
            }
            interpreter?.close()
            interpreter = null
            val loadedInterpreter = withContext(Dispatchers.IO) {
                MogeInterpreter(context, preferredAccelerator = preferredAccelerator) { progressMsg ->
                    Handler(Looper.getMainLooper()).post {
                        statusText = progressMsg
                    }
                }
            }
            if (loadedInterpreter.isReady) {
                interpreter = loadedInterpreter
                activeAccelerator = loadedInterpreter.activeAccelerator
                modelLoadError = null
                statusText = if (cameraInstance != null) "Scanning" else "Ready"
            } else {
                val err = loadedInterpreter.loadError ?: "Model unavailable"
                loadedInterpreter.close()
                modelLoadError = err
                statusText = "Model error (tap to retry): $err"
            }
        } catch (e: Exception) {
            Log.e("MainScreen", "Failed to load MogeInterpreter", e)
            modelLoadError = e.message ?: "Unknown error"
            statusText = "Model error (tap to retry): ${e.message}"
        }
    }

    val currentInterpreter by rememberUpdatedState(interpreter)
    DisposableEffect(Unit) {
        vislocEngine.start()

        onDispose {
            datasetRecorder.shutdown()
            cameraExecutor.shutdown()
            currentInterpreter?.close()
            vislocEngine.stop()
            thermalManager.close()
        }
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(Color(0xFFF7F6F2))
    ) {
        // 1. Full-screen 3D Point Cloud Viewport (in the background)
        AndroidView(
            factory = { ctx ->
                InteractiveGLView(ctx, renderer).apply {
                    renderer.onNewPointsListener = {
                        requestRender()
                    }
                    onResume()
                    glViewRef.value = this
                }
            },
            update = { glView ->
                glView.requestRender()
            },
            modifier = Modifier.fillMaxSize()
        )

        // 2. Status, GPS & Modular Controls Overlay
        ScannerTopHudOverlay(
            currentLatitude = currentLatitude,
            currentLongitude = currentLongitude,
            modelArch = interpreter?.modelArch,
            statusText = statusText,
            activeAccelerator = activeAccelerator,
            preferredAccelerator = preferredAccelerator,
            modelLoadError = modelLoadError,
            lastInferenceDurationSec = lastInferenceDurationSec,
            isThermalEnabled = isThermalEnabled,
            isThermalStreaming = thermalManager.isStreaming(),
            thermalTempInfo = thermalManager.getTemperatureInfo(),
            isFlashlightOn = isFlashlightOn,
            isVislocHudExpanded = isVislocHudExpanded,
            vislocTelemetry = vislocTelemetry,
            recorderStats = recorderStats,
            captureRate = captureRate,
            radioSettings = radioSettings,
            isCalibrationMode = isCalibrationMode,
            isMultiMode = isMultiMode,
            hasScan = lastPositions != null || lastTripleResult != null,
            activeColorMode = activeColorMode,
            summaryText = lastTripleResult?.summaryText,
            bufferedFrameCount = bufferedFrameCount,
            isLoopViMMerging = isLoopViMMerging,
            loopViMMergeStatus = loopViMMergeStatus,
            isProcessingFrame = isProcessingFrame,
            onRetryModelLoad = { modelLoadRetryTick++ },
            onToggleAccelerator = {
                val next = preferredAccelerator.next()
                ThermalCalibrationManager.savePreferredAccelerator(context, next)
                preferredAccelerator = next
            },
            onToggleThermal = {
                isThermalEnabled = !isThermalEnabled
                if (isThermalEnabled) {
                    thermalManager.startStreaming()
                } else {
                    thermalManager.stopStreaming()
                    lastThermalBitmap = null
                    capturedThermalSnapshotRef.set(null)
                }
            },
            onToggleFlash = { isFlashlightOn = !isFlashlightOn },
            onToggleVisloc = { isVislocHudExpanded = !isVislocHudExpanded },
            onToggleRecord = {
                if (datasetRecorder.isRecording() || isRecordDatasetMode) {
                    if (!isStoppingRecording) {
                        isStoppingRecording = true
                        isRecordDatasetMode = false
                        isRecordDatasetModeActive.set(false)
                        stopRecordingAndExportZip(
                            context = context,
                            scope = scope,
                            datasetRecorder = datasetRecorder,
                            onComplete = { finalStats ->
                                recorderStats = finalStats
                                isStoppingRecording = false
                            },
                        )
                    }
                } else if (!isStoppingRecording) {
                    if (!hasCameraPermission) {
                        requestScannerPermissions()
                    } else {
                        val rInit = synchronized(rotationMatrix) { rotationMatrix.clone() }
                        synchronized(firstFrameRotationMatrix) {
                            System.arraycopy(rInit, 0, firstFrameRotationMatrix, 0, 9)
                        }
                        hasFirstFrame = true
                        datasetRecorder.startSession(
                            rate = captureRate,
                            quadCalibration = activeCalibrationRef.get(),
                            radioSettings = radioSettingsRef.get(),
                        )
                        isRecordDatasetMode = true
                        isRecordDatasetModeActive.set(true)
                        recorderStats = datasetRecorder.getStats()
                        if (captureRate == DatasetCaptureRate.MANUAL) {
                            Toast.makeText(
                                context,
                                "1-Shot dataset session started — tap shutter per frame",
                                Toast.LENGTH_SHORT
                            ).show()
                        }
                    }
                }
            },
            onCycleRate = {
                if (!recorderStats.isRecording) {
                    val next = captureRate.next()
                    captureRate = next
                    captureRateRef.set(next)
                }
            },
            onOpenDatasets = { isDatasetProcessorOpen = true },
            onUpdateRadioSettings = { updated ->
                radioSettings = updated
                ThermalCalibrationManager.saveRadiometricSettings(context, updated)
            },
            onOpenCalibration = {
                if (!isThermalEnabled) {
                    isThermalEnabled = true
                    thermalManager.startStreaming()
                }
                isCalibrationMode = !isCalibrationMode
            },
            onToggleMultiMode = {
                isMultiMode = !isMultiMode
                if (!isMultiMode) {
                    hasFirstFrame = false
                    vislocEngine.resetSession()
                    accumulator.clear()
                    rgbAccumulator.clear()
                    thermalAccumulator.clear()
                    synchronized(multiFrameBufferLock) {
                        multiFrameBitmaps.clear()
                        multiFrameRawTemps.clear()
                        bufferedFrameCount = 0
                    }
                    renderer.updatePoints(FloatArray(0), FloatArray(0))
                    lastTripleResult = null
                    lastPositions = null
                    lastColors = null
                }
            },
            onResetFitZoom = {
                renderer.fitToViewport()
                glViewRef.value?.requestRender()
            },
            onSelectColorMode = { mode ->
                activeColorMode = mode
                val triple = lastTripleResult
                if (triple != null) {
                    val (pos, col) = selectModePointCloud(triple, mode)
                    lastPositions = pos
                    lastColors = col
                    renderer.updatePoints(pos, col, autoFit = false)
                    glViewRef.value?.requestRender()
                }
            },
            onTriggerLoopViMMerge = {
                if (!isLoopViMMerging && !isProcessingFrame) {
                    val interp = interpreter?.takeIf { it.isReady }
                    if (interp == null) {
                        Toast.makeText(context, "MoGe-2 model is still loading", Toast.LENGTH_SHORT).show()
                    } else {
                        val (framesSnap, tempsSnap) = synchronized(multiFrameBufferLock) {
                            Pair(multiFrameBitmaps.toList(), multiFrameRawTemps.toList())
                        }
                        if (framesSnap.size >= 2) {
                            isLoopViMMerging = true
                            loopViMMergeStatus = "Starting LoopViM..."
                            launchLoopViMMerge(
                                context = context,
                                scope = scope,
                                framesSnap = framesSnap,
                                tempsSnap = tempsSnap,
                                interpreter = interp,
                                enableF3 = radioSettingsRef.get().enableF3Refinement,
                                latitude = currentLatitude,
                                longitude = currentLongitude,
                                onProgress = { msg -> loopViMMergeStatus = msg },
                                onFinished = { merged ->
                                    isLoopViMMerging = false
                                    loopViMMergeStatus = ""
                                    if (merged != null) {
                                        lastTripleResult = merged
                                        val (pos, col) = selectModePointCloud(merged, activeColorMode)
                                        lastPositions = pos
                                        lastColors = col
                                        renderer.updatePoints(pos, col, autoFit = true)
                                        glViewRef.value?.requestRender()
                                        Toast.makeText(context, "✓ ${merged.summaryText ?: "LoopViM merge complete!"}", Toast.LENGTH_LONG).show()
                                    } else {
                                        Toast.makeText(context, "LoopViM merge failed — check connection/logs", Toast.LENGTH_SHORT).show()
                                    }
                                },
                            )
                        }
                    }
                }
            },
            modifier = Modifier.align(Alignment.TopStart),
        )

        // 3. Play/Pause Continuous Scanning Mode (top-right overlay)
        IconButton(
            onClick = {
                isContinuousScanning = !isContinuousScanning
                if (!isContinuousScanning) {
                    isProcessingFrame = false
                }
            },
            modifier = Modifier
                .align(Alignment.TopEnd)
                .statusBarsPadding()
                .padding(16.dp)
                .background(Color(0xFFF7F6F2).copy(alpha = 0.85f), CircleShape)
                .size(36.dp)
        ) {
            Icon(
                imageVector = if (isContinuousScanning) Icons.Default.Pause else Icons.Default.PlayArrow,
                contentDescription = "Toggle Scan Mode",
                tint = Color(0xFF956820),
                modifier = Modifier.size(20.dp)
            )
        }

        // 4. Fullscreen Thermal Overlay
        if (fullscreenMode == FullscreenMode.THERMAL) {
            FullscreenThermalOverlay(
                thermalManager = thermalManager,
                onExit = { fullscreenMode = FullscreenMode.NONE },
            )
        }

        // 4b. Floating Separate Non-Overlapping Preview Boxes (Draggable & Resizable)
        FloatingCameraPipSection(
            context = context,
            lifecycleOwner = lifecycleOwner,
            cameraExecutor = cameraExecutor,
            hasCameraPermission = hasCameraPermission,
            isThermalEnabled = isThermalEnabled,
            isFlashlightOn = isFlashlightOn,
            isCalibrationMode = isCalibrationMode,
            fullscreenMode = fullscreenMode,
            activeCalibration = activeCalibration,
            thermalManager = thermalManager,
            interpreter = interpreter,
            isContinuousScanning = isContinuousScanning,
            shouldTakeSnapshot = shouldTakeSnapshot,
            datasetRecorder = datasetRecorder,
            captureRateRef = captureRateRef,
            isRecordDatasetModeActive = isRecordDatasetModeActive,
            capturedThermalSnapshotRef = capturedThermalSnapshotRef,
            rotationMatrix = rotationMatrix,
            firstFrameRotationMatrix = firstFrameRotationMatrix,
            captureRotationMatrix = captureRotationMatrix,
            radioSettingsRef = radioSettingsRef,
            activeCalibrationRef = activeCalibrationRef,
            isMultiModeSnapshot = isMultiModeSnapshot,
            vislocEngine = vislocEngine,
            accumulator = accumulator,
            rgbAccumulator = rgbAccumulator,
            thermalAccumulator = thermalAccumulator,
            multiFrameBufferLock = multiFrameBufferLock,
            multiFrameBitmaps = multiFrameBitmaps,
            multiFrameRawTemps = multiFrameRawTemps,
            currentLatitude = currentLatitude,
            currentLongitude = currentLongitude,
            onRequestPermissions = requestScannerPermissions,
            onCalibrationSaved = { newCal ->
                activeCalibration = newCal
                isCalibrationMode = false
            },
            onCalibrationDismissed = { isCalibrationMode = false },
            onExpandFullscreenThermal = { fullscreenMode = FullscreenMode.THERMAL },
            onToggleFullscreenCamera = {
                val isCamFull = (fullscreenMode == FullscreenMode.CAMERA) || isCalibrationMode
                fullscreenMode = if (isCamFull) FullscreenMode.NONE else FullscreenMode.CAMERA
            },
            onCameraBound = { cameraInstance = it },
            onStatusText = { statusText = it },
            onProcessingChanged = { isProcessingFrame = it },
            onBufferedCountChanged = { bufferedFrameCount = it },
            onCaptureApplied = { update ->
                activeAccelerator = update.activeAccelerator
                lastInferenceDurationSec = update.inferenceDurationSec
                lastTripleResult = update.triple
                val (dispPos, dispCol) = selectModePointCloud(update.triple, activeColorMode)
                lastPositions = dispPos
                lastColors = dispCol
                renderer.updatePoints(dispPos, dispCol, autoFit = update.autoFit)
            },
            modifier = Modifier.align(Alignment.BottomEnd),
        )

        // 5. Bottom Control Panel (PLY, GLB, Shutter)
        ScannerBottomActionBar(
            isProcessingFrame = isProcessingFrame,
            inferenceTimeMs = inferenceTimeMs,
            onExportPly = {
                handleExportPlyClick(
                    context = context,
                    lastTripleResult = lastTripleResult,
                    lastPositions = lastPositions,
                    lastColors = lastColors,
                    latitude = currentLatitude,
                    longitude = currentLongitude,
                )
            },
            onExportGlb = {
                val openedGlb = handleExportGlbClick(
                    context = context,
                    lastTripleResult = lastTripleResult,
                    lastPositions = lastPositions,
                    lastColors = lastColors,
                    activeColorMode = activeColorMode,
                    latitude = currentLatitude,
                    longitude = currentLongitude,
                )
                if (openedGlb != null) {
                    modelGlbBytes = openedGlb
                    isViewingModel = true
                }
            },
            onShutterClick = {
                handleShutterClick(
                    context = context,
                    scope = scope,
                    hasCameraPermission = hasCameraPermission,
                    onRequestPermissions = requestScannerPermissions,
                    isRecordDatasetMode = isRecordDatasetMode,
                    interpreter = interpreter,
                    modelLoadError = modelLoadError,
                    onRetryModelLoad = { modelLoadRetryTick++ },
                    lastPositions = lastPositions,
                    lastColors = lastColors,
                    lastTripleResult = lastTripleResult,
                    isMultiMode = isMultiMode,
                    isMultiModeSnapshot = isMultiModeSnapshot,
                    rotationMatrix = rotationMatrix,
                    captureRotationMatrix = captureRotationMatrix,
                    firstFrameRotationMatrix = firstFrameRotationMatrix,
                    hasFirstFrame = hasFirstFrame,
                    onMarkFirstFrame = { hasFirstFrame = true },
                    renderer = renderer,
                    datasetRecorder = datasetRecorder,
                    captureRate = captureRate,
                    activeCalibrationRef = activeCalibrationRef,
                    radioSettingsRef = radioSettingsRef,
                    isRecordDatasetModeActive = isRecordDatasetModeActive,
                    onRecorderStats = { recorderStats = it },
                    isThermalEnabled = isThermalEnabled,
                    thermalManager = thermalManager,
                    capturedThermalSnapshotRef = capturedThermalSnapshotRef,
                    onThermalPreviewUpdated = { lastThermalBitmap = it },
                    shouldTakeSnapshot = shouldTakeSnapshot,
                    onStartProcessing = { isProcessingFrame = true },
                    accumulator = accumulator,
                    rgbAccumulator = rgbAccumulator,
                    thermalAccumulator = thermalAccumulator,
                    multiFrameBufferLock = multiFrameBufferLock,
                    multiFrameBitmaps = multiFrameBitmaps,
                    multiFrameRawTemps = multiFrameRawTemps,
                    onClearScanOutputs = {
                        bufferedFrameCount = 0
                        lastTripleResult = null
                        lastPositions = null
                        lastColors = null
                    },
                    vislocEngine = vislocEngine,
                    latitude = currentLatitude,
                    longitude = currentLongitude,
                )
            },
            modifier = Modifier.align(Alignment.BottomCenter),
        )

        // 5b. Synced 3D Virtual Phone & Thermal Rig Orientation Widget
        if (!isViewingModel && !isCalibrationMode && fullscreenMode == FullscreenMode.NONE) {
            VirtualMobileOrientationWidget(
                rollDeg = vislocTelemetry.rollDeg,
                pitchDeg = vislocTelemetry.pitchDeg,
                yawDeg = vislocTelemetry.yawDeg,
                rotMatrix = vislocTelemetry.rotMatrix,
                isThermalAttached = isThermalEnabled,
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .navigationBarsPadding()
                    .padding(start = 12.dp, bottom = 136.dp)
            )
        }

        // 6. Native Google Filament 3D Viewer overlay (Zero HTML / Zero WebView)
        if (isViewingModel && modelGlbBytes != null) {
            FilamentViewerOverlay(
                modelGlbBytes = modelGlbBytes!!,
                lastTripleResult = lastTripleResult,
                activeColorMode = activeColorMode,
                filamentViewerRef = filamentViewerRef,
                onSelectColorMode = { mode ->
                    activeColorMode = mode
                    val triple = lastTripleResult
                    if (triple != null) {
                        modelGlbBytes = selectModeGlbBytes(triple, mode, currentLatitude, currentLongitude)
                    }
                },
                onClose = {
                    filamentViewerRef.value = null
                    modelGlbBytes = null
                    isViewingModel = false
                },
            )
        }

        // 7. Offline Dataset Post-Processing Dialog
        if (isDatasetProcessorOpen) {
            DatasetProcessorDialog(
                interpreter = interpreter,
                latitude = currentLatitude,
                longitude = currentLongitude,
                onModelReconstructed = { tripleResult ->
                    lastTripleResult = tripleResult
                    val (positions, colors) = selectModePointCloud(tripleResult, activeColorMode)
                    lastPositions = positions
                    lastColors = colors
                    renderer.updatePoints(positions, colors, autoFit = true)
                    glViewRef.value?.requestRender()
                },
                onDismiss = {
                    isDatasetProcessorOpen = false
                    preferredAccelerator = ThermalCalibrationManager.getPreferredAccelerator(context)
                }
            )
        }
    } // end outer Box
} // end MainScreen

private fun selectModePointCloud(
    triple: TripleReconstructionResult,
    mode: PointCloudColorMode,
): Pair<FloatArray, FloatArray> = when (mode) {
    PointCloudColorMode.FUSED -> triple.fused
    PointCloudColorMode.RGB -> triple.rgb
    PointCloudColorMode.THERMAL -> triple.thermal
}

private fun selectModeGlbBytes(
    triple: TripleReconstructionResult,
    mode: PointCloudColorMode,
    latitude: Double?,
    longitude: Double?,
): ByteArray = when (mode) {
    PointCloudColorMode.FUSED ->
        triple.readGlbBytes(PointCloudColorMode.FUSED)
            ?: exportGlb(triple.fused.first, triple.fused.second, latitude, longitude)
    PointCloudColorMode.RGB ->
        triple.readGlbBytes(PointCloudColorMode.RGB)
            ?: exportGlb(triple.rgb.first, triple.rgb.second, latitude, longitude)
    PointCloudColorMode.THERMAL ->
        triple.readGlbBytes(PointCloudColorMode.THERMAL)
            ?: if (triple.thermal.first.isNotEmpty()) {
                exportGlb(triple.thermal.first, triple.thermal.second, latitude, longitude)
            } else {
                triple.readGlbBytes(PointCloudColorMode.FUSED)
                    ?: exportGlb(triple.fused.first, triple.fused.second, latitude, longitude)
            }
}

private fun stopRecordingAndExportZip(
    context: Context,
    scope: kotlinx.coroutines.CoroutineScope,
    datasetRecorder: DatasetRecorder,
    onComplete: (DatasetRecorderStats) -> Unit,
) {
    scope.launch {
        val dir = withContext(Dispatchers.IO) { datasetRecorder.stopSession() }
        val finalStats = datasetRecorder.getStats()
        onComplete(finalStats)
        if (dir != null) {
            val zipName = withContext(Dispatchers.IO) {
                DatasetRecorder.exportDatasetZipToDownloads(context, dir)
            }
            val msg = if (zipName != null) {
                "Exported ${finalStats.framesSaved} frames -> Downloads/$zipName"
            } else {
                "Saved ${finalStats.framesSaved} frames to ${dir.name}"
            }
            Toast.makeText(context, msg, Toast.LENGTH_LONG).show()
        }
    }
}

private fun launchLoopViMMerge(
    context: Context,
    scope: kotlinx.coroutines.CoroutineScope,
    framesSnap: List<Bitmap>,
    tempsSnap: List<FloatArray?>,
    interpreter: MogeInterpreter,
    enableF3: Boolean,
    latitude: Double?,
    longitude: Double?,
    onProgress: (String) -> Unit,
    onFinished: (TripleReconstructionResult?) -> Unit,
) {
    scope.launch {
        val use16 = framesSnap.size > 4
        val merged = DatasetBatchProcessor.runLoopViMLiveMerge(
            context = context,
            orientedFrames = framesSnap,
            rawTempsC = tempsSnap,
            interpreter = interpreter,
            targetViews = if (use16) 16 else 4,
            loopSteps = if (use16) 24 else 16,
            enableF3 = enableF3,
            exportTag = "multiscan",
            latitude = latitude,
            longitude = longitude,
            onProgress = { _, _, msg -> onProgress(msg) },
        )
        onFinished(merged)
    }
}

@Composable
private fun LocationTrackingEffect(
    context: Context,
    hasLocationPermission: Boolean,
    onLocationUpdated: (Double, Double) -> Unit,
) {
    val locationManager = remember { context.getSystemService(Context.LOCATION_SERVICE) as LocationManager }
    val latestOnLocationUpdated by rememberUpdatedState(onLocationUpdated)

    DisposableEffect(locationManager, hasLocationPermission) {
        val listener = object : LocationListener {
            override fun onLocationChanged(location: Location) {
                latestOnLocationUpdated(location.latitude, location.longitude)
            }
            override fun onStatusChanged(provider: String?, status: Int, extras: Bundle?) {}
            override fun onProviderEnabled(provider: String) {}
            override fun onProviderDisabled(provider: String) {}
        }

        if (hasLocationPermission) {
            try {
                val isGpsEnabled = locationManager.isProviderEnabled(LocationManager.GPS_PROVIDER)
                val isNetworkEnabled = locationManager.isProviderEnabled(LocationManager.NETWORK_PROVIDER)

                if (isNetworkEnabled) {
                    locationManager.requestLocationUpdates(
                        LocationManager.NETWORK_PROVIDER,
                        5000L,
                        1f,
                        listener
                    )
                } else if (isGpsEnabled) {
                    locationManager.requestLocationUpdates(
                        LocationManager.GPS_PROVIDER,
                        5000L,
                        1f,
                        listener
                    )
                }

                val lastKnownGps = locationManager.getLastKnownLocation(LocationManager.GPS_PROVIDER)
                val lastKnownNetwork = locationManager.getLastKnownLocation(LocationManager.NETWORK_PROVIDER)
                val bestLocation = when {
                    lastKnownGps != null && lastKnownNetwork != null -> {
                        if (lastKnownGps.time > lastKnownNetwork.time) lastKnownGps else lastKnownNetwork
                    }
                    lastKnownGps != null -> lastKnownGps
                    else -> lastKnownNetwork
                }
                if (bestLocation != null) {
                    latestOnLocationUpdated(bestLocation.latitude, bestLocation.longitude)
                }
            } catch (e: SecurityException) {
                Log.e("MainScreen", "Location permission missing or denied", e)
            } catch (e: Exception) {
                Log.e("MainScreen", "Failed to start location updates", e)
            }
        }

        onDispose {
            try {
                locationManager.removeUpdates(listener)
            } catch (_: Exception) {
            }
        }
    }
}

@Composable
private fun ScannerTopHudOverlay(
    currentLatitude: Double?,
    currentLongitude: Double?,
    modelArch: MogeModelArch?,
    statusText: String,
    activeAccelerator: String,
    preferredAccelerator: InferenceAccelerator,
    modelLoadError: String?,
    lastInferenceDurationSec: Float?,
    isThermalEnabled: Boolean,
    isThermalStreaming: Boolean,
    thermalTempInfo: String,
    isFlashlightOn: Boolean,
    isVislocHudExpanded: Boolean,
    vislocTelemetry: VislocTelemetrySnapshot,
    recorderStats: DatasetRecorderStats,
    captureRate: DatasetCaptureRate,
    radioSettings: RadiometricAlignmentSettings,
    isCalibrationMode: Boolean,
    isMultiMode: Boolean,
    hasScan: Boolean,
    activeColorMode: PointCloudColorMode,
    summaryText: String?,
    bufferedFrameCount: Int,
    isLoopViMMerging: Boolean,
    loopViMMergeStatus: String,
    isProcessingFrame: Boolean,
    onRetryModelLoad: () -> Unit,
    onToggleAccelerator: () -> Unit,
    onToggleThermal: () -> Unit,
    onToggleFlash: () -> Unit,
    onToggleVisloc: () -> Unit,
    onToggleRecord: () -> Unit,
    onCycleRate: () -> Unit,
    onOpenDatasets: () -> Unit,
    onUpdateRadioSettings: (RadiometricAlignmentSettings) -> Unit,
    onOpenCalibration: () -> Unit,
    onToggleMultiMode: () -> Unit,
    onResetFitZoom: () -> Unit,
    onSelectColorMode: (PointCloudColorMode) -> Unit,
    onTriggerLoopViMMerge: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .statusBarsPadding()
            .padding(start = 12.dp, top = 12.dp, end = 60.dp)
            .background(Color(0xFFF7F6F2).copy(alpha = 0.88f), RoundedCornerShape(10.dp))
            .padding(horizontal = 10.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
            modifier = Modifier
                .background(Color.White.copy(alpha = 0.9f), RoundedCornerShape(4.dp))
                .border(1.dp, Color(0xFFE0E0E0), RoundedCornerShape(4.dp))
                .padding(horizontal = 6.dp, vertical = 2.dp)
        ) {
            GeminiSparkleLogo(modifier = Modifier.size(12.dp))
            Text(
                text = "Gemini 4 Neon",
                fontFamily = FontFamily.Monospace,
                fontSize = 7.5.sp,
                fontWeight = FontWeight.Bold,
                color = Color(0xFF1A73E8),
                maxLines = 1,
                softWrap = false
            )
            Text(text = "•", fontSize = 7.5.sp, color = Color.Gray)
            AntigravityLogo(modifier = Modifier.size(12.dp))
            Text(
                text = "Antigravity 2.0",
                fontFamily = FontFamily.Monospace,
                fontSize = 7.5.sp,
                fontWeight = FontWeight.Bold,
                color = Color(0xFF5E35B1),
                maxLines = 1,
                softWrap = false
            )
            Text(text = "•", fontSize = 7.5.sp, color = Color.Gray)
            AndroidCliLogo(modifier = Modifier.size(12.dp))
            Text(
                text = "Android CLI",
                fontFamily = FontFamily.Monospace,
                fontSize = 7.5.sp,
                fontWeight = FontWeight.Bold,
                color = Color(0xFF1B873F),
                maxLines = 1,
                softWrap = false
            )
        }

        val gpsText = if (currentLatitude != null && currentLongitude != null) {
            String.format("GPS: Lat %.4f, Lon %.4f", currentLatitude, currentLongitude)
        } else {
            "GPS: Searching..."
        }
        Text(
            text = gpsText,
            fontFamily = FontFamily.Monospace,
            fontSize = 10.sp,
            fontWeight = FontWeight.Bold,
            color = Color(0xFF1C1B1F)
        )

        ScannerTopControlPanel(
            modelArch = modelArch,
            statusText = statusText,
            activeAccelerator = activeAccelerator,
            preferredAccelerator = preferredAccelerator,
            modelLoadError = modelLoadError,
            lastInferenceDurationSec = lastInferenceDurationSec,
            isThermalEnabled = isThermalEnabled,
            isThermalStreaming = isThermalStreaming,
            thermalTempInfo = thermalTempInfo,
            isFlashlightOn = isFlashlightOn,
            isVislocExpanded = isVislocHudExpanded,
            isRecording = recorderStats.isRecording,
            framesSaved = recorderStats.framesSaved,
            rawThermalSaved = recorderStats.rawThermalSaved,
            actualFps = recorderStats.actualFps,
            elapsedSec = recorderStats.elapsedSec,
            captureRateLabel = captureRate.label,
            useDepthF2Raw = radioSettings.useDepthF2Raw,
            enableF3 = radioSettings.enableF3Refinement,
            invertThermal180 = radioSettings.invertThermal180,
            isCalibrationMode = isCalibrationMode,
            isMultiMode = isMultiMode,
            hasScan = hasScan,
            activeColorMode = activeColorMode,
            summaryText = summaryText,
            bufferedFrameCount = bufferedFrameCount,
            isLoopViMMerging = isLoopViMMerging,
            loopViMMergeStatus = loopViMMergeStatus,
            isProcessingFrame = isProcessingFrame,
            onRetryModelLoad = onRetryModelLoad,
            onToggleAccelerator = onToggleAccelerator,
            onToggleThermal = onToggleThermal,
            onToggleFlash = onToggleFlash,
            onToggleVisloc = onToggleVisloc,
            onToggleRecord = onToggleRecord,
            onCycleRate = onCycleRate,
            onOpenDatasets = onOpenDatasets,
            onToggleDepthF2 = {
                onUpdateRadioSettings(radioSettings.copy(useDepthF2Raw = !radioSettings.useDepthF2Raw))
            },
            onToggleF3 = {
                onUpdateRadioSettings(radioSettings.copy(enableF3Refinement = !radioSettings.enableF3Refinement))
            },
            onToggleInvert180 = {
                onUpdateRadioSettings(radioSettings.copy(invertThermal180 = !radioSettings.invertThermal180))
            },
            onOpenCalibration = onOpenCalibration,
            onToggleMultiMode = onToggleMultiMode,
            onResetFitZoom = onResetFitZoom,
            onSelectColorMode = onSelectColorMode,
            onTriggerLoopViMMerge = onTriggerLoopViMMerge,
        )

        if (isVislocHudExpanded) {
            VislocHudCard(telemetry = vislocTelemetry)
        }
    }
}

@Composable
private fun FullscreenThermalOverlay(
    thermalManager: ThermalCameraManager,
    onExit: () -> Unit,
) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
            .zIndex(200f)
    ) {
        val liveThermal = thermalManager.liveThermalBitmap.value
        if (liveThermal != null) {
            Image(
                bitmap = liveThermal.asImageBitmap(),
                contentDescription = "Fullscreen Thermal Preview",
                contentScale = ContentScale.Fit,
                modifier = Modifier.fillMaxSize()
            )
        } else {
            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Text("Thermal Camera Connecting...", color = Color.White, fontFamily = FontFamily.Monospace)
            }
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(16.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "THERMAL LIVE • ${thermalManager.getTemperatureInfo()}",
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace,
                color = Color(0xFFFF9800),
                fontWeight = FontWeight.Bold,
                modifier = Modifier
                    .background(Color.Black.copy(alpha = 0.75f), RoundedCornerShape(4.dp))
                    .padding(horizontal = 8.dp, vertical = 4.dp)
            )
            IconButton(
                onClick = onExit,
                modifier = Modifier
                    .size(36.dp)
                    .background(Color.Black.copy(alpha = 0.75f), CircleShape)
            ) {
                FullscreenExitIcon(color = Color.White)
            }
        }
    }
}

@Composable
private fun FloatingCameraPipSection(
    context: Context,
    lifecycleOwner: androidx.lifecycle.LifecycleOwner,
    cameraExecutor: java.util.concurrent.ExecutorService,
    hasCameraPermission: Boolean,
    isThermalEnabled: Boolean,
    isFlashlightOn: Boolean,
    isCalibrationMode: Boolean,
    fullscreenMode: FullscreenMode,
    activeCalibration: ThermalCalibration,
    thermalManager: ThermalCameraManager,
    interpreter: MogeInterpreter?,
    isContinuousScanning: Boolean,
    shouldTakeSnapshot: AtomicBoolean,
    datasetRecorder: DatasetRecorder,
    captureRateRef: java.util.concurrent.atomic.AtomicReference<DatasetCaptureRate>,
    isRecordDatasetModeActive: AtomicBoolean,
    capturedThermalSnapshotRef: java.util.concurrent.atomic.AtomicReference<ThermalFrameSnapshot?>,
    rotationMatrix: FloatArray,
    firstFrameRotationMatrix: FloatArray,
    captureRotationMatrix: FloatArray,
    radioSettingsRef: java.util.concurrent.atomic.AtomicReference<RadiometricAlignmentSettings>,
    activeCalibrationRef: java.util.concurrent.atomic.AtomicReference<ThermalCalibration>,
    isMultiModeSnapshot: AtomicBoolean,
    vislocEngine: VislocSensorEngine,
    accumulator: PointCloudAccumulator,
    rgbAccumulator: PointCloudAccumulator,
    thermalAccumulator: PointCloudAccumulator,
    multiFrameBufferLock: Any,
    multiFrameBitmaps: ArrayList<Bitmap>,
    multiFrameRawTemps: ArrayList<FloatArray?>,
    currentLatitude: Double?,
    currentLongitude: Double?,
    onRequestPermissions: () -> Unit,
    onCalibrationSaved: (ThermalCalibration) -> Unit,
    onCalibrationDismissed: () -> Unit,
    onExpandFullscreenThermal: () -> Unit,
    onToggleFullscreenCamera: () -> Unit,
    onCameraBound: (androidx.camera.core.Camera?) -> Unit,
    onStatusText: (String) -> Unit,
    onProcessingChanged: (Boolean) -> Unit,
    onBufferedCountChanged: (Int) -> Unit,
    onCaptureApplied: (CaptureUiUpdate) -> Unit,
    modifier: Modifier = Modifier,
) {
    var pipOffset by remember { mutableStateOf(Offset(0f, 0f)) }
    var pipSizeMultiplier by remember { mutableStateOf(1f) }
    val cardWidth = (115 * pipSizeMultiplier).dp
    val cardHeight = (145 * pipSizeMultiplier).dp

    val latestInterpreter by rememberUpdatedState(interpreter)
    val latestContinuousScanning by rememberUpdatedState(isContinuousScanning)
    val latestThermalEnabled by rememberUpdatedState(isThermalEnabled)
    val latestFlashlightOn by rememberUpdatedState(isFlashlightOn)
    val latestLatitude by rememberUpdatedState(currentLatitude)
    val latestLongitude by rememberUpdatedState(currentLongitude)
    val latestOnCameraBound by rememberUpdatedState(onCameraBound)
    val latestOnStatusText by rememberUpdatedState(onStatusText)
    val latestOnProcessingChanged by rememberUpdatedState(onProcessingChanged)
    val latestOnBufferedCountChanged by rememberUpdatedState(onBufferedCountChanged)
    val latestOnCaptureApplied by rememberUpdatedState(onCaptureApplied)

    Column(
        modifier = modifier
            .offset { IntOffset(pipOffset.x.roundToInt(), pipOffset.y.roundToInt()) }
            .padding(bottom = (LocalConfiguration.current.screenHeightDp * 0.2f).dp + 16.dp, end = 16.dp)
            .pointerInput(Unit) {
                detectTransformGestures { _, pan, zoom, _ ->
                    pipOffset += pan
                    pipSizeMultiplier = (pipSizeMultiplier * zoom).coerceIn(0.5f, 3.0f)
                }
            },
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        if (isThermalEnabled && fullscreenMode != FullscreenMode.THERMAL) {
            Box(
                modifier = Modifier
                    .size(width = cardWidth, height = cardHeight)
                    .shadow(6.dp, RoundedCornerShape(14.dp))
                    .clip(RoundedCornerShape(14.dp))
                    .background(Color(0xFF141414))
                    .border(2.dp, Color.White, RoundedCornerShape(14.dp))
            ) {
                val liveThermal = thermalManager.liveThermalBitmap.value
                if (liveThermal != null) {
                    Image(
                        bitmap = liveThermal.asImageBitmap(),
                        contentDescription = "Thermal Camera Live Feed",
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxSize()
                    )
                } else {
                    Box(
                        modifier = Modifier.fillMaxSize(),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = "Thermal\nConnecting...",
                            fontSize = 9.sp,
                            fontFamily = FontFamily.Monospace,
                            color = Color(0xFFFFB74D),
                            textAlign = TextAlign.Center
                        )
                    }
                }

                IconButton(
                    onClick = onExpandFullscreenThermal,
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(6.dp)
                        .size(26.dp)
                        .background(Color.Black.copy(alpha = 0.7f), CircleShape)
                ) {
                    FullscreenExpandIcon(color = Color.White)
                }

                val tempBadge = if (thermalManager.getTemperatureInfo().isNotEmpty()) {
                    "IR • ${thermalManager.getTemperatureInfo()}"
                } else {
                    "THERMAL"
                }
                Text(
                    text = tempBadge,
                    fontSize = 7.sp,
                    fontFamily = FontFamily.Monospace,
                    color = Color(0xFFFF9800),
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier
                        .align(Alignment.BottomStart)
                        .padding(4.dp)
                        .background(Color.Black.copy(alpha = 0.75f), RoundedCornerShape(2.dp))
                        .padding(horizontal = 3.dp, vertical = 1.dp)
                )
            }
        }

        val isCameraFullscreen = (fullscreenMode == FullscreenMode.CAMERA) || isCalibrationMode
        Box(
            modifier = if (isCameraFullscreen) {
                Modifier
                    .fillMaxSize()
                    .zIndex(if (isCalibrationMode) 300f else 200f)
                    .background(Color.Black)
            } else {
                Modifier
                    .size(width = cardWidth, height = cardHeight)
                    .shadow(6.dp, RoundedCornerShape(14.dp))
                    .clip(RoundedCornerShape(14.dp))
                    .background(Color.Black)
                    .border(2.dp, Color.White, RoundedCornerShape(14.dp))
            }
        ) {
            var previewViewRef by remember { mutableStateOf<PreviewView?>(null) }

            LaunchedEffect(hasCameraPermission, previewViewRef) {
                val pv = previewViewRef ?: return@LaunchedEffect
                if (!hasCameraPermission) return@LaunchedEffect

                val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
                cameraProviderFuture.addListener({
                    val cameraProvider = cameraProviderFuture.get()

                    val preview = Preview.Builder().build().also {
                        it.setSurfaceProvider(pv.surfaceProvider)
                    }

                    val imageAnalyzer = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .build()
                        .also { analyzer ->
                            analyzer.setAnalyzer(cameraExecutor) { imageProxy ->
                                processCameraAnalyzerFrame(
                                    context = context,
                                    imageProxy = imageProxy,
                                    isContinuousScanning = latestContinuousScanning,
                                    shouldTakeSnapshot = shouldTakeSnapshot,
                                    datasetRecorder = datasetRecorder,
                                    captureRateRef = captureRateRef,
                                    isRecordDatasetModeActive = isRecordDatasetModeActive,
                                    isThermalEnabled = latestThermalEnabled,
                                    thermalManager = thermalManager,
                                    capturedThermalSnapshotRef = capturedThermalSnapshotRef,
                                    rotationMatrix = rotationMatrix,
                                    firstFrameRotationMatrix = firstFrameRotationMatrix,
                                    captureRotationMatrix = captureRotationMatrix,
                                    currentInterpreter = latestInterpreter,
                                    radioSettingsRef = radioSettingsRef,
                                    activeCalibrationRef = activeCalibrationRef,
                                    isMultiModeSnapshot = isMultiModeSnapshot,
                                    vislocEngine = vislocEngine,
                                    accumulator = accumulator,
                                    rgbAccumulator = rgbAccumulator,
                                    thermalAccumulator = thermalAccumulator,
                                    multiFrameBufferLock = multiFrameBufferLock,
                                    multiFrameBitmaps = multiFrameBitmaps,
                                    multiFrameRawTemps = multiFrameRawTemps,
                                    latitude = latestLatitude,
                                    longitude = latestLongitude,
                                    onProcessingChanged = { latestOnProcessingChanged(it) },
                                    onBufferedCountChanged = { latestOnBufferedCountChanged(it) },
                                    onCaptureApplied = { latestOnCaptureApplied(it) },
                                )
                            }
                        }

                    val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
                    try {
                        cameraProvider.unbindAll()
                        val camera = cameraProvider.bindToLifecycle(
                            lifecycleOwner,
                            cameraSelector,
                            preview,
                            imageAnalyzer
                        )
                        latestOnCameraBound(camera)
                        camera.cameraControl.enableTorch(latestFlashlightOn)
                        if (latestInterpreter?.isReady == true) {
                            latestOnStatusText("Scanning")
                        }
                    } catch (exc: Exception) {
                        Log.e("CameraX", "Use case binding failed", exc)
                        latestOnStatusText("Camera error")
                    }
                }, ContextCompat.getMainExecutor(context))
            }

            AndroidView(
                factory = { ctx ->
                    PreviewView(ctx).apply {
                        scaleType = PreviewView.ScaleType.FILL_CENTER
                        previewViewRef = this
                    }
                },
                modifier = Modifier.fillMaxSize()
            )

            if (!hasCameraPermission) {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(Color.Black.copy(alpha = 0.85f))
                        .clickable { onRequestPermissions() }
                        .padding(8.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = "Tap to allow\nCamera",
                        fontSize = 9.sp,
                        fontFamily = FontFamily.Monospace,
                        color = Color.White,
                        textAlign = TextAlign.Center
                    )
                }
            }

            if (isCalibrationMode) {
                ThermalCalibrationInteractiveOverlay(
                    liveThermalBitmap = thermalManager.liveThermalBitmap.value,
                    initialCalibration = activeCalibration,
                    onSaveAndClose = onCalibrationSaved,
                    onClose = onCalibrationDismissed,
                )
            } else {
                IconButton(
                    onClick = onToggleFullscreenCamera,
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(if (isCameraFullscreen) 16.dp else 6.dp)
                        .size(if (isCameraFullscreen) 36.dp else 26.dp)
                        .background(Color.Black.copy(alpha = 0.7f), CircleShape)
                ) {
                    if (isCameraFullscreen) {
                        FullscreenExitIcon(color = Color.White)
                    } else {
                        FullscreenExpandIcon(color = Color.White)
                    }
                }

                Text(
                    text = "LIVE",
                    fontSize = 8.sp,
                    fontFamily = FontFamily.Monospace,
                    color = Color.Red,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier
                        .align(Alignment.BottomStart)
                        .padding(4.dp)
                        .background(Color.Black.copy(alpha = 0.6f), RoundedCornerShape(2.dp))
                        .padding(horizontal = 4.dp, vertical = 2.dp)
                )
            }
        }
    }
}

private fun processCameraAnalyzerFrame(
    context: Context,
    imageProxy: ImageProxy,
    isContinuousScanning: Boolean,
    shouldTakeSnapshot: AtomicBoolean,
    datasetRecorder: DatasetRecorder,
    captureRateRef: java.util.concurrent.atomic.AtomicReference<DatasetCaptureRate>,
    isRecordDatasetModeActive: AtomicBoolean,
    isThermalEnabled: Boolean,
    thermalManager: ThermalCameraManager,
    capturedThermalSnapshotRef: java.util.concurrent.atomic.AtomicReference<ThermalFrameSnapshot?>,
    rotationMatrix: FloatArray,
    firstFrameRotationMatrix: FloatArray,
    captureRotationMatrix: FloatArray,
    currentInterpreter: MogeInterpreter?,
    radioSettingsRef: java.util.concurrent.atomic.AtomicReference<RadiometricAlignmentSettings>,
    activeCalibrationRef: java.util.concurrent.atomic.AtomicReference<ThermalCalibration>,
    isMultiModeSnapshot: AtomicBoolean,
    vislocEngine: VislocSensorEngine,
    accumulator: PointCloudAccumulator,
    rgbAccumulator: PointCloudAccumulator,
    thermalAccumulator: PointCloudAccumulator,
    multiFrameBufferLock: Any,
    multiFrameBitmaps: ArrayList<Bitmap>,
    multiFrameRawTemps: ArrayList<FloatArray?>,
    latitude: Double?,
    longitude: Double?,
    onProcessingChanged: (Boolean) -> Unit,
    onBufferedCountChanged: (Int) -> Unit,
    onCaptureApplied: (CaptureUiUpdate) -> Unit,
) {
    val mainHandler = Handler(Looper.getMainLooper())
    try {
        val curCaptureRate = captureRateRef.get()
        val isBurstRec = datasetRecorder.isRecording() && curCaptureRate != DatasetCaptureRate.MANUAL
        if (isBurstRec || isContinuousScanning || shouldTakeSnapshot.compareAndSet(true, false)) {
            val tStartMs = System.currentTimeMillis()
            val ts = tStartMs
            val thermalSnapshot = if (isThermalEnabled) {
                thermalManager.captureSnapshot() ?: capturedThermalSnapshotRef.getAndSet(null)
            } else null
            val syncSkewMs = thermalSnapshot?.let { kotlin.math.abs(ts - it.timestampMs) } ?: -1L

            val width = imageProxy.width
            val height = imageProxy.height
            val plane = imageProxy.planes[0]
            val buffer = plane.buffer
            buffer.rewind()
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride

            val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            if (rowStride == width * pixelStride) {
                bitmap.copyPixelsFromBuffer(buffer)
            } else {
                val packed = ByteBuffer.allocate(width * height * 4)
                val rowBytes = ByteArray(width * 4)
                for (row in 0 until height) {
                    buffer.position(row * rowStride)
                    buffer.get(rowBytes, 0, width * 4)
                    packed.put(rowBytes)
                }
                packed.rewind()
                bitmap.copyPixelsFromBuffer(packed)
            }

            val rotation = imageProxy.imageInfo.rotationDegrees
            val rotatedBitmap = if (rotation != 0) {
                val matrix = android.graphics.Matrix().apply { postRotate(rotation.toFloat()) }
                Bitmap.createBitmap(bitmap, 0, 0, width, height, matrix, true)
            } else {
                bitmap
            }

            if (datasetRecorder.isRecording() || isRecordDatasetModeActive.get()) {
                val rLive = synchronized(rotationMatrix) { rotationMatrix.clone() }
                val rRelLive = computeLiveRelativeRotation(rLive, firstFrameRotationMatrix)
                datasetRecorder.offerFrame(
                    rgbBitmap = rotatedBitmap,
                    thermalSnapshot = thermalSnapshot,
                    rotRel3x3 = rRelLive,
                    minC = thermalManager.getMinTempC(),
                    centerC = thermalManager.getCenterTempC(),
                    maxC = thermalManager.getMaxTempC(),
                    forceAccept = curCaptureRate == DatasetCaptureRate.MANUAL,
                )
                mainHandler.post { onProcessingChanged(false) }
            } else {
                saveSnapshotBitmap(context, rotatedBitmap, "moge_rgb_$ts.png")
                val capturedThermalBmp = thermalSnapshot?.previewBitmap
                val capturedThermalRaw = thermalSnapshot?.rawU16
                if (capturedThermalBmp != null) {
                    saveSnapshotBitmap(context, capturedThermalBmp, "moge_thermal_$ts.png")
                }
                if (capturedThermalRaw != null) {
                    saveSnapshotRaw(context, capturedThermalRaw, "moge_thermal_$ts.raw")
                }

                val rCurrent = if (isContinuousScanning) {
                    synchronized(rotationMatrix) { rotationMatrix.clone() }
                } else {
                    synchronized(captureRotationMatrix) { captureRotationMatrix.clone() }
                }
                val rRel = computeLiveRelativeRotation(rCurrent, firstFrameRotationMatrix)

                if (currentInterpreter != null && currentInterpreter.isReady) {
                    Log.d("Analyzer", "Running inference: setting isProcessingFrame = true")
                    mainHandler.post { onProcessingChanged(true) }

                    val activeRadio = radioSettingsRef.get()
                    val orientedRgb = MogeInterpreter.orientRgbToCalibratedLandscape(
                        rotatedBitmap,
                        rotatePortraitCcw = activeRadio.rotatePortraitRgbCcw,
                    )
                    val tInferStartMs = System.currentTimeMillis()
                    val dense = currentInterpreter.runDenseInference(orientedRgb)
                    val tInferMs = System.currentTimeMillis() - tInferStartMs
                    val activeAccelNow = currentInterpreter.activeAccelerator

                    if (dense != null) {
                        val tAlignStartMs = System.currentTimeMillis()
                        val unproj = ThermalGeometryEngine.safeUnprojectMoGeGltf(
                            points = dense.pointsRaw,
                            normal = dense.normals,
                            mask = dense.mask,
                            metricScale = dense.metricScale,
                            rgbU8 = dense.rgbU8,
                            h = dense.outHeight,
                            w = dense.outWidth,
                            alreadyMetric = dense.alreadyMetric,
                        )
                        val rawTempC = if (capturedThermalRaw != null) {
                            runCatching { ThermalGeometryEngine.parseRawThermalShorts(capturedThermalRaw).tempC }.getOrNull()
                        } else null

                        val accumulate = isContinuousScanning || isMultiModeSnapshot.get()
                        val previewStride = if (accumulate) 4 else 2
                        val wasRotatedCcw = orientedRgb !== rotatedBitmap

                        val sv = if (activeRadio.useDepthF2Raw || rawTempC == null) {
                            ThermalGeometryEngine.projectSingleViewThermal(
                                view = unproj,
                                rawTempC = rawTempC,
                                stride = previewStride,
                                enableF3 = activeRadio.enableF3Refinement,
                                rgbCalib = activeRadio.rgbCalib,
                                baseCalib = activeRadio.depthF2,
                                invertThermal180 = activeRadio.invertThermal180,
                            )
                        } else {
                            val rawCal = activeCalibrationRef.get()
                            val effectiveCal = if (wasRotatedCcw) {
                                ThermalCalibrationManager.rotateQuadCcw90(rawCal)
                            } else {
                                rawCal
                            }
                            ThermalGeometryEngine.projectSingleViewPreAlignedQuadRaw(
                                view = unproj,
                                rawTempC = rawTempC,
                                cornerA = effectiveCal.cornerA,
                                cornerB = effectiveCal.cornerB,
                                cornerC = effectiveCal.cornerC,
                                cornerD = effectiveCal.cornerD,
                                rotDeg = (effectiveCal.thermalRotationDegrees + 90) % 360,
                                flipH = effectiveCal.isFlippedHorizontally,
                                stride = previewStride,
                                invert180 = activeRadio.invertThermal180,
                            )
                        }

                        if (rawTempC != null) {
                            sv.preAlignedThermal?.let { pre ->
                                val alignedBmp = ThermalCalibrationManager.rgbU8ToBitmap(
                                    pre.rectRgbU8,
                                    pre.width,
                                    pre.height,
                                )
                                saveSnapshotBitmap(context, alignedBmp, "moge_thermal_aligned_$ts.png")
                            }
                            val fused2DBmp = ThermalCalibrationManager.rgbU8ToBitmap(
                                sv.fused2DRgbU8,
                                dense.outWidth,
                                dense.outHeight,
                            )
                            saveSnapshotBitmap(context, fused2DBmp, "moge_fused_$ts.png")
                        }
                        val tAlignMs = System.currentTimeMillis() - tAlignStartMs

                        val kltBmp = MogeInterpreter.cropResizeToExactSize(
                            orientedRgb,
                            dense.outWidth,
                            dense.outHeight,
                        )
                        val kfState = vislocEngine.processKeyframeCapture(
                            rgbBitmap = kltBmp,
                            rawPositions = sv.rawCvPositions,
                            rRelWorld = rRel,
                        )

                        val glPositions = sv.glPositions.clone()
                        val thPositions = sv.thermalOnlyPositions.clone()
                        if (accumulate) {
                            val s = kfState.scaleFactor
                            val tx = kfState.pWb[0]
                            val ty = kfState.pWb[1]
                            val tz = kfState.pWb[2]
                            for (j in 0 until glPositions.size / 3) {
                                rotatePoint3x3(glPositions, j * 3, rRel)
                                glPositions[j * 3] = glPositions[j * 3] * s + tx
                                glPositions[j * 3 + 1] = glPositions[j * 3 + 1] * s + ty
                                glPositions[j * 3 + 2] = glPositions[j * 3 + 2] * s + tz
                            }
                            for (j in 0 until thPositions.size / 3) {
                                rotatePoint3x3(thPositions, j * 3, rRel)
                                thPositions[j * 3] = thPositions[j * 3] * s + tx
                                thPositions[j * 3 + 1] = thPositions[j * 3 + 1] * s + ty
                                thPositions[j * 3 + 2] = thPositions[j * 3 + 2] * s + tz
                            }
                        }

                        accumulator.addFrame(glPositions, sv.fusedColorsFloat, accumulate)
                        rgbAccumulator.addFrame(glPositions, sv.rgbColorsFloat, accumulate)
                        thermalAccumulator.addFrame(thPositions, sv.thermalOnlyColorsFloat, accumulate)

                        val mergedFused = accumulator.getPositionsAndColors()
                        val mergedRgb = rgbAccumulator.getPositionsAndColors()
                        val mergedThermal = thermalAccumulator.getPositionsAndColors()

                        if (!isContinuousScanning && isMultiModeSnapshot.get()) {
                            val countNow = synchronized(multiFrameBufferLock) {
                                if (multiFrameBitmaps.size >= 16) {
                                    multiFrameBitmaps.removeAt(0)
                                    multiFrameRawTemps.removeAt(0)
                                }
                                multiFrameBitmaps.add(orientedRgb.copy(Bitmap.Config.ARGB_8888, false))
                                multiFrameRawTemps.add(rawTempC)
                                multiFrameBitmaps.size
                            }
                            mainHandler.post { onBufferedCountChanged(countNow) }
                        }

                        val triple = if (!accumulate) {
                            val m = sv.mesh
                            val glbFused = ThermalGeometryEngine.exportMeshToGlb(
                                m.positions, m.colorsFusedU8, m.indicesRgb, m.normals,
                                nodeName = "MoGe2FusedMesh", latitude = latitude, longitude = longitude,
                            )
                            val glbRgb = ThermalGeometryEngine.exportMeshToGlb(
                                m.positions, m.colorsRgbU8, m.indicesRgb, m.normals,
                                nodeName = "MoGe2RgbMesh", latitude = latitude, longitude = longitude,
                            )
                            val glbThermal = if (m.thOnlyIndices.isNotEmpty()) {
                                ThermalGeometryEngine.exportMeshToGlb(
                                    m.thOnlyPositions, m.thOnlyColorsU8, m.thOnlyIndices, m.thOnlyNormals,
                                    nodeName = "MoGe2ThermalOnlyMesh", latitude = latitude, longitude = longitude,
                                )
                            } else null
                            val plyBytes = if (rawTempC != null) {
                                ThermalGeometryEngine.exportRadiometricPly(
                                    m.positions, m.colorsThermalU8, m.tempC,
                                    latitude = latitude, longitude = longitude,
                                )
                            } else null

                            saveSnapshotGlb(context, glbFused, "moge_scan_${ts}_fused.glb")
                            saveSnapshotGlb(context, glbRgb, "moge_scan_${ts}_rgb.glb")
                            if (glbThermal != null) {
                                saveSnapshotGlb(context, glbThermal, "moge_scan_${ts}_thermal.glb")
                            }
                            if (plyBytes != null) {
                                saveSnapshotBinary(context, plyBytes, "moge_scan_${ts}_radiometric.ply")
                            }
                            saveSnapshotText(context, vislocEngine.viBundleAdjuster.exportTumTrajectory(), "visloc_trajectory_${ts}.tum")

                            TripleReconstructionResult(
                                fused = mergedFused,
                                rgb = mergedRgb,
                                thermal = mergedThermal,
                                fusedGlb = glbFused,
                                rgbGlb = glbRgb,
                                thermalGlb = glbThermal,
                                radiometricPly = plyBytes,
                                summaryText = if (rawTempC != null) {
                                    "Cov ${m.stats.coveragePct}% • ${m.stats.tLo}..${m.stats.tHi}°C"
                                } else null,
                            )
                        } else {
                            if (!isContinuousScanning) {
                                saveSnapshotGlb(context, exportGlb(mergedFused.first, mergedFused.second, latitude, longitude), "moge_scan_${ts}_fused.glb")
                                saveSnapshotGlb(context, exportGlb(mergedRgb.first, mergedRgb.second, latitude, longitude), "moge_scan_${ts}_rgb.glb")
                                if (mergedThermal.first.isNotEmpty()) {
                                    saveSnapshotGlb(context, exportGlb(mergedThermal.first, mergedThermal.second, latitude, longitude), "moge_scan_${ts}_thermal.glb")
                                }
                                saveSnapshotText(context, vislocEngine.viBundleAdjuster.exportTumTrajectory(), "visloc_trajectory_${ts}.tum")
                            }
                            TripleReconstructionResult(
                                fused = mergedFused,
                                rgb = mergedRgb,
                                thermal = mergedThermal,
                            )
                        }

                        val tTotalMs = System.currentTimeMillis() - tStartMs
                        Log.i(
                            "Analyzer",
                            "Capture timing: infer=${tInferMs}ms, align=${tAlignMs}ms, total=${tTotalMs}ms, syncSkew=${syncSkewMs}ms, accel=$activeAccelNow"
                        )
                        mainHandler.post {
                            onCaptureApplied(
                                CaptureUiUpdate(
                                    activeAccelerator = activeAccelNow,
                                    inferenceDurationSec = tTotalMs / 1000f,
                                    triple = triple,
                                    autoFit = !accumulate,
                                )
                            )
                        }
                    }
                    Log.d("Analyzer", "Finished inference: setting isProcessingFrame = false")
                    mainHandler.post { onProcessingChanged(false) }
                } else {
                    Log.d("Analyzer", "Model not ready: setting isProcessingFrame = false")
                    mainHandler.post { onProcessingChanged(false) }
                }
            }
        } else {
            mainHandler.post { onProcessingChanged(false) }
        }
    } catch (e: Exception) {
        Log.e("Analyzer", "Frame analysis failed", e)
        mainHandler.post { onProcessingChanged(false) }
    } finally {
        imageProxy.close()
    }
}

private fun computeLiveRelativeRotation(
    rCurrent: FloatArray,
    firstFrameRotationMatrix: FloatArray,
): FloatArray {
    val r0 = synchronized(firstFrameRotationMatrix) { firstFrameRotationMatrix.clone() }
    val r0Valid = (r0[0] * r0[0] + r0[4] * r0[4] + r0[8] * r0[8]) > 0.1f
    return if (r0Valid) {
        multiply3x3(transpose3x3(r0), rCurrent)
    } else {
        synchronized(firstFrameRotationMatrix) {
            System.arraycopy(rCurrent, 0, firstFrameRotationMatrix, 0, 9)
        }
        floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
    }
}

@Composable
private fun ScannerBottomActionBar(
    isProcessingFrame: Boolean,
    inferenceTimeMs: Long,
    onExportPly: () -> Unit,
    onExportGlb: () -> Unit,
    onShutterClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .fillMaxHeight(0.18f)
            .background(Color.Transparent)
            .padding(horizontal = 16.dp, vertical = 16.dp),
        horizontalArrangement = Arrangement.spacedBy(12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            contentAlignment = Alignment.Center,
            modifier = Modifier
                .weight(1f)
                .fillMaxHeight()
                .shadow(2.dp, RoundedCornerShape(16.dp))
                .clip(RoundedCornerShape(16.dp))
                .background(Color.White)
                .border(1.5.dp, Color.Black, RoundedCornerShape(16.dp))
                .clickable(onClick = onExportPly)
        ) {
            Text(
                text = "ply",
                fontFamily = FontFamily.Monospace,
                fontSize = 16.sp,
                color = Color.Black,
                fontWeight = FontWeight.Bold
            )
        }

        Box(
            contentAlignment = Alignment.Center,
            modifier = Modifier
                .weight(1f)
                .fillMaxHeight()
                .shadow(2.dp, RoundedCornerShape(16.dp))
                .clip(RoundedCornerShape(16.dp))
                .background(Color.White)
                .border(1.5.dp, Color.Black, RoundedCornerShape(16.dp))
                .clickable(onClick = onExportGlb)
        ) {
            Text(
                text = "glb",
                fontFamily = FontFamily.Monospace,
                fontSize = 16.sp,
                color = Color.Black,
                fontWeight = FontWeight.Bold
            )
        }

        Box(
            contentAlignment = Alignment.Center,
            modifier = Modifier
                .weight(1f)
                .fillMaxHeight()
                .shadow(2.dp, RoundedCornerShape(16.dp))
                .clip(RoundedCornerShape(16.dp))
                .background(Color.White)
                .then(
                    if (isProcessingFrame) {
                        Modifier.drawBehind {
                            val stroke = Stroke(
                                width = 3.dp.toPx(),
                                pathEffect = PathEffect.dashPathEffect(floatArrayOf(15f, 10f), 0f)
                            )
                            drawRoundRect(
                                color = Color.Red,
                                style = stroke,
                                cornerRadius = CornerRadius(16.dp.toPx(), 16.dp.toPx())
                            )
                        }
                    } else {
                        Modifier.border(1.5.dp, Color.Black, RoundedCornerShape(16.dp))
                    }
                )
                .clickable(enabled = !isProcessingFrame, onClick = onShutterClick)
        ) {
            if (isProcessingFrame) {
                Text(
                    text = String.format("%.1fs", inferenceTimeMs / 1000f),
                    fontSize = 14.sp,
                    fontFamily = FontFamily.Monospace,
                    color = Color.Red,
                    fontWeight = FontWeight.Bold
                )
            } else {
                Icon(
                    imageVector = Icons.Default.CameraAlt,
                    contentDescription = "Capture Snapshot",
                    tint = Color.Black,
                    modifier = Modifier.size(28.dp)
                )
            }
        }
    }
}

private fun handleExportPlyClick(
    context: Context,
    lastTripleResult: TripleReconstructionResult?,
    lastPositions: FloatArray?,
    lastColors: FloatArray?,
    latitude: Double?,
    longitude: Double?,
) {
    val plyFile = lastTripleResult?.radiometricPlyFile?.takeIf { it.isFile }
    val radioPly = if (plyFile == null) lastTripleResult?.readRadiometricPlyBytes() else null
    if (plyFile != null) {
        val ok = StreamingMeshExporter.copyFileToDownloads(
            context = context,
            sourceFile = plyFile,
            displayName = "moge_radiometric_${System.currentTimeMillis()}.ply",
            mimeType = "application/octet-stream",
        )
        val msg = if (ok) {
            "Radiometric PLY (temperature_c) saved to Downloads!"
        } else {
            "Failed to create PLY file."
        }
        Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
    } else if (radioPly != null) {
        try {
            val contentValues = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, "moge_radiometric_${System.currentTimeMillis()}.ply")
                put(MediaStore.MediaColumns.MIME_TYPE, "application/octet-stream")
                put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues)
            if (uri != null) {
                resolver.openOutputStream(uri)?.use { it.write(radioPly) }
                Toast.makeText(context, "Radiometric PLY (temperature_c) saved to Downloads!", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(context, "Failed to create PLY file.", Toast.LENGTH_SHORT).show()
            }
        } catch (e: Exception) {
            Toast.makeText(context, "Export error: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    } else if (lastPositions != null && lastColors != null) {
        try {
            val plyData = exportPly(lastPositions, lastColors, latitude, longitude)
            val contentValues = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, "moge_scan_${System.currentTimeMillis()}.ply")
                put(MediaStore.MediaColumns.MIME_TYPE, "application/octet-stream")
                put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues)
            if (uri != null) {
                resolver.openOutputStream(uri)?.use { outputStream ->
                    outputStream.write(plyData.toByteArray())
                }
                val gpsTag = if (latitude != null && longitude != null) " (GPS tagged)" else ""
                Toast.makeText(context, "PLY saved to Downloads!$gpsTag", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(context, "Failed to create PLY file.", Toast.LENGTH_SHORT).show()
            }
        } catch (e: Exception) {
            Toast.makeText(context, "Export error: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    } else {
        Toast.makeText(context, "No scan data available yet.", Toast.LENGTH_SHORT).show()
    }
}

private fun handleExportGlbClick(
    context: Context,
    lastTripleResult: TripleReconstructionResult?,
    lastPositions: FloatArray?,
    lastColors: FloatArray?,
    activeColorMode: PointCloudColorMode,
    latitude: Double?,
    longitude: Double?,
): ByteArray? {
    if (lastTripleResult != null) {
        return try {
            val ts = System.currentTimeMillis()
            val fusedFile = lastTripleResult.fusedGlbFile?.takeIf { it.isFile }
            if (fusedFile != null) {
                StreamingMeshExporter.copyFileToDownloads(context, fusedFile, "moge_scan_${ts}_fused.glb", "model/gltf-binary")
            } else {
                val glbFused = lastTripleResult.readGlbBytes(PointCloudColorMode.FUSED)
                    ?: exportGlb(lastTripleResult.fused.first, lastTripleResult.fused.second, latitude, longitude)
                saveSnapshotGlb(context, glbFused, "moge_scan_${ts}_fused.glb")
            }

            val rgbFile = lastTripleResult.rgbGlbFile?.takeIf { it.isFile }
            if (rgbFile != null) {
                StreamingMeshExporter.copyFileToDownloads(context, rgbFile, "moge_scan_${ts}_rgb.glb", "model/gltf-binary")
            } else {
                val glbRgb = lastTripleResult.readGlbBytes(PointCloudColorMode.RGB)
                    ?: exportGlb(lastTripleResult.rgb.first, lastTripleResult.rgb.second, latitude, longitude)
                saveSnapshotGlb(context, glbRgb, "moge_scan_${ts}_rgb.glb")
            }

            val thermalFile = lastTripleResult.thermalGlbFile?.takeIf { it.isFile }
            if (thermalFile != null) {
                StreamingMeshExporter.copyFileToDownloads(context, thermalFile, "moge_scan_${ts}_thermal.glb", "model/gltf-binary")
            } else {
                val glbThermal = lastTripleResult.readGlbBytes(PointCloudColorMode.THERMAL)
                    ?: if (lastTripleResult.thermal.first.isNotEmpty()) {
                        exportGlb(lastTripleResult.thermal.first, lastTripleResult.thermal.second, latitude, longitude)
                    } else {
                        null
                    }
                if (glbThermal != null) {
                    saveSnapshotGlb(context, glbThermal, "moge_scan_${ts}_thermal.glb")
                }
            }

            val activeGlb = selectModeGlbBytes(lastTripleResult, activeColorMode, latitude, longitude)
            val gpsTag = if (latitude != null && longitude != null) " (GPS tagged)" else ""
            Toast.makeText(context, "GLBs saved to Downloads!$gpsTag", Toast.LENGTH_SHORT).show()
            activeGlb
        } catch (e: Exception) {
            Toast.makeText(context, "Export error: ${e.message}", Toast.LENGTH_SHORT).show()
            null
        }
    } else if (lastPositions != null && lastColors != null) {
        return try {
            val glbData = exportGlb(lastPositions, lastColors, latitude, longitude)
            val contentValues = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, "moge_scan_${System.currentTimeMillis()}.glb")
                put(MediaStore.MediaColumns.MIME_TYPE, "model/gltf-binary")
                put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues)
            if (uri != null) {
                resolver.openOutputStream(uri)?.use { outputStream ->
                    outputStream.write(glbData)
                }
                val gpsTag = if (latitude != null && longitude != null) " (GPS tagged)" else ""
                Toast.makeText(context, "GLB saved to Downloads!$gpsTag", Toast.LENGTH_SHORT).show()
                glbData
            } else {
                Toast.makeText(context, "Failed to create GLB file.", Toast.LENGTH_SHORT).show()
                null
            }
        } catch (e: Exception) {
            Toast.makeText(context, "Export error: ${e.message}", Toast.LENGTH_SHORT).show()
            null
        }
    } else {
        Toast.makeText(context, "No scan data available yet.", Toast.LENGTH_SHORT).show()
        return null
    }
}

private fun handleShutterClick(
    context: Context,
    scope: kotlinx.coroutines.CoroutineScope,
    hasCameraPermission: Boolean,
    onRequestPermissions: () -> Unit,
    isRecordDatasetMode: Boolean,
    interpreter: MogeInterpreter?,
    modelLoadError: String?,
    onRetryModelLoad: () -> Unit,
    lastPositions: FloatArray?,
    lastColors: FloatArray?,
    lastTripleResult: TripleReconstructionResult?,
    isMultiMode: Boolean,
    isMultiModeSnapshot: AtomicBoolean,
    rotationMatrix: FloatArray,
    captureRotationMatrix: FloatArray,
    firstFrameRotationMatrix: FloatArray,
    hasFirstFrame: Boolean,
    onMarkFirstFrame: () -> Unit,
    renderer: GLPointRenderer,
    datasetRecorder: DatasetRecorder,
    captureRate: DatasetCaptureRate,
    activeCalibrationRef: java.util.concurrent.atomic.AtomicReference<ThermalCalibration>,
    radioSettingsRef: java.util.concurrent.atomic.AtomicReference<RadiometricAlignmentSettings>,
    isRecordDatasetModeActive: AtomicBoolean,
    onRecorderStats: (DatasetRecorderStats) -> Unit,
    isThermalEnabled: Boolean,
    thermalManager: ThermalCameraManager,
    capturedThermalSnapshotRef: java.util.concurrent.atomic.AtomicReference<ThermalFrameSnapshot?>,
    onThermalPreviewUpdated: (AndroidBitmap?) -> Unit,
    shouldTakeSnapshot: AtomicBoolean,
    onStartProcessing: () -> Unit,
    accumulator: PointCloudAccumulator,
    rgbAccumulator: PointCloudAccumulator,
    thermalAccumulator: PointCloudAccumulator,
    multiFrameBufferLock: Any,
    multiFrameBitmaps: ArrayList<Bitmap>,
    multiFrameRawTemps: ArrayList<FloatArray?>,
    onClearScanOutputs: () -> Unit,
    vislocEngine: VislocSensorEngine,
    latitude: Double?,
    longitude: Double?,
) {
    if (!hasCameraPermission) {
        onRequestPermissions()
        return
    }
    if (!isRecordDatasetMode && interpreter?.isReady != true) {
        if (modelLoadError != null) {
            onRetryModelLoad()
            Toast.makeText(context, "Retrying 3D AI model download...", Toast.LENGTH_SHORT).show()
        } else {
            Toast.makeText(context, "3D AI Model is still loading — check progress at top-left", Toast.LENGTH_SHORT).show()
        }
        return
    }

    isMultiModeSnapshot.set(isMultiMode)

    val rCur = synchronized(rotationMatrix) { rotationMatrix.clone() }
    synchronized(captureRotationMatrix) {
        System.arraycopy(rCur, 0, captureRotationMatrix, 0, 9)
    }

    if (!isMultiMode || !hasFirstFrame) {
        synchronized(firstFrameRotationMatrix) {
            System.arraycopy(rCur, 0, firstFrameRotationMatrix, 0, 9)
        }
        onMarkFirstFrame()

        val grav4x4 = FloatArray(16)
        grav4x4[0] = rCur[0]; grav4x4[1] = rCur[3]; grav4x4[2] = rCur[6]; grav4x4[3] = 0f
        grav4x4[4] = rCur[1]; grav4x4[5] = rCur[4]; grav4x4[6] = rCur[7]; grav4x4[7] = 0f
        grav4x4[8] = rCur[2]; grav4x4[9] = rCur[5]; grav4x4[10] = rCur[8]; grav4x4[11] = 0f
        grav4x4[12] = 0f; grav4x4[13] = 0f; grav4x4[14] = 0f; grav4x4[15] = 1f
        System.arraycopy(grav4x4, 0, renderer.gravityAlignMatrix, 0, 16)
    }

    if (isRecordDatasetMode && !datasetRecorder.isRecording()) {
        datasetRecorder.startSession(
            rate = captureRate,
            quadCalibration = activeCalibrationRef.get(),
            radioSettings = radioSettingsRef.get(),
        )
        isRecordDatasetModeActive.set(true)
        onRecorderStats(datasetRecorder.getStats())
    }

    if (isThermalEnabled) {
        onThermalPreviewUpdated(thermalManager.captureSnapshot()?.previewBitmap ?: thermalManager.captureFrame())
    } else {
        capturedThermalSnapshotRef.set(null)
    }

    shouldTakeSnapshot.set(true)
    onStartProcessing()

    if (!isMultiMode && !isRecordDatasetMode) {
        accumulator.clear()
        rgbAccumulator.clear()
        thermalAccumulator.clear()
        synchronized(multiFrameBufferLock) {
            multiFrameBitmaps.clear()
            multiFrameRawTemps.clear()
        }
        vislocEngine.resetSession()
        renderer.updatePoints(FloatArray(0), FloatArray(0))
        onClearScanOutputs()

        val preGlbFile = lastTripleResult?.fusedGlbFile?.takeIf { it.isFile }
        val preTriple = lastTripleResult
        if (preGlbFile != null || preTriple != null || (lastPositions != null && lastColors != null)) {
            scope.launch(Dispatchers.IO) {
                try {
                    val fileName = "moge_scan_${System.currentTimeMillis()}.glb"
                    val gpsTag = if (latitude != null && longitude != null) " (GPS tagged)" else ""
                    val saved = if (preGlbFile != null && preGlbFile.isFile) {
                        StreamingMeshExporter.copyFileToDownloads(context, preGlbFile, fileName, "model/gltf-binary")
                    } else {
                        val glbData = preTriple?.readGlbBytes(PointCloudColorMode.FUSED)
                            ?: if (preTriple != null) {
                                exportGlb(preTriple.fused.first, preTriple.fused.second, latitude, longitude)
                            } else {
                                exportGlb(lastPositions!!, lastColors!!, latitude, longitude)
                            }
                        val contentValues = ContentValues().apply {
                            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
                            put(MediaStore.MediaColumns.MIME_TYPE, "model/gltf-binary")
                            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                        }
                        val resolver = context.contentResolver
                        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, contentValues)
                        if (uri != null) {
                            resolver.openOutputStream(uri)?.use { outputStream ->
                                outputStream.write(glbData)
                            }
                            true
                        } else {
                            false
                        }
                    }
                    if (saved) {
                        withContext(Dispatchers.Main) {
                            Toast.makeText(context, "Saved previous scan to GLB!$gpsTag", Toast.LENGTH_SHORT).show()
                        }
                    }
                } catch (e: Exception) {
                    Log.e("Shutter", "Auto-export GLB failed", e)
                }
            }
        }
    }
}

@Composable
private fun FilamentViewerOverlay(
    modelGlbBytes: ByteArray,
    lastTripleResult: TripleReconstructionResult?,
    activeColorMode: PointCloudColorMode,
    filamentViewerRef: MutableState<Filament3DViewer?>,
    onSelectColorMode: (PointCloudColorMode) -> Unit,
    onClose: () -> Unit,
) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFFF7F6F2))
    ) {
        AndroidView(
            factory = { ctx ->
                Filament3DViewer(ctx).apply {
                    filamentViewerRef.value = this
                    loadGlbData(modelGlbBytes)
                }
            },
            update = { viewer ->
                filamentViewerRef.value = viewer
                viewer.loadGlbData(modelGlbBytes)
            },
            modifier = Modifier.fillMaxSize()
        )

        FilamentOverlayTopBar(
            hasTripleResult = lastTripleResult != null,
            activeColorMode = activeColorMode,
            onSelectColorMode = onSelectColorMode,
            onFitZoom = {
                filamentViewerRef.value?.fitModelToViewport(0.85f)
            },
            onClose = onClose,
        )
    }
}

private fun exportPly(positions: FloatArray, colors: FloatArray, latitude: Double? = null, longitude: Double? = null): String {
    val sb = java.lang.StringBuilder()
    val numPoints = positions.size / 3
    sb.append("ply\n")
    sb.append("format ascii 1.0\n")
    if (latitude != null && longitude != null) {
        sb.append("comment gps_latitude: $latitude\n")
        sb.append("comment gps_longitude: $longitude\n")
    }
    sb.append("element vertex $numPoints\n")
    sb.append("property float x\n")
    sb.append("property float y\n")
    sb.append("property float z\n")
    sb.append("property uchar red\n")
    sb.append("property uchar green\n")
    sb.append("property uchar blue\n")
    sb.append("end_header\n")

    for (i in 0 until numPoints) {
        val px = positions[i * 3]
        val py = positions[i * 3 + 1]
        val pz = positions[i * 3 + 2]

        val r = (colors[i * 3] * 255).toInt().coerceIn(0, 255)
        val g = (colors[i * 3 + 1] * 255).toInt().coerceIn(0, 255)
        val b = (colors[i * 3 + 2] * 255).toInt().coerceIn(0, 255)

        sb.append("$px $py $pz $r $g $b\n")
    }
    return sb.toString()
}

fun exportGlb(positions: FloatArray, colors: FloatArray, latitude: Double? = null, longitude: Double? = null): ByteArray {
    val numPoints = positions.size / 3
    
    // Compute bounding box for POSITION accessor
    var minX = Float.MAX_VALUE; var maxX = -Float.MAX_VALUE
    var minY = Float.MAX_VALUE; var maxY = -Float.MAX_VALUE
    var minZ = Float.MAX_VALUE; var maxZ = -Float.MAX_VALUE
    for (i in 0 until numPoints) {
        val x = positions[i * 3]
        val y = positions[i * 3 + 1]
        val z = positions[i * 3 + 2]
        if (x < minX) minX = x; if (x > maxX) maxX = x
        if (y < minY) minY = y; if (y > maxY) maxY = y
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z
    }
    if (numPoints == 0) {
        minX = 0f; maxX = 0f
        minY = 0f; maxY = 0f
        minZ = 0f; maxZ = 0f
    }

    val binLength = numPoints * 24 // 12 bytes for pos, 12 bytes for col
    
    val gpsMetadata = if (latitude != null && longitude != null) {
        """,
      "extras": {
        "gps_latitude": $latitude,
        "gps_longitude": $longitude
      }"""
    } else {
        ""
    }

    val jsonStr = """
    {
      "asset": {
        "version": "2.0",
        "generator": "MoGe3DScanner"$gpsMetadata
      },
      "scene": 0,
      "scenes": [
        {
          "nodes": [0]
        }
      ],
      "nodes": [
        {
          "mesh": 0
        }
      ],
      "meshes": [
        {
          "primitives": [
            {
              "attributes": {
                "POSITION": 0,
                "COLOR_0": 1
              },
              "mode": 0
            }
          ]
        }
      ],
      "accessors": [
        {
          "bufferView": 0,
          "componentType": 5126,
          "count": $numPoints,
          "type": "VEC3",
          "min": [$minX, $minY, $minZ],
          "max": [$maxX, $maxY, $maxZ]
        },
        {
          "bufferView": 1,
          "componentType": 5126,
          "count": $numPoints,
          "type": "VEC3"
        }
      ],
      "bufferViews": [
        {
          "buffer": 0,
          "byteOffset": 0,
          "byteLength": ${numPoints * 12},
          "target": 34962
        },
        {
          "buffer": 0,
          "byteOffset": ${numPoints * 12},
          "byteLength": ${numPoints * 12},
          "target": 34962
        }
      ],
      "buffers": [
        {
          "byteLength": $binLength
        }
      ]
    }
    """.trimIndent()

    val jsonBytes = jsonStr.toByteArray(Charsets.UTF_8)
    val jsonPadding = (4 - (jsonBytes.size % 4)) % 4
    val paddedJsonLength = jsonBytes.size + jsonPadding

    val binPadding = (4 - (binLength % 4)) % 4
    val paddedBinLength = binLength + binPadding

    val totalLength = 12 + 8 + paddedJsonLength + 8 + paddedBinLength

    val buffer = ByteBuffer.allocate(totalLength).apply {
        order(ByteOrder.LITTLE_ENDIAN)
        
        // 1. GLB Header
        putInt(0x46546C67) // magic "glTF"
        putInt(2)          // version 2
        putInt(totalLength)
        
        // 2. Chunk 0: JSON
        putInt(paddedJsonLength)
        putInt(0x4E4F534A) // type "JSON"
        put(jsonBytes)
        for (i in 0 until jsonPadding) {
            put(0x20.toByte()) // space padding
        }

        // 3. Chunk 1: BIN
        putInt(paddedBinLength)
        putInt(0x004E4942) // type "BIN"
        
        // Write positions to BIN chunk
        for (i in 0 until numPoints) {
            putFloat(positions[i * 3])
            putFloat(positions[i * 3 + 1])
            putFloat(positions[i * 3 + 2])
        }
        // Write colors to BIN chunk
        for (i in 0 until numPoints) {
            putFloat(colors[i * 3])
            putFloat(colors[i * 3 + 1])
            putFloat(colors[i * 3 + 2])
        }
        
        // Padding for BIN chunk
        for (i in 0 until binPadding) {
            put(0.toByte())
        }
    }
    
    return buffer.array()
}

class PointCloudAccumulator {
    private val maxPoints = 150000
    private val positions = ArrayList<Float>()
    private val colors = ArrayList<Float>()

    @Synchronized
    fun addFrame(newPositions: FloatArray, newColors: FloatArray, accumulate: Boolean) {
        if (!accumulate) {
            positions.clear()
            colors.clear()
        }
        
        // Add new points
        for (i in newPositions.indices) {
            positions.add(newPositions[i])
        }
        for (i in newColors.indices) {
            colors.add(newColors[i])
        }
        
        // Trim if exceeds maxPoints
        val currentPoints = positions.size / 3
        if (currentPoints > maxPoints) {
            val pointsToRemove = currentPoints - maxPoints
            val elementsToRemove = pointsToRemove * 3
            if (elementsToRemove < positions.size) {
                // Remove elements from the beginning of the list (FIFO)
                positions.subList(0, elementsToRemove).clear()
                colors.subList(0, elementsToRemove).clear()
            }
        }
    }

    @Synchronized
    fun clear() {
        positions.clear()
        colors.clear()
    }

    @Synchronized
    fun getPositionsAndColors(): Pair<FloatArray, FloatArray> {
        val posArray = FloatArray(positions.size)
        val colArray = FloatArray(colors.size)
        for (i in positions.indices) {
            posArray[i] = positions[i]
        }
        for (i in colors.indices) {
            colArray[i] = colors[i]
        }
        return Pair(posArray, colArray)
    }
}

fun rotatePoint3x3(p: FloatArray, offset: Int, R: FloatArray) {
    val x = p[offset]
    val y = p[offset + 1]
    val z = p[offset + 2]
    p[offset]     = R[0] * x + R[1] * y + R[2] * z
    p[offset + 1] = R[3] * x + R[4] * y + R[5] * z
    p[offset + 2] = R[6] * x + R[7] * y + R[8] * z
}

private fun multiply3x3(A: FloatArray, B: FloatArray): FloatArray {
    val C = FloatArray(9)
    C[0] = A[0]*B[0] + A[1]*B[3] + A[2]*B[6]
    C[1] = A[0]*B[1] + A[1]*B[4] + A[2]*B[7]
    C[2] = A[0]*B[2] + A[1]*B[5] + A[2]*B[8]

    C[3] = A[3]*B[0] + A[4]*B[3] + A[5]*B[6]
    C[4] = A[3]*B[1] + A[4]*B[4] + A[5]*B[7]
    C[5] = A[3]*B[2] + A[4]*B[5] + A[5]*B[8]

    C[6] = A[6]*B[0] + A[7]*B[3] + A[8]*B[6]
    C[7] = A[6]*B[1] + A[7]*B[4] + A[8]*B[7]
    C[8] = A[6]*B[2] + A[7]*B[5] + A[8]*B[8]
    return C
}

private fun transpose3x3(A: FloatArray): FloatArray {
    val T = FloatArray(9)
    T[0] = A[0]; T[1] = A[3]; T[2] = A[6]
    T[3] = A[1]; T[4] = A[4]; T[5] = A[7]
    T[6] = A[2]; T[7] = A[5]; T[8] = A[8]
    return T
}

private fun getModelViewerHtml(base64Data: String): String {
    return """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=no">
            <script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/3.5.0/model-viewer.min.js"></script>
            <style>
                * { box-sizing: border-box; margin: 0; padding: 0; }
                body, html { width: 100%; height: 100%; overflow: hidden; background-color: #F7F6F2; }
                model-viewer {
                    width: 100%;
                    height: 100%;
                    --poster-color: transparent;
                    background-color: #F7F6F2;
                }
            </style>
        </head>
        <body>
            <model-viewer 
                id="mainViewer"
                src="data:model/gltf-binary;base64,$base64Data" 
                camera-controls 
                camera-orbit="0deg 75deg 105%"
                shadow-intensity="1" 
                interaction-prompt="auto"
                ar 
                ar-modes="scene-viewer webxr quick-look"
                alt="3D Reconstructed Model">
            </model-viewer>
        </body>
        </html>
    """.trimIndent()
}
