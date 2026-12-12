package com.example.moge3dscanner.ui.main

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale

private val AccentCyan = Color(0xFF00838F)
private val AccentGreen = Color(0xFF2E7D32)
private val AccentBlue = Color(0xFF1565C0)
private val AccentOrange = Color(0xFFE65100)
private val AccentAmber = Color(0xFFEF6C00)
private val AccentRed = Color(0xFFD32F2F)
private val AccentPurple = Color(0xFF6200EA)
private val AccentVisloc = Color(0xFF7C4DFF)
private val AccentGold = Color(0xFF956820)

/**
 * Tactile rounded pill chip used across the scanner HUD and 3D viewer bars.
 */
@Composable
fun ScannerPillButton(
    label: String,
    active: Boolean,
    accentColor: Color,
    enabled: Boolean = true,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    val shape = RoundedCornerShape(8.dp)
    val backgroundColor = when {
        !enabled -> Color.White.copy(alpha = 0.60f)
        active -> accentColor.copy(alpha = 0.16f)
        else -> Color.White.copy(alpha = 0.90f)
    }
    val borderColor = when {
        !enabled -> Color(0xFFD4D6DC)
        active -> accentColor
        else -> Color(0xFFD0D2D8)
    }
    val textColor = when {
        !enabled -> Color(0xFF9E9EA6)
        active -> accentColor
        else -> Color(0xFF34363D)
    }

    Box(
        contentAlignment = Alignment.Center,
        modifier = modifier
            .clip(shape)
            .background(backgroundColor, shape)
            .border(1.dp, borderColor, shape)
            .clickable(enabled = enabled, onClick = onClick)
            .padding(horizontal = 7.dp, vertical = 4.dp)
    ) {
        Text(
            text = label,
            fontFamily = FontFamily.Monospace,
            fontSize = 9.sp,
            fontWeight = FontWeight.Bold,
            color = textColor,
            maxLines = 1,
            softWrap = false,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

/**
 * Modular top HUD control panel extracted from MainScreen to keep composition compact
 * and prevent horizontal clipping on 720px-wide displays.
 */
@Composable
fun ScannerTopControlPanel(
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
    isVislocExpanded: Boolean,
    isRecording: Boolean,
    framesSaved: Int,
    rawThermalSaved: Int,
    actualFps: Float,
    elapsedSec: Float,
    captureRateLabel: String,
    useDepthF2Raw: Boolean,
    enableF3: Boolean,
    invertThermal180: Boolean,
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
    onToggleDepthF2: () -> Unit,
    onToggleF3: () -> Unit,
    onToggleInvert180: () -> Unit,
    onOpenCalibration: () -> Unit,
    onToggleMultiMode: () -> Unit,
    onResetFitZoom: () -> Unit,
    onSelectColorMode: (PointCloudColorMode) -> Unit,
    onTriggerLoopViMMerge: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val archBadge = when (modelArch) {
        MogeModelArch.MOGE2_VITS_480X640 -> "MoGe-2 480×640"
        MogeModelArch.MOGE3_672 -> "MoGe-3 672"
        MogeModelArch.MOGE2_LEGACY_518 -> "MoGe-2 518"
        null -> "3D POINT CLOUD"
    }
    val alignBadge = if (useDepthF2Raw) {
        if (enableF3) "F2+F3 RAW" else "F2 RAW"
    } else {
        "2D Quad"
    }
    val durationSuffix = if (lastInferenceDurationSec != null && lastInferenceDurationSec > 0f) {
        String.format(Locale.US, " • %.1fs", lastInferenceDurationSec)
    } else {
        ""
    }

    Column(
        modifier = modifier,
        verticalArrangement = Arrangement.spacedBy(5.dp),
    ) {
        Text(
            text = "$archBadge • $alignBadge • $statusText ($activeAccelerator)$durationSuffix",
            fontFamily = FontFamily.Monospace,
            fontSize = 8.5.sp,
            color = if (modelLoadError != null) AccentRed else Color(0xFF535358),
            modifier = if (modelLoadError != null) {
                Modifier.clickable(onClick = onRetryModelLoad)
            } else {
                Modifier
            }
        )

        // Row 1: Engine & Hardware
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(5.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
            itemVerticalAlignment = Alignment.CenterVertically,
        ) {
            val (accelLabel, accelAccent) = when (preferredAccelerator) {
                InferenceAccelerator.CPU_XNNPACK -> "⚡ CPU" to AccentOrange
                InferenceAccelerator.HYBRID_AUTO -> "⚙ Hybrid" to AccentCyan
                InferenceAccelerator.NNAPI_NPU -> "🧠 NPU" to AccentPurple
                InferenceAccelerator.GPU_OPENCL -> "🎮 GPU" to AccentBlue
            }
            ScannerPillButton(
                label = accelLabel,
                active = true,
                accentColor = accelAccent,
                onClick = onToggleAccelerator,
            )

            val thermalLabel = when {
                isThermalEnabled && isThermalStreaming -> {
                    if (thermalTempInfo.isNotBlank()) "🌡 $thermalTempInfo" else "🌡 Thermal"
                }
                isThermalEnabled -> "🌡 Connecting…"
                else -> "🌡 Thermal"
            }
            val thermalAccent = when {
                isThermalEnabled && isThermalStreaming -> AccentGreen
                isThermalEnabled -> AccentAmber
                else -> AccentOrange
            }
            ScannerPillButton(
                label = thermalLabel,
                active = isThermalEnabled,
                accentColor = thermalAccent,
                onClick = onToggleThermal,
            )

            ScannerPillButton(
                label = "🔦 Flash",
                active = isFlashlightOn,
                accentColor = AccentAmber,
                onClick = onToggleFlash,
            )

            ScannerPillButton(
                label = "🧭 VI-SLAM",
                active = isVislocExpanded,
                accentColor = AccentVisloc,
                onClick = onToggleVisloc,
            )
        }

        // Row 2: Dataset Recording & Archive
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(5.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
            itemVerticalAlignment = Alignment.CenterVertically,
        ) {
            ScannerPillButton(
                label = if (isRecording) "⏹ Stop ($framesSaved)" else "⏺ Rec $captureRateLabel",
                active = isRecording,
                accentColor = AccentRed,
                onClick = onToggleRecord,
            )

            ScannerPillButton(
                label = "⏱ $captureRateLabel",
                active = false,
                accentColor = AccentBlue,
                enabled = !isRecording,
                onClick = onCycleRate,
            )

            ScannerPillButton(
                label = "📂 Datasets",
                active = false,
                accentColor = AccentCyan,
                onClick = onOpenDatasets,
            )
        }

        // Live Recording Banner
        if (isRecording) {
            val bannerShape = RoundedCornerShape(6.dp)
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .background(AccentRed.copy(alpha = 0.14f), bannerShape)
                    .border(1.dp, AccentRed.copy(alpha = 0.7f), bannerShape)
                    .padding(horizontal = 8.dp, vertical = 4.dp)
            ) {
                Text(
                    text = String.format(
                        Locale.US,
                        "● REC %d RGB • %d RAW • %.1f fps • %.1fs",
                        framesSaved,
                        rawThermalSaved,
                        actualFps,
                        elapsedSec,
                    ),
                    fontFamily = FontFamily.Monospace,
                    fontSize = 8.5.sp,
                    fontWeight = FontWeight.Bold,
                    color = Color(0xFFB71C1C),
                )
            }
        }

        // Row 3: Alignment & 3D Framing (wraps cleanly into <=2 compact rows at max 4 pills/row)
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(5.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
            itemVerticalAlignment = Alignment.CenterVertically,
            maxItemsInEachRow = 4,
        ) {
            ScannerPillButton(
                label = if (useDepthF2Raw) "3D Parallax" else "2D Raw",
                active = useDepthF2Raw,
                accentColor = AccentGreen,
                onClick = onToggleDepthF2,
            )

            ScannerPillButton(
                label = "✓ Auto F3",
                active = enableF3,
                accentColor = AccentCyan,
                onClick = onToggleF3,
            )

            ScannerPillButton(
                label = "⇅ 180°",
                active = invertThermal180,
                accentColor = AccentOrange,
                onClick = onToggleInvert180,
            )

            ScannerPillButton(
                label = "🎯 4-Corner",
                active = isCalibrationMode,
                accentColor = Color(0xFF1A73E8),
                onClick = onOpenCalibration,
            )

            ScannerPillButton(
                label = "Multi 6-DoF",
                active = isMultiMode,
                accentColor = AccentGreen,
                onClick = onToggleMultiMode,
            )

            ScannerPillButton(
                label = "↺ Fit 0.85×",
                active = false,
                accentColor = AccentGold,
                onClick = onResetFitZoom,
            )
        }

        // Optional LoopViM Merge Trigger
        if (isMultiMode && (bufferedFrameCount >= 2 || isLoopViMMerging)) {
            ScannerPillButton(
                label = if (isLoopViMMerging) "⏳ $loopViMMergeStatus" else "⚡ LoopViM Merge ($bufferedFrameCount views)",
                active = isLoopViMMerging,
                accentColor = if (isLoopViMMerging) AccentAmber else AccentPurple,
                enabled = !isLoopViMMerging && !isProcessingFrame,
                onClick = onTriggerLoopViMMerge,
            )
        }

        // Row 4: Color Modes & Metrics
        if (hasScan) {
            Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                    itemVerticalAlignment = Alignment.CenterVertically,
                ) {
                    ScannerPillButton(
                        label = "Fused",
                        active = activeColorMode == PointCloudColorMode.FUSED,
                        accentColor = AccentCyan,
                        onClick = { onSelectColorMode(PointCloudColorMode.FUSED) },
                    )
                    ScannerPillButton(
                        label = "RGB",
                        active = activeColorMode == PointCloudColorMode.RGB,
                        accentColor = AccentGreen,
                        onClick = { onSelectColorMode(PointCloudColorMode.RGB) },
                    )
                    ScannerPillButton(
                        label = "Thermal",
                        active = activeColorMode == PointCloudColorMode.THERMAL,
                        accentColor = AccentRed,
                        onClick = { onSelectColorMode(PointCloudColorMode.THERMAL) },
                    )
                }
                if (!summaryText.isNullOrBlank()) {
                    Text(
                        text = summaryText,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 8.sp,
                        color = Color(0xFF455A64),
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
        }
    }
}

/**
 * Compact visloc-rs Forster IMU Pre-Integration & Hybrid VI-SLAM telemetry HUD card.
 */
@Composable
fun VislocHudCard(
    telemetry: VislocTelemetrySnapshot,
    modifier: Modifier = Modifier,
) {
    val px = telemetry.posWb.getOrElse(0) { 0f }
    val py = telemetry.posWb.getOrElse(1) { 0f }
    val pz = telemetry.posWb.getOrElse(2) { 0f }
    val dpx = telemetry.lastDeltaP.getOrElse(0) { 0f }
    val dpy = telemetry.lastDeltaP.getOrElse(1) { 0f }
    val dpz = telemetry.lastDeltaP.getOrElse(2) { 0f }
    val dvx = telemetry.lastDeltaV.getOrElse(0) { 0f }
    val dvy = telemetry.lastDeltaV.getOrElse(1) { 0f }
    val dvz = telemetry.lastDeltaV.getOrElse(2) { 0f }

    val cardShape = RoundedCornerShape(6.dp)
    Column(
        modifier = modifier
            .padding(top = 2.dp)
            .background(Color(0xFF141518).copy(alpha = 0.88f), cardShape)
            .border(1.dp, AccentVisloc.copy(alpha = 0.6f), cardShape)
            .padding(horizontal = 8.dp, vertical = 5.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Text(
            text = "🧭 visloc-rs • ${telemetry.sensorModeLabel}",
            fontFamily = FontFamily.Monospace,
            fontSize = 8.sp,
            fontWeight = FontWeight.Bold,
            color = Color(0xFF00E5FF),
        )
        Text(
            text = String.format(
                Locale.US,
                "Attitude R/P/Y: %+.1f° / %+.1f° / %+.1f° • %.0f Hz",
                telemetry.rollDeg,
                telemetry.pitchDeg,
                telemetry.yawDeg,
                telemetry.accelHz,
            ),
            fontFamily = FontFamily.Monospace,
            fontSize = 8.sp,
            color = Color.White,
        )
        Text(
            text = String.format(
                Locale.US,
                "6-DoF p_wb: (%+.2f, %+.2f, %+.2f)m • s=%.2f • KF=%d (KLT:%d)",
                px,
                py,
                pz,
                telemetry.vibaScale,
                telemetry.keyframeCount,
                telemetry.lastKltInliers,
            ),
            fontFamily = FontFamily.Monospace,
            fontSize = 8.sp,
            color = Color(0xFF80CBC4),
        )
        Text(
            text = String.format(
                Locale.US,
                "Forster Δp:(%+.2f,%+.2f,%+.2f) Δv:(%+.2f,%+.2f,%+.2f) |b_a|:%.2f",
                dpx,
                dpy,
                dpz,
                dvx,
                dvy,
                dvz,
                telemetry.biasAccNorm,
            ),
            fontFamily = FontFamily.Monospace,
            fontSize = 7.5.sp,
            color = Color(0xFFB39DDB),
        )
    }
}

/**
 * Top bar overlay inside the Filament 3D viewer providing color-mode switching,
 * 0.85x viewport fit reset, and viewer dismissal.
 */
@Composable
fun FilamentOverlayTopBar(
    hasTripleResult: Boolean,
    activeColorMode: PointCloudColorMode,
    onSelectColorMode: (PointCloudColorMode) -> Unit,
    onFitZoom: () -> Unit,
    onClose: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .statusBarsPadding()
            .padding(horizontal = 12.dp, vertical = 8.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        FlowRow(
            modifier = Modifier.weight(1f),
            horizontalArrangement = Arrangement.spacedBy(5.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
            itemVerticalAlignment = Alignment.CenterVertically,
        ) {
            if (hasTripleResult) {
                ScannerPillButton(
                    label = "🌈 Fused",
                    active = activeColorMode == PointCloudColorMode.FUSED,
                    accentColor = AccentCyan,
                    onClick = { onSelectColorMode(PointCloudColorMode.FUSED) },
                )
                ScannerPillButton(
                    label = "📷 RGB",
                    active = activeColorMode == PointCloudColorMode.RGB,
                    accentColor = AccentGreen,
                    onClick = { onSelectColorMode(PointCloudColorMode.RGB) },
                )
                ScannerPillButton(
                    label = "🌡 Thermal",
                    active = activeColorMode == PointCloudColorMode.THERMAL,
                    accentColor = AccentRed,
                    onClick = { onSelectColorMode(PointCloudColorMode.THERMAL) },
                )
            }
            ScannerPillButton(
                label = "↺ Fit 0.85×",
                active = false,
                accentColor = AccentGold,
                onClick = onFitZoom,
            )
        }

        Spacer(modifier = Modifier.size(8.dp))

        IconButton(
            onClick = onClose,
            modifier = Modifier
                .size(36.dp)
                .background(Color.Black.copy(alpha = 0.75f), CircleShape),
        ) {
            FullscreenExitIcon(color = Color.White)
        }
    }
}
