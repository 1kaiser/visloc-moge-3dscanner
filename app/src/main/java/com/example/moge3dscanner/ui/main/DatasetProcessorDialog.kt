package com.example.moge3dscanner.ui.main

import android.widget.Toast
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Folder
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Dialog allowing users to select recorded RGB + Raw Thermal datasets and run either:
 * - LoopViM (S=4 or S=16) + MoGe-2 multi-view panoramic merge + DEPTH_F2_13DOF/F3 raw thermal fusion
 * - Sequential IMU + MoGe-2 reconstruction
 */
@Composable
fun DatasetProcessorDialog(
    interpreter: MogeInterpreter?,
    latitude: Double? = null,
    longitude: Double? = null,
    onModelReconstructed: (TripleReconstructionResult) -> Unit,
    onDismiss: () -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val preferredAccel = remember { ThermalCalibrationManager.getPreferredAccelerator(context) }
    val datasets by remember { mutableStateOf(DatasetBatchProcessor.listDatasets(context)) }
    var selectedDataset by remember { mutableStateOf<DatasetItem?>(datasets.firstOrNull()) }
    var selectedEngine by remember { mutableStateOf(BatchMergeEngine.LOOPVIM_MOGE2) }
    var targetViews by remember { mutableIntStateOf(4) }
    var loopSteps by remember { mutableIntStateOf(16) }
    var enableF3 by remember { mutableStateOf(true) }

    var isProcessing by remember { mutableStateOf(false) }
    var exportingDatasetName by remember { mutableStateOf<String?>(null) }
    var progressText by remember { mutableStateOf("") }
    var progressFraction by remember { mutableFloatStateOf(0f) }

    val shardsCached = remember(targetViews, isProcessing) {
        LoopViMInterpreter.areShardsCached(context, use16Views = targetViews == 16)
    }

    Dialog(onDismissRequest = { if (!isProcessing) onDismiss() }) {
        Card(
            shape = RoundedCornerShape(16.dp),
            colors = CardDefaults.cardColors(containerColor = Color(0xFF1E1F24)),
            modifier = Modifier
                .fillMaxWidth()
                .padding(8.dp)
                .border(1.dp, Color(0xFF3A3D45), RoundedCornerShape(16.dp))
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.Top
                ) {
                    Column(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        Text(
                            text = "⚡ MERGE & POST-PROCESS",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Bold,
                            color = Color(0xFF00E5FF)
                        )
                        val accelLabel = when (preferredAccel) {
                            InferenceAccelerator.CPU_XNNPACK -> "⚡ CPU (XNNPACK)"
                            InferenceAccelerator.GPU_OPENCL -> "🎮 GPU (OpenCL)"
                        }
                        val accelColor = when (preferredAccel) {
                            InferenceAccelerator.CPU_XNNPACK -> Color(0xFF69F0AE)
                            InferenceAccelerator.GPU_OPENCL -> Color(0xFFFFCA28)
                        }
                        Box(
                            modifier = Modifier
                                .background(accelColor.copy(alpha = 0.16f), RoundedCornerShape(6.dp))
                                .border(1.dp, accelColor.copy(alpha = 0.7f), RoundedCornerShape(6.dp))
                                .padding(horizontal = 7.dp, vertical = 2.dp)
                        ) {
                            Text(
                                text = accelLabel,
                                fontFamily = FontFamily.Monospace,
                                fontSize = 8.5.sp,
                                fontWeight = FontWeight.Bold,
                                color = accelColor,
                                maxLines = 1
                            )
                        }
                    }
                    IconButton(
                        onClick = onDismiss,
                        enabled = !isProcessing,
                        modifier = Modifier.size(24.dp)
                    ) {
                        Icon(Icons.Default.Close, contentDescription = "Close", tint = Color.Gray)
                    }
                }

                // Engine Selector
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    EngineChip(
                        label = "LoopViM + MoGe-2",
                        selected = selectedEngine == BatchMergeEngine.LOOPVIM_MOGE2,
                        enabled = !isProcessing,
                        modifier = Modifier.weight(1f),
                        onClick = { selectedEngine = BatchMergeEngine.LOOPVIM_MOGE2 }
                    )
                    EngineChip(
                        label = "IMU Sequential",
                        selected = selectedEngine == BatchMergeEngine.VISLOC_IMU,
                        enabled = !isProcessing,
                        modifier = Modifier.weight(1f),
                        onClick = { selectedEngine = BatchMergeEngine.VISLOC_IMU }
                    )
                }

                // LoopViM Parameters
                if (selectedEngine == BatchMergeEngine.LOOPVIM_MOGE2) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(Color(0xFF141518), RoundedCornerShape(8.dp))
                            .border(1.dp, Color(0xFF2B2D36), RoundedCornerShape(8.dp))
                            .padding(8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("Views:", fontFamily = FontFamily.Monospace, fontSize = 9.sp, color = Color.Gray)
                            EngineChip(
                                label = "4-View Fast",
                                selected = targetViews == 4,
                                enabled = !isProcessing,
                                onClick = {
                                    targetViews = 4
                                    if (loopSteps == 24) loopSteps = 16
                                }
                            )
                            EngineChip(
                                label = "16-View Pano",
                                selected = targetViews == 16,
                                enabled = !isProcessing,
                                onClick = {
                                    targetViews = 16
                                    if (loopSteps < 16) loopSteps = 24
                                }
                            )
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("Steps:", fontFamily = FontFamily.Monospace, fontSize = 9.sp, color = Color.Gray)
                            listOf(8, 16, 24).forEach { r ->
                                EngineChip(
                                    label = "R=$r",
                                    selected = loopSteps == r,
                                    enabled = !isProcessing,
                                    onClick = { loopSteps = r }
                                )
                            }
                            Spacer(Modifier.weight(1f))
                            EngineChip(
                                label = if (enableF3) "✓ F3 Edge" else "☐ F3 Edge",
                                selected = enableF3,
                                enabled = !isProcessing,
                                onClick = { enableF3 = !enableF3 }
                            )
                        }
                        Text(
                            text = if (shardsCached) {
                                "✓ LoopViM S=$targetViews shards cached locally"
                            } else {
                                val mb = if (targetViews == 16) "~156 MB" else "~141 MB"
                                "↓ LoopViM S=$targetViews shards auto-download ($mb on first run)"
                            },
                            fontFamily = FontFamily.Monospace,
                            fontSize = 8.5.sp,
                            color = if (shardsCached) Color(0xFF69F0AE) else Color(0xFFFFCA28)
                        )
                    }
                } else {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "DEPTH_F2_13DOF raw thermal + IMU .mat",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 9.sp,
                            color = Color.White.copy(alpha = 0.75f)
                        )
                        EngineChip(
                            label = if (enableF3) "✓ F3 Edge" else "☐ F3 Edge",
                            selected = enableF3,
                            enabled = !isProcessing,
                            onClick = { enableF3 = !enableF3 }
                        )
                    }
                }

                if (datasets.isEmpty()) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(100.dp)
                            .background(Color(0xFF141518), RoundedCornerShape(8.dp)),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = "No recorded datasets found.\nEnable 'Dataset Rec' in scanner to record frames.",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            color = Color.Gray,
                            textAlign = androidx.compose.ui.text.style.TextAlign.Center
                        )
                    }
                } else {
                    LazyColumn(
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = 165.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        items(datasets) { item ->
                            val isSelected = (item.name == selectedDataset?.name)
                            val dateStr = SimpleDateFormat("MMM dd HH:mm", Locale.US).format(Date(item.timestamp))

                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .background(
                                        if (isSelected) Color(0xFF00E5FF).copy(alpha = 0.15f) else Color(0xFF141518),
                                        RoundedCornerShape(8.dp)
                                    )
                                    .border(
                                        1.dp,
                                        if (isSelected) Color(0xFF00E5FF) else Color(0xFF2E3038),
                                        RoundedCornerShape(8.dp)
                                    )
                                    .clickable(enabled = !isProcessing) { selectedDataset = item }
                                    .padding(horizontal = 12.dp, vertical = 8.dp),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Row(
                                    modifier = Modifier.weight(1f),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                                ) {
                                    Icon(
                                        Icons.Default.Folder,
                                        contentDescription = null,
                                        tint = if (isSelected) Color(0xFF00E5FF) else Color.Gray,
                                        modifier = Modifier.size(18.dp)
                                    )
                                    Column {
                                        Text(item.name, fontFamily = FontFamily.Monospace, fontSize = 10.sp, fontWeight = FontWeight.Bold, color = Color.White)
                                        Text(
                                            "$dateStr • ${item.frameCount} RGB • ${item.rawThermalCount} RAW",
                                            fontFamily = FontFamily.Monospace,
                                            fontSize = 8.sp,
                                            color = Color.Gray
                                        )
                                    }
                                }
                                Spacer(Modifier.width(6.dp))
                                val isExportingThis = (exportingDatasetName == item.name)
                                Box(
                                    contentAlignment = Alignment.Center,
                                    modifier = Modifier
                                        .background(Color(0xFF00E5FF).copy(alpha = 0.14f), RoundedCornerShape(6.dp))
                                        .border(1.dp, Color(0xFF00E5FF).copy(alpha = 0.65f), RoundedCornerShape(6.dp))
                                        .clickable(enabled = !isProcessing && exportingDatasetName == null) {
                                            exportingDatasetName = item.name
                                            scope.launch {
                                                val exportedName = withContext(Dispatchers.IO) {
                                                    DatasetRecorder.exportDatasetZipToDownloads(context, item.directory)
                                                }
                                                exportingDatasetName = null
                                                val msg = if (exportedName != null) {
                                                    "Exported Downloads/$exportedName"
                                                } else {
                                                    "ZIP export failed for ${item.name}"
                                                }
                                                Toast.makeText(context, msg, Toast.LENGTH_LONG).show()
                                            }
                                        }
                                        .padding(horizontal = 8.dp, vertical = 5.dp)
                                ) {
                                    Text(
                                        text = if (isExportingThis) "⏳ ZIP" else "📦 ZIP",
                                        fontFamily = FontFamily.Monospace,
                                        fontSize = 8.5.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = Color(0xFF00E5FF),
                                        maxLines = 1
                                    )
                                }
                            }
                        }
                    }
                }

                if (isProcessing) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(Color(0xFF141518), RoundedCornerShape(8.dp))
                            .padding(10.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        LinearProgressIndicator(
                            progress = { progressFraction },
                            modifier = Modifier.fillMaxWidth().height(6.dp),
                            color = Color(0xFF00E5FF),
                            trackColor = Color(0xFF2A2C33)
                        )
                        Text(
                            text = progressText,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 9.sp,
                            color = Color(0xFF00E5FF)
                        )
                    }
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.End,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Button(
                        onClick = {
                            val target = selectedDataset ?: return@Button
                            val interp = interpreter?.takeIf { it.isReady } ?: run {
                                Toast.makeText(context, "MoGe-2 AI Model is still loading — please wait", Toast.LENGTH_SHORT).show()
                                return@Button
                            }
                            isProcessing = true
                            progressFraction = 0f
                            progressText = "Starting reconstruction..."

                            scope.launch {
                                val options = BatchProcessingOptions(
                                    engine = selectedEngine,
                                    targetViews = targetViews,
                                    loopSteps = loopSteps,
                                    enableF3 = enableF3,
                                    rotatePortraitRgbCcw = true,
                                    preferredAccelerator = preferredAccel,
                                )
                                val result = DatasetBatchProcessor.processDataset(
                                    context = context,
                                    datasetItem = target,
                                    interpreter = interp,
                                    options = options,
                                    latitude = latitude,
                                    longitude = longitude,
                                    onProgress = { cur, tot, status ->
                                        progressFraction = cur.toFloat() / tot.coerceAtLeast(1)
                                        progressText = status
                                    }
                                )
                                isProcessing = false
                                if (result != null) {
                                    val msg = result.summaryText ?: "Reconstructed Fused, RGB & Thermal models!"
                                    Toast.makeText(context, "✓ $msg", Toast.LENGTH_LONG).show()
                                    onModelReconstructed(result)
                                    onDismiss()
                                } else {
                                    Toast.makeText(context, "Reconstruction failed or empty dataset", Toast.LENGTH_SHORT).show()
                                }
                            }
                        },
                        enabled = !isProcessing && selectedDataset != null && (selectedDataset?.frameCount ?: 0) > 0,
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF00C853)),
                        shape = RoundedCornerShape(8.dp)
                    ) {
                        Icon(Icons.Default.PlayArrow, contentDescription = "Run", tint = Color.White, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = if (isProcessing) "Processing..." else "Reconstruct 3D Scene",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            color = Color.White
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun EngineChip(
    label: String,
    selected: Boolean,
    enabled: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    Box(
        contentAlignment = Alignment.Center,
        modifier = modifier
            .background(
                if (selected) Color(0xFF00E5FF).copy(alpha = 0.2f) else Color(0xFF1D1F26),
                RoundedCornerShape(6.dp)
            )
            .border(
                1.dp,
                if (selected) Color(0xFF00E5FF) else Color(0xFF333642),
                RoundedCornerShape(6.dp)
            )
            .clickable(enabled = enabled) { onClick() }
            .padding(horizontal = 8.dp, vertical = 5.dp)
    ) {
        Text(
            text = label,
            fontFamily = FontFamily.Monospace,
            fontSize = 9.sp,
            fontWeight = FontWeight.Bold,
            color = if (selected) Color(0xFF00E5FF) else Color.White.copy(alpha = 0.75f)
        )
    }
}
