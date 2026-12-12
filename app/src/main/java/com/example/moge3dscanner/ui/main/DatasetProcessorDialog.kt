package com.example.moge3dscanner.ui.main

import android.os.Handler
import android.os.Looper
import android.widget.Toast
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
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Folder
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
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
 * Dialog allowing users to select recorded RGB + Raw Thermal datasets, pre-align frames to `.txt`,
 * inspect/clear resumable disk caches, export ZIP archives, and run LoopViM (`All-KF`, `20-KF Disk`,
 * `S=4`, `S=16`) or Sequential IMU reconstruction.
 */
@Composable
fun DatasetProcessorDialog(
    interpreter: MogeInterpreter?,
    latitude: Double? = null,
    longitude: Double? = null,
    onModelReconstructed: (TripleReconstructionResult) -> Unit,
    onDismiss: () -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val mainHandler = remember { Handler(Looper.getMainLooper()) }
    val initialAccel = remember { ThermalCalibrationManager.getPreferredAccelerator(context) }
    var selectedAccel by remember { mutableStateOf(initialAccel) }
    var datasets by remember { mutableStateOf(DatasetBatchProcessor.listDatasets(context)) }
    var selectedDataset by remember { mutableStateOf<DatasetItem?>(datasets.firstOrNull()) }
    var selectedEngine by remember { mutableStateOf(BatchMergeEngine.LOOPVIM_MOGE2) }
    var targetViews by remember { mutableIntStateOf(4) }
    var loopSteps by remember { mutableIntStateOf(16) }
    var enableF3 by remember { mutableStateOf(true) }

    var isProcessing by remember { mutableStateOf(false) }
    var exportingDatasetName by remember { mutableStateOf<String?>(null) }
    var clearingCacheDatasetName by remember { mutableStateOf<String?>(null) }
    var progressText by remember { mutableStateOf("") }
    var progressFraction by remember { mutableFloatStateOf(0f) }

    val use16Views = targetViews == 16
    val shardsCached = remember(use16Views, isProcessing) {
        LoopViMInterpreter.areShardsCached(context, use16Views = use16Views)
    }

    Dialog(onDismissRequest = { if (!isProcessing) onDismiss() }) {
        Card(
            shape = RoundedCornerShape(16.dp),
            colors = CardDefaults.cardColors(containerColor = Color(0xFF1E1F24)),
            modifier = Modifier
                .fillMaxWidth()
                .padding(6.dp)
                .border(1.dp, Color(0xFF3A3D45), RoundedCornerShape(16.dp))
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(9.dp)
            ) {
                DatasetDialogHeader(
                    selectedAccel = selectedAccel,
                    isProcessing = isProcessing,
                    onDismiss = onDismiss,
                )

                AcceleratorSelectorRow(
                    selectedAccel = selectedAccel,
                    enabled = !isProcessing,
                    onSelect = { accel ->
                        selectedAccel = accel
                        ThermalCalibrationManager.savePreferredAccelerator(context, accel)
                    },
                )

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

                if (selectedEngine == BatchMergeEngine.LOOPVIM_MOGE2) {
                    LoopViMOptionsCard(
                        targetViews = targetViews,
                        loopSteps = loopSteps,
                        enableF3 = enableF3,
                        shardsCached = shardsCached,
                        enabled = !isProcessing,
                        onSelectTargetViews = { views ->
                            targetViews = views
                            if (views == 4 && loopSteps == 24) loopSteps = 16
                            if (views == 16 && loopSteps < 16) loopSteps = 24
                        },
                        onSelectLoopSteps = { loopSteps = it },
                        onToggleF3 = { enableF3 = !enableF3 },
                    )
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
                            textAlign = TextAlign.Center
                        )
                    }
                } else {
                    LazyColumn(
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = 175.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        items(datasets, key = { it.name }) { item ->
                            DatasetRowCard(
                                item = item,
                                isSelected = (item.name == selectedDataset?.name),
                                isActionEnabled = !isProcessing && exportingDatasetName == null && clearingCacheDatasetName == null,
                                isExportingThis = (exportingDatasetName == item.name),
                                onSelect = { selectedDataset = item },
                                onClearCache = {
                                    clearingCacheDatasetName = item.name
                                    scope.launch {
                                        withContext(Dispatchers.IO) {
                                            DiskWorkCache.clearCache(item.directory)
                                        }
                                        val refreshed = withContext(Dispatchers.IO) {
                                            DatasetBatchProcessor.listDatasets(context)
                                        }
                                        datasets = refreshed
                                        selectedDataset = refreshed.firstOrNull { it.name == item.name } ?: selectedDataset
                                        clearingCacheDatasetName = null
                                        Toast.makeText(
                                            context,
                                            "✓ Cleared disk cache for ${item.name}",
                                            Toast.LENGTH_SHORT
                                        ).show()
                                    }
                                },
                                onAlignTxt = {
                                    selectedDataset = item
                                    isProcessing = true
                                    progressFraction = 0f
                                    progressText = "Aligning ${item.name} → .txt..."
                                    scope.launch {
                                        try {
                                            val radio = ThermalCalibrationManager.getRadiometricSettings(context)
                                            val res = ParallelThermalAligner.alignDatasetToTxt(
                                                datasetDir = item.directory,
                                                radioSettings = radio,
                                                onProgress = { cur, tot, status ->
                                                    mainHandler.post {
                                                        progressFraction = cur.toFloat() / tot.coerceAtLeast(1)
                                                        progressText = status
                                                    }
                                                }
                                            )
                                            withContext(Dispatchers.IO) {
                                                ParallelThermalAligner.exportAlignmentSummaryToDownloads(
                                                    context = context,
                                                    summaryFile = res.summaryFile,
                                                    exportName = "${item.name}_alignment_summary.txt",
                                                )
                                            }
                                            val refreshed = withContext(Dispatchers.IO) {
                                                DatasetBatchProcessor.listDatasets(context)
                                            }
                                            datasets = refreshed
                                            selectedDataset = refreshed.firstOrNull { it.name == item.name } ?: selectedDataset
                                            isProcessing = false
                                            Toast.makeText(
                                                context,
                                                "✓ Aligned ${res.records.size} frames → .txt (${res.backendUsed}) in ${res.elapsedMs}ms",
                                                Toast.LENGTH_LONG
                                            ).show()
                                        } catch (e: Exception) {
                                            isProcessing = false
                                            Toast.makeText(
                                                context,
                                                "Alignment failed for ${item.name}: ${e.message ?: "error"}",
                                                Toast.LENGTH_SHORT
                                            ).show()
                                        }
                                    }
                                },
                                onExportZip = {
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
                                },
                            )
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
                                    preferredAccelerator = selectedAccel,
                                    useParallelPreAlignTxt = true,
                                )
                                val result = DatasetBatchProcessor.processDataset(
                                    context = context,
                                    datasetItem = target,
                                    interpreter = interp,
                                    options = options,
                                    latitude = latitude,
                                    longitude = longitude,
                                    onProgress = { cur, tot, status ->
                                        mainHandler.post {
                                            progressFraction = cur.toFloat() / tot.coerceAtLeast(1)
                                            progressText = status
                                        }
                                    }
                                )
                                isProcessing = false
                                if (result != null) {
                                    val msg = result.summaryText ?: "Reconstructed Fused, RGB & Thermal models!"
                                    Toast.makeText(context, "✓ $msg", Toast.LENGTH_LONG).show()
                                    onModelReconstructed(result)
                                    onDismiss()
                                } else {
                                    val refreshed = withContext(Dispatchers.IO) {
                                        DatasetBatchProcessor.listDatasets(context)
                                    }
                                    datasets = refreshed
                                    selectedDataset = refreshed.firstOrNull { it.name == target.name } ?: selectedDataset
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
private fun DatasetDialogHeader(
    selectedAccel: InferenceAccelerator,
    isProcessing: Boolean,
    onDismiss: () -> Unit,
) {
    val (accelLabel, accelColor) = when (selectedAccel) {
        InferenceAccelerator.CPU_XNNPACK -> "⚡ CPU (XNNPACK)" to Color(0xFF69F0AE)
        InferenceAccelerator.HYBRID_AUTO -> "⚙ Hybrid (CPU+GPU)" to Color(0xFF00E5FF)
        InferenceAccelerator.NNAPI_NPU -> "🧠 NPU (NNAPI)" to Color(0xFFB388FF)
        InferenceAccelerator.GPU_OPENCL -> "🎮 GPU (OpenCL)" to Color(0xFFFFCA28)
    }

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
}

@Composable
private fun AcceleratorSelectorRow(
    selectedAccel: InferenceAccelerator,
    enabled: Boolean,
    onSelect: (InferenceAccelerator) -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(5.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text("Accel:", fontFamily = FontFamily.Monospace, fontSize = 9.sp, color = Color.Gray)
        InferenceAccelerator.entries.forEach { accel ->
            EngineChip(
                label = accel.shortLabel,
                selected = selectedAccel == accel,
                enabled = enabled,
                modifier = Modifier.weight(1f),
                onClick = { onSelect(accel) }
            )
        }
    }
}

@Composable
private fun LoopViMOptionsCard(
    targetViews: Int,
    loopSteps: Int,
    enableF3: Boolean,
    shardsCached: Boolean,
    enabled: Boolean,
    onSelectTargetViews: (Int) -> Unit,
    onSelectLoopSteps: (Int) -> Unit,
    onToggleF3: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(Color(0xFF141518), RoundedCornerShape(8.dp))
            .border(1.dp, Color(0xFF2B2D36), RoundedCornerShape(8.dp))
            .padding(8.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        FlowRow(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(5.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
            itemVerticalAlignment = Alignment.CenterVertically,
        ) {
            Text("Views:", fontFamily = FontFamily.Monospace, fontSize = 9.sp, color = Color.Gray)
            EngineChip(
                label = "All-KF",
                selected = targetViews == 0,
                enabled = enabled,
                onClick = { onSelectTargetViews(0) }
            )
            EngineChip(
                label = "20-KF Disk",
                selected = targetViews == 20,
                enabled = enabled,
                onClick = { onSelectTargetViews(20) }
            )
            EngineChip(
                label = "4-View Fast",
                selected = targetViews == 4,
                enabled = enabled,
                onClick = { onSelectTargetViews(4) }
            )
            EngineChip(
                label = "16-View Pano",
                selected = targetViews == 16,
                enabled = enabled,
                onClick = { onSelectTargetViews(16) }
            )
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(5.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("Steps:", fontFamily = FontFamily.Monospace, fontSize = 9.sp, color = Color.Gray)
            listOf(8, 16, 24).forEach { r ->
                EngineChip(
                    label = "R=$r",
                    selected = loopSteps == r,
                    enabled = enabled,
                    onClick = { onSelectLoopSteps(r) }
                )
            }
            Spacer(Modifier.weight(1f))
            EngineChip(
                label = if (enableF3) "✓ F3 Edge" else "☐ F3 Edge",
                selected = enableF3,
                enabled = enabled,
                onClick = onToggleF3
            )
        }
        val cacheHint = when (targetViews) {
            0 -> if (shardsCached) {
                "✓ Disk-cached All-KF (10 smart KFs, S=4 sliding, resumable)"
            } else {
                "↓ Sliding All-KF auto-downloads S=4 shards (~141 MB)"
            }
            20 -> if (shardsCached) {
                "✓ Disk-cached 20-KF Disk (20 smart KFs, S=4 sliding, resumable)"
            } else {
                "↓ Disk 20-KF auto-downloads S=4 shards (~141 MB)"
            }
            else -> if (shardsCached) {
                "✓ LoopViM S=$targetViews shards cached locally"
            } else {
                val mb = if (targetViews == 16) "~156 MB" else "~141 MB"
                "↓ LoopViM S=$targetViews shards auto-download ($mb on first run)"
            }
        }
        Text(
            text = cacheHint,
            fontFamily = FontFamily.Monospace,
            fontSize = 8.5.sp,
            color = if (shardsCached) Color(0xFF69F0AE) else Color(0xFFFFCA28)
        )
    }
}

@Composable
private fun DatasetRowCard(
    item: DatasetItem,
    isSelected: Boolean,
    isActionEnabled: Boolean,
    isExportingThis: Boolean,
    onSelect: () -> Unit,
    onClearCache: () -> Unit,
    onAlignTxt: () -> Unit,
    onExportZip: () -> Unit,
) {
    val dateStr = remember(item.timestamp) {
        SimpleDateFormat("MMM dd HH:mm", Locale.US).format(Date(item.timestamp))
    }
    val sumBadge = if (item.hasAlignmentSummary) " • ✓ sum" else ""
    val hasDiskCache = item.cachedMogeCount > 0 || item.cacheSizeMb > 0.05f
    val cacheBadge = if (hasDiskCache) {
        String.format(Locale.US, " • 💾 %dd (%.1fMB)", item.cachedMogeCount, item.cacheSizeMb)
    } else {
        ""
    }
    val borderColor = if (isSelected) Color(0xFF00E5FF) else Color(0xFF2E3038)
    val bgColor = if (isSelected) Color(0xFF00E5FF).copy(alpha = 0.15f) else Color(0xFF141518)

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(bgColor, RoundedCornerShape(8.dp))
            .border(1.dp, borderColor, RoundedCornerShape(8.dp))
            .clickable(enabled = isActionEnabled, onClick = onSelect)
            .padding(horizontal = 10.dp, vertical = 7.dp),
        verticalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Icon(
                Icons.Default.Folder,
                contentDescription = null,
                tint = if (isSelected) Color(0xFF00E5FF) else Color.Gray,
                modifier = Modifier.size(16.dp)
            )
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = item.name,
                    fontFamily = FontFamily.Monospace,
                    fontSize = 10.sp,
                    fontWeight = FontWeight.Bold,
                    color = Color.White,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = "$dateStr • ${item.frameCount} RGB • ${item.rawThermalCount} RAW • ${item.alignedTxtCount} .txt$sumBadge$cacheBadge",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 8.sp,
                    color = Color.Gray,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.End,
            verticalAlignment = Alignment.CenterVertically
        ) {
            DialogActionPill(
                label = "🧹 Cache",
                accentColor = Color(0xFFFFB74D),
                enabled = isActionEnabled && hasDiskCache,
                onClick = onClearCache,
            )
            Spacer(Modifier.width(6.dp))
            DialogActionPill(
                label = "📐 .txt",
                accentColor = Color(0xFF69F0AE),
                enabled = isActionEnabled,
                onClick = onAlignTxt,
            )
            Spacer(Modifier.width(6.dp))
            DialogActionPill(
                label = if (isExportingThis) "⏳ ZIP" else "📦 ZIP",
                accentColor = Color(0xFF00E5FF),
                enabled = isActionEnabled,
                onClick = onExportZip,
            )
        }
    }
}

@Composable
private fun DialogActionPill(
    label: String,
    accentColor: Color,
    enabled: Boolean,
    onClick: () -> Unit,
) {
    val shape = RoundedCornerShape(6.dp)
    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier
            .clip(shape)
            .background(accentColor.copy(alpha = if (enabled) 0.14f else 0.06f), shape)
            .border(1.dp, accentColor.copy(alpha = if (enabled) 0.65f else 0.25f), shape)
            .clickable(enabled = enabled, onClick = onClick)
            .padding(horizontal = 8.dp, vertical = 4.dp)
    ) {
        Text(
            text = label,
            fontFamily = FontFamily.Monospace,
            fontSize = 8.5.sp,
            fontWeight = FontWeight.Bold,
            color = accentColor.copy(alpha = if (enabled) 1f else 0.45f),
            maxLines = 1,
            softWrap = false,
        )
    }
}

@Composable
private fun EngineChip(
    label: String,
    selected: Boolean,
    enabled: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    val shape = RoundedCornerShape(6.dp)
    Box(
        contentAlignment = Alignment.Center,
        modifier = modifier
            .clip(shape)
            .background(
                if (selected) Color(0xFF00E5FF).copy(alpha = 0.2f) else Color(0xFF1D1F26),
                shape
            )
            .border(
                1.dp,
                if (selected) Color(0xFF00E5FF) else Color(0xFF333642),
                shape
            )
            .clickable(enabled = enabled, onClick = onClick)
            .padding(horizontal = 6.dp, vertical = 5.dp)
    ) {
        Text(
            text = label,
            fontFamily = FontFamily.Monospace,
            fontSize = 9.sp,
            fontWeight = FontWeight.Bold,
            color = if (selected) Color(0xFF00E5FF) else Color.White.copy(alpha = 0.75f),
            maxLines = 1,
            softWrap = false,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
