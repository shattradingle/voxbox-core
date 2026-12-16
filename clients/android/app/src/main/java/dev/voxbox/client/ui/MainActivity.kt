package dev.voxbox.client.ui

import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.IBinder
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.voxbox.client.service.PendingApproval
import dev.voxbox.client.service.RichCard
import dev.voxbox.client.service.SilentResult
import dev.voxbox.client.service.VoiceService
import dev.voxbox.client.service.VoiceUiState
import kotlinx.coroutines.flow.MutableStateFlow

class MainActivity : ComponentActivity() {

    private var boundService by mutableStateOf<VoiceService?>(null)
    private val fallbackState = MutableStateFlow(VoiceUiState())

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { /* Permissions handled gracefully inside VoiceService. */ }

    private val locationPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { grants ->
        val granted = grants[Manifest.permission.ACCESS_FINE_LOCATION] == true ||
            grants[Manifest.permission.ACCESS_COARSE_LOCATION] == true
        boundService?.setLocationOptIn(granted)
    }

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            val binder = service as? VoiceService.LocalBinder
            boundService = binder?.getService()
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            boundService = null
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        requestRuntimePermissions()

        setContent {
            val svc = boundService
            val state by (svc?.uiState ?: fallbackState).collectAsState()
            VoxboxAppScreen(
                state = state,
                onToggleSession = {
                    val intent = Intent(this, VoiceService::class.java).apply {
                        action = if (state.sessionActive) VoiceService.ACTION_STOP else VoiceService.ACTION_START
                    }
                    if (!state.sessionActive) {
                        startForegroundService(intent)
                    } else {
                        startService(intent)
                    }
                },
                onBargeIn = { svc?.triggerBargeIn("ui_tap") },
                onSendText = { text -> svc?.sendTextCommand(text) },
                onApprove = { id -> svc?.respondApproval(id, true) },
                onDeny = { id -> svc?.respondApproval(id, false) },
                onSavePairing = { raw -> svc?.savePairing(raw)?.isSuccess == true },
                onToggleLocationOptIn = { enabled ->
                    if (!enabled) {
                        svc?.setLocationOptIn(false)
                    } else if (hasLocationPermission()) {
                        svc?.setLocationOptIn(true)
                    } else {
                        locationPermLauncher.launch(
                            arrayOf(
                                Manifest.permission.ACCESS_FINE_LOCATION,
                                Manifest.permission.ACCESS_COARSE_LOCATION,
                            )
                        )
                    }
                },
            )
        }
    }

    override fun onStart() {
        super.onStart()
        bindService(Intent(this, VoiceService::class.java), connection, Context.BIND_AUTO_CREATE)
    }

    override fun onStop() {
        runCatching { unbindService(connection) }
        boundService = null
        super.onStop()
    }

    private fun hasLocationPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.ACCESS_FINE_LOCATION) ==
            PackageManager.PERMISSION_GRANTED ||
            ContextCompat.checkSelfPermission(this, Manifest.permission.ACCESS_COARSE_LOCATION) ==
            PackageManager.PERMISSION_GRANTED

    private fun requestRuntimePermissions() {
        val perms = mutableListOf(Manifest.permission.RECORD_AUDIO)
        perms.add(Manifest.permission.READ_PHONE_STATE)
        if (Build.VERSION.SDK_INT >= 31) perms.add(Manifest.permission.BLUETOOTH_CONNECT)
        if (Build.VERSION.SDK_INT >= 33) perms.add(Manifest.permission.POST_NOTIFICATIONS)
        permLauncher.launch(perms.toTypedArray())
    }
}

@Composable
fun VoxboxAppScreen(
    state: VoiceUiState,
    onToggleSession: () -> Unit,
    onBargeIn: () -> Unit,
    onSendText: (String) -> Unit,
    onApprove: (String) -> Unit,
    onDeny: (String) -> Unit,
    onSavePairing: (String) -> Boolean,
    onToggleLocationOptIn: (Boolean) -> Unit = {},
) {
    val bg = Color(0xFF0B0E14)
    val surface = Color(0xFF121722)
    val accent = Color(0xFF38BDF8)
    val ok = Color(0xFF34D399)
    val warn = Color(0xFFFBBF24)
    val danger = Color(0xFFF87171)

    var showPairDialog by remember { mutableStateOf(false) }
    var commandText by remember { mutableStateOf("") }

    MaterialTheme(
        colorScheme = darkColorScheme(
            background = bg,
            surface = surface,
            primary = accent,
            onBackground = Color(0xFFE6ECF7),
            onSurface = Color(0xFFE6ECF7),
        )
    ) {
        Surface(modifier = Modifier.fillMaxSize(), color = bg) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                // Header & Telemetry
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column {
                        Text("voxbox", fontWeight = FontWeight.Bold, fontSize = 20.sp)
                        Text(
                            "${state.connectionState} · ${state.route} · outbox:${state.outboxCount}",
                            fontSize = 12.sp,
                            fontFamily = FontFamily.Monospace,
                            color = Color(0xFF8B9BB4),
                        )
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(onClick = { onToggleLocationOptIn(!state.locationOptIn) }) {
                            Text(if (state.locationOptIn) "Loc: ON" else "Loc: OFF")
                        }
                        OutlinedButton(onClick = { showPairDialog = true }) {
                            Text(if (state.pairingConfigured) "Paired" else "Pair QR")
                        }
                    }
                }

                if (state.playbackSuppressed || state.locationStatus.isNotBlank()) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        if (state.playbackSuppressed) {
                            Text(
                                text = "SILENT: ${state.suppressedReason.ifBlank { "headphones required" }}",
                                fontSize = 11.sp,
                                fontFamily = FontFamily.Monospace,
                                color = warn,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(surface)
                                    .padding(horizontal = 8.dp, vertical = 4.dp),
                            )
                        }
                        if (state.locationStatus.isNotBlank()) {
                            Text(
                                text = "LOC: ${state.locationStatus}",
                                fontSize = 11.sp,
                                fontFamily = FontFamily.Monospace,
                                color = if (state.locationOptIn) ok else Color(0xFF8B9BB4),
                                modifier = Modifier
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(surface)
                                    .padding(horizontal = 8.dp, vertical = 4.dp),
                            )
                        }
                    }
                }

                // Latency HUD chips
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    MetricChip("STT ${state.metrics.sttMs}ms", surface)
                    MetricChip("LLM ${state.metrics.llmTtftMs}ms", surface)
                    MetricChip("TTS ${state.metrics.ttsTtfaMs}ms", surface)
                    MetricChip("TOT ${state.metrics.totalMs}ms", surface)
                }

                // Voice Orb
                Box(
                    modifier = Modifier.fillMaxWidth(),
                    contentAlignment = Alignment.Center,
                ) {
                    val orbColors = when (state.voiceState) {
                        "listening" -> listOf(ok, Color(0xFF064E3B))
                        "speaking" -> listOf(Color(0xFF818CF8), Color(0xFF312E81))
                        "thinking" -> listOf(warn, Color(0xFF78350F))
                        else -> listOf(accent, Color(0xFF1E3A8A))
                    }
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Box(
                            modifier = Modifier
                                .size(104.dp)
                                .clip(CircleShape)
                                .background(Brush.radialGradient(orbColors))
                                .clickable {
                                    if (state.voiceState == "speaking") onBargeIn() else onToggleSession()
                                },
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                text = if (state.voiceState == "speaking") "BARGE" else if (state.sessionActive) "STOP" else "TALK",
                                fontWeight = FontWeight.Bold,
                                color = Color.White,
                            )
                        }
                        Spacer(Modifier.height(6.dp))
                        Text(
                            state.voiceState.uppercase(),
                            fontSize = 12.sp,
                            fontFamily = FontFamily.Monospace,
                            color = accent,
                        )
                    }
                }

                // Live transcript / reply box
                if (state.lastTranscript.isNotEmpty() || state.lastReply.isNotEmpty()) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(12.dp))
                            .background(surface)
                            .padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        if (state.lastTranscript.isNotEmpty()) {
                            Text("YOU: ${state.lastTranscript}", fontSize = 13.sp, color = accent)
                        }
                        if (state.lastReply.isNotEmpty()) {
                            Text("VOX: ${state.lastReply}", fontSize = 14.sp)
                        }
                    }
                }

                // Approvals + Silent Results + Rich Cards feed
                LazyColumn(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    items(state.approvals, key = { it.approvalId }) { apr ->
                        ApprovalCardItem(apr, surface, warn, ok, danger, onApprove, onDeny)
                    }
                    items(state.silentResults, key = { it.id }) { item ->
                        SilentResultItem(item, surface, accent, warn, ok, danger)
                    }
                    items(state.cards, key = { it.id }) { card ->
                        RichCardItem(card, surface, accent)
                    }
                }

                // Text command input + Barge-In
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    OutlinedTextField(
                        value = commandText,
                        onValueChange = { commandText = it },
                        modifier = Modifier.weight(1f),
                        singleLine = true,
                        placeholder = { Text("Command...") },
                    )
                    Button(onClick = {
                        if (commandText.isNotBlank()) {
                            onSendText(commandText)
                            commandText = ""
                        }
                    }) {
                        Text("Send")
                    }
                }
            }
        }

        if (showPairDialog) {
            var pairInput by remember { mutableStateOf("") }
            var errorMsg by remember { mutableStateOf<String?>(null) }
            AlertDialog(
                onDismissRequest = { showPairDialog = false },
                title = { Text("Pair with voxbox") },
                text = {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("Paste voxbox://pair?... URI or QR JSON from `voxbox pair`:")
                        OutlinedTextField(
                            value = pairInput,
                            onValueChange = { pairInput = it },
                            placeholder = { Text("voxbox://pair?host=...&port=8798&token=...&fp=sha256:...") },
                        )
                        if (errorMsg != null) {
                            Text(errorMsg!!, color = danger, fontSize = 12.sp)
                        }
                    }
                },
                confirmButton = {
                    TextButton(onClick = {
                        if (onSavePairing(pairInput)) {
                            showPairDialog = false
                        } else {
                            errorMsg = "Invalid pairing URI or JSON"
                        }
                    }) {
                        Text("Save")
                    }
                },
                dismissButton = {
                    TextButton(onClick = { showPairDialog = false }) { Text("Cancel") }
                },
            )
        }
    }
}

@Composable
private fun MetricChip(label: String, surface: Color) {
    Text(
        text = label,
        fontSize = 11.sp,
        fontFamily = FontFamily.Monospace,
        modifier = Modifier
            .clip(RoundedCornerShape(8.dp))
            .background(surface)
            .padding(horizontal = 8.dp, vertical = 4.dp),
    )
}

@Composable
private fun ApprovalCardItem(
    apr: PendingApproval,
    surface: Color,
    warn: Color,
    ok: Color,
    danger: Color,
    onApprove: (String) -> Unit,
    onDeny: (String) -> Unit,
) {
    val borderColor = when (apr.resolved) {
        "approved" -> ok
        "denied" -> danger
        else -> warn
    }
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(surface)
            .border(1.dp, borderColor, RoundedCornerShape(12.dp))
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text("Approval: ${apr.tool}", fontWeight = FontWeight.Bold, fontSize = 14.sp)
        Text(apr.summary, fontSize = 13.sp, color = Color(0xFF8B9BB4))
        if (apr.sha256.isNotEmpty()) {
            Text(
                "sha256:${apr.sha256.take(16)}",
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
                color = warn,
            )
        }
        if (apr.resolved == null) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(
                    onClick = { onApprove(apr.approvalId) },
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF059669)),
                ) {
                    Text("Approve")
                }
                OutlinedButton(onClick = { onDeny(apr.approvalId) }) {
                    Text("Deny", color = danger)
                }
            }
        } else {
            Text(
                apr.resolved.uppercase(),
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace,
                color = borderColor,
            )
        }
    }
}

@Composable
private fun SilentResultItem(
    item: SilentResult,
    surface: Color,
    accent: Color,
    warn: Color,
    ok: Color,
    danger: Color,
) {
    val statusColor = when (item.status.lowercase()) {
        "suppressed" -> warn
        "failed", "error" -> danger
        "running", "pending" -> accent
        else -> ok
    }
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(surface)
            .border(1.dp, statusColor.copy(alpha = 0.6f), RoundedCornerShape(12.dp))
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(item.title, fontWeight = FontWeight.Bold, fontSize = 13.sp)
            Text(
                item.status.uppercase(),
                fontSize = 10.sp,
                fontFamily = FontFamily.Monospace,
                color = statusColor,
            )
        }
        if (item.text.isNotEmpty()) {
            Text(item.text, fontSize = 13.sp, color = Color(0xFFE6ECF7))
        }
    }
}

@Composable
private fun RichCardItem(card: RichCard, surface: Color, accent: Color) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(surface)
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(card.title, fontWeight = FontWeight.Bold, fontSize = 14.sp)
            Text(card.kind.uppercase(), fontSize = 10.sp, fontFamily = FontFamily.Monospace, color = accent)
        }
        if (card.summary.isNotEmpty()) {
            Text(card.summary, fontSize = 13.sp, color = Color(0xFF8B9BB4))
        }
        for ((k, v) in card.fields) {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(k, fontSize = 12.sp, fontFamily = FontFamily.Monospace, color = Color(0xFF8B9BB4))
                Text(v, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
            }
        }
    }
}
