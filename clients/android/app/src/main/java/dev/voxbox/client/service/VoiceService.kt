package dev.voxbox.client.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.ConnectivityManager
import android.net.Network
import android.os.Binder
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import dev.voxbox.client.R
import dev.voxbox.client.audio.AudioEngine
import dev.voxbox.client.audio.AudioRoute
import dev.voxbox.client.audio.BargeGate
import dev.voxbox.client.audio.MediaButtonTrigger
import dev.voxbox.client.data.OutboxDatabase
import dev.voxbox.client.data.OutboxRepository
import dev.voxbox.client.net.PairingConfig
import dev.voxbox.client.net.PcmFraming
import dev.voxbox.client.net.ReconnectPolicy
import dev.voxbox.client.net.VoxboxWsClient
import dev.voxbox.client.ui.MainActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.security.SecureRandom
import java.util.UUID

data class RichCard(
    val id: String,
    val kind: String,
    val title: String,
    val summary: String,
    val fields: List<Pair<String, String>> = emptyList(),
)

data class PendingApproval(
    val approvalId: String,
    val tool: String,
    val summary: String,
    val sha256: String,
    val resolved: String? = null,
)

data class LatencySnapshot(
    val vadMs: Int = 0,
    val sttMs: Int = 0,
    val llmTtftMs: Int = 0,
    val ttsTtfaMs: Int = 0,
    val totalMs: Int = 0,
    val rssMb: Int = 0,
)

data class VoiceUiState(
    val sessionActive: Boolean = false,
    val connectionState: String = "disconnected",
    val voiceState: String = "idle",
    val route: String = AudioRoute.SPEAKER,
    val lastTranscript: String = "",
    val lastReply: String = "",
    val cards: List<RichCard> = emptyList(),
    val approvals: List<PendingApproval> = emptyList(),
    val metrics: LatencySnapshot = LatencySnapshot(),
    val outboxCount: Int = 0,
    val pairingConfigured: Boolean = false,
)

/**
 * Unified foreground voice service (connectedDevice|microphone) owning mic capture with AEC,
 * earbud MediaButtonTrigger (600 ms dedup), instant AudioTrack barge-in flush, OkHttp WSS
 * with TOFU pinning, reconnect backoff, and Room offline outbox.
 */
class VoiceService : Service() {

    inner class LocalBinder : Binder() {
        fun getService(): VoiceService = this@VoiceService
    }

    private val binder = LocalBinder()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val jitter = SecureRandom()

    private val _uiState = MutableStateFlow(VoiceUiState())
    val uiState: StateFlow<VoiceUiState> = _uiState.asStateFlow()

    private var outboxDb: OutboxDatabase? = null
    private var outboxRepo: OutboxRepository? = null
    private var audioEngine: AudioEngine? = null
    private var mediaTrigger: MediaButtonTrigger? = null
    private var routeWatcher: AudioRoute.Watcher? = null
    private var netCallback: ConnectivityManager.NetworkCallback? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var wsClient: VoxboxWsClient? = null
    private var pairingConfig: PairingConfig? = null

    private val bargeGate = BargeGate()

    @Volatile private var sessionActive: Boolean = false
    @Volatile private var stopping: Boolean = false
    @Volatile private var playAllowed: Boolean = false
    private var reconnectAttempt: Int = 0
    private var reconnectScheduled: Boolean = false

    private val reconnectRunnable = Runnable {
        reconnectScheduled = false
        if (sessionActive && !stopping && wsClient?.isOpen != true) {
            _uiState.update { it.copy(connectionState = "reconnecting", voiceState = "reconnecting") }
            connectSocket()
        }
    }

    override fun onCreate() {
        super.onCreate()
        outboxDb = OutboxDatabase.create(this)
        outboxRepo = OutboxRepository(outboxDb!!.outboxDao())
        createNotificationChannel()
        loadSavedPairing()
        refreshOutboxCount()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> stopSession(stopSelf = true)
            ACTION_START -> startSession()
            else -> if (!sessionActive) stopSelf()
        }
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder = binder

    override fun onDestroy() {
        stopSession(stopSelf = false)
        scope.cancel()
        runCatching { outboxDb?.close() }
        super.onDestroy()
    }

    fun savePairing(rawPayload: String): Result<PairingConfig> {
        return runCatching {
            val parsed = PairingConfig.parse(rawPayload)
            getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
                .putString(KEY_PAIRING_RAW, rawPayload.trim())
                .apply()
            pairingConfig = parsed
            _uiState.update { it.copy(pairingConfigured = true) }
            parsed
        }
    }

    private fun loadSavedPairing() {
        val raw = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
            .getString(KEY_PAIRING_RAW, null)
            .orEmpty()
        if (raw.isNotBlank()) {
            pairingConfig = runCatching { PairingConfig.parse(raw) }.getOrNull()
        }
        _uiState.update { it.copy(pairingConfigured = pairingConfig != null) }
    }

    fun startSession() {
        if (sessionActive) return
        val cfg = pairingConfig
        if (cfg == null) {
            _uiState.update { it.copy(voiceState = "pair required") }
            return
        }
        stopping = false
        sessionActive = true
        reconnectAttempt = 0
        reconnectScheduled = false

        val initialRoute = AudioRoute.current(this)
        playAllowed = initialRoute == AudioRoute.HEADPHONES
        _uiState.update {
            it.copy(
                sessionActive = true,
                connectionState = "connecting",
                voiceState = "connecting",
                route = initialRoute,
            )
        }

        startForegroundCompat()
        acquireWakeLock()
        startMediaTrigger()
        startAudio()
        watchRoute()
        watchNetwork()
        connectSocket()
    }

    fun stopSession(stopSelf: Boolean = true) {
        stopping = true
        sessionActive = false
        playAllowed = false
        mainHandler.removeCallbacks(reconnectRunnable)
        reconnectScheduled = false
        reconnectAttempt = 0

        netCallback?.let { cb ->
            netCallback = null
            runCatching {
                val cm = getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
                cm?.unregisterNetworkCallback(cb)
            }
        }
        routeWatcher?.stop()
        routeWatcher = null

        mediaTrigger?.stop()
        mediaTrigger = null

        wsClient?.close()
        wsClient = null

        audioEngine?.release()
        audioEngine = null

        releaseWakeLock()
        runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }

        _uiState.update {
            it.copy(sessionActive = false, connectionState = "disconnected", voiceState = "idle")
        }
        if (stopSelf) stopSelf()
    }

    /** Instant barge-in: flushes AudioTrack immediately and notifies gateway. */
    fun triggerBargeIn(reason: String = "manual_barge_in") {
        audioEngine?.flushPlayback()
        bargeGate.reset()
        wsClient?.sendJson(JSONObject().apply {
            put("type", "barge_in")
            put("reason", reason)
        })
        _uiState.update { it.copy(voiceState = "listening") }
    }

    /** Send a text command, persisting to Room offline outbox until outbox_ack arrives. */
    fun sendTextCommand(text: String) {
        val clean = text.trim()
        if (clean.isEmpty()) return
        val msgId = "and-${UUID.randomUUID()}"
        val payload = JSONObject().apply {
            put("type", "text")
            put("text", clean)
            put("client_msg_id", msgId)
        }.toString()
        enqueueAndTrySend(msgId, payload)
    }

    /** 1-tap approval response persisted in Room outbox until outbox_ack arrives. */
    fun respondApproval(approvalId: String, approved: Boolean) {
        val msgId = "apr-${UUID.randomUUID()}"
        val payload = JSONObject().apply {
            put("type", "approval_response")
            put("approval_id", approvalId)
            put("approved", approved)
            put("client_msg_id", msgId)
        }.toString()
        _uiState.update { st ->
            st.copy(
                approvals = st.approvals.map { item ->
                    if (item.approvalId == approvalId) {
                        item.copy(resolved = if (approved) "approved" else "denied")
                    } else item
                }
            )
        }
        enqueueAndTrySend(msgId, payload)
    }

    private fun enqueueAndTrySend(clientMsgId: String, payloadJson: String) {
        scope.launch {
            outboxRepo?.enqueue(clientMsgId, payloadJson)
            refreshOutboxCount()
            wsClient?.sendRawJson(payloadJson)
        }
    }

    private fun drainOutbox() {
        scope.launch {
            val pending = outboxRepo?.pending().orEmpty()
            for (item in pending) {
                if (wsClient?.sendRawJson(item.payloadJson) != true) break
            }
            refreshOutboxCount()
        }
    }

    private fun refreshOutboxCount() {
        scope.launch {
            val count = outboxRepo?.size() ?: 0
            _uiState.update { it.copy(outboxCount = count) }
        }
    }

    private fun startMediaTrigger() {
        if (mediaTrigger != null) return
        mediaTrigger = MediaButtonTrigger(this, onEarbudTap = { source ->
            mainHandler.post {
                if (!sessionActive) return@post
                if (audioEngine?.isActivelyPlaying() == true) {
                    triggerBargeIn("earbud_$source")
                } else {
                    stopSession(stopSelf = true)
                }
            }
        }).apply { start() }
    }

    private fun startAudio() {
        val engine = AudioEngine(this)
        audioEngine = engine
        engine.setPlaybackDoneListener {
            mainHandler.post {
                if (!sessionActive) return@post
                wsClient?.sendJson(JSONObject().put("type", "playback_done"))
                _uiState.update { it.copy(voiceState = "listening") }
            }
        }
        runCatching {
            engine.startMic(object : AudioEngine.MicListener {
                override fun onFrame(pcm: ByteArray, length: Int) {
                    wsClient?.sendAudioPcm(pcm, length, AudioEngine.SAMPLE_RATE)
                }

                override fun onLevel(rms: Double, zcr: Double) {
                    if (bargeGate.onFrame(engine.isActivelyPlaying(), rms, zcr)) {
                        mainHandler.post { triggerBargeIn("voice_barge_in") }
                    }
                }
            })
        }.onFailure { err ->
            _uiState.update { it.copy(voiceState = "mic error: ${err.message}") }
        }
    }

    private fun watchRoute() {
        routeWatcher = AudioRoute.watch(this) { newRoute ->
            playAllowed = newRoute == AudioRoute.HEADPHONES
            if (!playAllowed) {
                audioEngine?.flushPlayback()
            }
            audioEngine?.refreshCommunication()
            wsClient?.sendJson(JSONObject().apply {
                put("type", "route")
                put("route", newRoute)
            })
            _uiState.update { it.copy(route = newRoute) }
        }
    }

    private fun watchNetwork() {
        runCatching {
            val cm = getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager ?: return
            val cb = object : ConnectivityManager.NetworkCallback() {
                override fun onAvailable(network: Network) {
                    mainHandler.post {
                        if (sessionActive && !stopping && reconnectScheduled && wsClient?.isOpen != true) {
                            mainHandler.removeCallbacks(reconnectRunnable)
                            reconnectScheduled = false
                            reconnectAttempt = 0
                            connectSocket()
                        }
                    }
                }
            }
            cm.registerDefaultNetworkCallback(cb)
            netCallback = cb
        }
    }

    private fun connectSocket() {
        val cfg = pairingConfig ?: return
        if (!sessionActive || stopping) return
        wsClient?.close()

        val client = VoxboxWsClient(cfg, object : VoxboxWsClient.Listener {
            override fun onOpen() {
                reconnectAttempt = 0
                _uiState.update { it.copy(connectionState = "connected") }
            }

            override fun onControlFrame(json: JSONObject) {
                handleControlFrame(json)
            }

            override fun onAudioFrame(audio: PcmFraming.DecodedAudio) {
                if (playAllowed) {
                    audioEngine?.writePlayback(audio.pcm, audio.pcm.size, audio.sampleRate)
                    _uiState.update { it.copy(voiceState = "speaking") }
                }
            }

            override fun onClosed(reason: String) {
                mainHandler.post {
                    if (!sessionActive || stopping) return@post
                    _uiState.update { it.copy(connectionState = "reconnecting", voiceState = "reconnecting") }
                    scheduleReconnect()
                }
            }
        })
        wsClient = client
        client.connect(route = _uiState.value.route)
    }

    private fun scheduleReconnect() {
        if (reconnectScheduled || !sessionActive || stopping) return
        reconnectScheduled = true
        val delay = ReconnectPolicy.delayMs(reconnectAttempt++, jitter.nextDouble())
        mainHandler.postDelayed(reconnectRunnable, delay)
    }

    /** Visible for testing: dispatches inbound server JSON control frames. */
    fun handleControlFrame(obj: JSONObject) {
        when (obj.optString("type")) {
            "hello" -> {
                _uiState.update { it.copy(connectionState = "connected", voiceState = "listening") }
                drainOutbox()
            }
            "state" -> _uiState.update { it.copy(voiceState = obj.optString("state", it.voiceState)) }
            "asr" -> _uiState.update { it.copy(lastTranscript = obj.optString("text", "")) }
            "reply_open" -> _uiState.update { it.copy(lastReply = "") }
            "reply_delta" -> _uiState.update { it.copy(lastReply = it.lastReply + obj.optString("text", "")) }
            "say" -> {
                val spoken = obj.optString("text", "")
                if (spoken.isNotEmpty()) {
                    _uiState.update { if (it.lastReply.isEmpty()) it.copy(lastReply = spoken) else it }
                }
            }
            "barge_in" -> {
                audioEngine?.flushPlayback()
                _uiState.update { it.copy(voiceState = "listening") }
            }
            "playback_done" -> _uiState.update { it.copy(voiceState = "listening") }
            "card" -> {
                val payload = obj.optJSONObject("payload")
                val fields = mutableListOf<Pair<String, String>>()
                if (payload != null) {
                    val keys = payload.keys()
                    while (keys.hasNext()) {
                        val k = keys.next()
                        fields.add(k to (payload.opt(k)?.toString() ?: ""))
                    }
                }
                val card = RichCard(
                    id = obj.optString("id", UUID.randomUUID().toString()),
                    kind = obj.optString("kind", "info"),
                    title = obj.optString("title", "Card"),
                    summary = obj.optString("summary", ""),
                    fields = fields,
                )
                _uiState.update { it.copy(cards = listOf(card) + it.cards.take(24)) }
            }
            "approval_request" -> {
                val apr = PendingApproval(
                    approvalId = obj.optString("approval_id", obj.optString("id", "")),
                    tool = obj.optString("tool", "tool"),
                    summary = obj.optString("summary", "Confirm action"),
                    sha256 = obj.optString("sha256", ""),
                )
                if (apr.approvalId.isNotEmpty()) {
                    _uiState.update {
                        it.copy(
                            approvals = listOf(apr) + it.approvals.filterNot { a -> a.approvalId == apr.approvalId }
                        )
                    }
                }
            }
            "outbox_ack" -> {
                val id = obj.optString("client_msg_id", "")
                if (id.isNotEmpty()) {
                    scope.launch {
                        outboxRepo?.ack(id)
                        refreshOutboxCount()
                    }
                }
            }
            "metrics" -> {
                _uiState.update {
                    it.copy(
                        metrics = LatencySnapshot(
                            vadMs = obj.optDouble("vad_ms", 0.0).toInt(),
                            sttMs = obj.optDouble("stt_ms", 0.0).toInt(),
                            llmTtftMs = obj.optDouble("llm_ttft_ms", 0.0).toInt(),
                            ttsTtfaMs = obj.optDouble("tts_ttfa_ms", 0.0).toInt(),
                            totalMs = obj.optDouble("total_ms", 0.0).toInt(),
                            rssMb = obj.optDouble("rss_mb", 0.0).toInt(),
                        )
                    )
                }
            }
        }
    }

    private fun acquireWakeLock() {
        runCatching {
            val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
            val wl = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Voxbox:VoiceSession")
            wl.setReferenceCounted(false)
            wl.acquire(60L * 60L * 1000L)
            wakeLock = wl
        }
    }

    private fun releaseWakeLock() {
        val wl = wakeLock
        wakeLock = null
        runCatching { if (wl != null && wl.isHeld) wl.release() }
    }

    private fun createNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        if (nm.getNotificationChannel(CHANNEL_ID) != null) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.notif_channel_name),
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = getString(R.string.notif_channel_desc)
            setSound(null, null)
            enableVibration(false)
            setShowBadge(false)
        }
        nm.createNotificationChannel(channel)
    }

    private fun startForegroundCompat() {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val notif = Notification.Builder(this, CHANNEL_ID)
            .setContentTitle(getString(R.string.app_name))
            .setContentText("Voice session active")
            .setSmallIcon(R.drawable.ic_voxbox)
            .setContentIntent(openIntent)
            .setOngoing(true)
            .build()

        if (Build.VERSION.SDK_INT >= 34) {
            val fgsTypes = ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE or
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            runCatching { startForeground(NOTIF_ID, notif, fgsTypes) }
                .onFailure {
                    startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
                }
        } else if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }

    companion object {
        const val ACTION_START = "dev.voxbox.client.action.START"
        const val ACTION_STOP = "dev.voxbox.client.action.STOP"
        private const val CHANNEL_ID = "voxbox_voice"
        private const val NOTIF_ID = 42
        private const val PREFS_NAME = "voxbox_prefs"
        private const val KEY_PAIRING_RAW = "pairing_raw"
    }
}
