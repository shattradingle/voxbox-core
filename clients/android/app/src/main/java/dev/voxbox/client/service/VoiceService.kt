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
import android.util.Log
import dev.voxbox.client.R
import dev.voxbox.client.audio.AudioEngine
import dev.voxbox.client.audio.AudioRoute
import dev.voxbox.client.audio.BargeGate
import dev.voxbox.client.audio.MediaButtonTrigger
import dev.voxbox.client.audio.PrivacyWatchers
import dev.voxbox.client.data.OutboxDatabase
import dev.voxbox.client.data.OutboxEntity
import dev.voxbox.client.data.OutboxRepository
import dev.voxbox.client.data.DeadlineEntity
import dev.voxbox.client.data.ScheduleDatabase
import dev.voxbox.client.data.ScheduleRepository
import dev.voxbox.client.data.ScheduleSyncParser
import dev.voxbox.client.location.AndroidOnDemandLocationProvider
import dev.voxbox.client.location.OnDemandLocationProvider
import dev.voxbox.client.net.PairingConfig
import dev.voxbox.client.net.PcmFraming
import dev.voxbox.client.net.ReconnectPolicy
import dev.voxbox.client.net.VoxboxWsClient
import dev.voxbox.client.schedule.DeadlineNotifications
import dev.voxbox.client.schedule.DeadlineScheduler
import dev.voxbox.client.service.LocalCommands
import dev.voxbox.client.ui.MainActivity
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineExceptionHandler
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import okhttp3.OkHttpClient
import org.json.JSONObject
import java.security.SecureRandom
import java.util.UUID

/**
 * Unified foreground voice service owning mic capture with AEC, earbud MediaButtonTrigger,
 * private headphones-only AudioTrack playback with transient audio focus ducking,
 * race-free OkHttp WSS reconnects, serialized Room outbox, silent results, and opt-in
 * on-demand foreground location responses.
 */
class VoiceService : Service() {

    inner class LocalBinder : Binder() {
        fun getService(): VoiceService = this@VoiceService
    }

    private val binder = LocalBinder()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(
        SupervisorJob() + Dispatchers.IO + CoroutineExceptionHandler { _, err ->
            Log.w(TAG, "background voice task failed", err)
        }
    )
    /** Single-consumer queue so text commands are handled and queued in send order. */
    private val commandQueue = Channel<String>(Channel.UNLIMITED)
    private val jitter = SecureRandom()

    private val _uiState = MutableStateFlow(VoiceUiState())
    val uiState: StateFlow<VoiceUiState> = _uiState.asStateFlow()

    private var outboxDb: OutboxDatabase? = null
    private var outboxRepo: OutboxRepository? = null
    private val outboxSendMutex = Mutex()
    private val sentInSession = HashSet<String>()

    private var scheduleDb: ScheduleDatabase? = null
    private var scheduleRepo: ScheduleRepository? = null
    private var localCommands: LocalCommands? = null
    private var privacyWatchers: PrivacyWatchers? = null
    @Volatile private var reconnectNoticeShown: Boolean = false

    private var audioEngine: AudioEngine? = null
    private var mediaTrigger: MediaButtonTrigger? = null
    private var routeWatcher: AudioRoute.Watcher? = null
    private var netCallback: ConnectivityManager.NetworkCallback? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var pairingConfig: PairingConfig? = null

    private val connLock = Any()
    private var connGeneration: Long = 0L
    private var wsClient: VoxboxWsClient? = null
    private var sharedOkHttpClient: OkHttpClient? = null
    private var sharedClientConfig: PairingConfig? = null
    private var activeNetworkKey: Any? = null
    private var networkLost: Boolean = false
    private var reconnectAttempt: Int = 0
    private var reconnectScheduled: Boolean = false
    private var helloCompleted: Boolean = false

    private val bargeGate = BargeGate()

    @Volatile private var sessionActive: Boolean = false
    @Volatile private var stopping: Boolean = false
    @Volatile private var playAllowed: Boolean = false
    @Volatile private var callActive: Boolean = false
    @Volatile private var activeTurnId: String? = null
    @Volatile private var currentTurnSpokenText: String = ""
    @Volatile private var suppressedTurnSeq: Long = 0L

    private lateinit var locationProvider: OnDemandLocationProvider
    private var pendingLocationRequest: OnDemandLocationProvider.Cancellable? = null

    internal var locationProviderOverride: OnDemandLocationProvider? = null
    internal var wsClientOverrideForTest: VoxboxWsClient? = null
    internal var wsFactoryOverrideForTest: ((PairingConfig, VoxboxWsClient.Listener, OkHttpClient) -> VoxboxWsClient)? = null
    internal var audioEngineOverrideForTest: AudioEngine? = null

    private val reconnectRunnable = Runnable {
        synchronized(connLock) {
            reconnectScheduled = false
            if (sessionActive && !stopping && wsClient?.isOpen != true) {
                _uiState.update { it.copy(connectionState = "reconnecting", voiceState = "reconnecting") }
                connectSocketLocked(resetBackoff = false)
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        outboxDb = OutboxDatabase.create(this)
        outboxRepo = OutboxRepository(outboxDb!!.outboxDao())
        scheduleDb = ScheduleDatabase.create(this)
        scheduleRepo = ScheduleRepository(scheduleDb!!.deadlineDao())
        localCommands = LocalCommands(this, scheduleRepo!!)
        startCommandQueue()
        locationProvider = locationProviderOverride ?: AndroidOnDemandLocationProvider(this)
        createNotificationChannel()
        DeadlineNotifications.ensureChannel(this)
        loadSavedPrefs()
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
        runCatching { scheduleDb?.close() }
        super.onDestroy()
    }

    private fun currentLocationProvider(): OnDemandLocationProvider =
        locationProviderOverride ?: locationProvider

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

    fun setLocationOptIn(enabled: Boolean): Boolean {
        val provider = currentLocationProvider()
        if (enabled && !provider.hasPermission()) {
            persistLocationOptIn(false)
            _uiState.update {
                it.copy(locationOptIn = false, locationStatus = "location permission required")
            }
            return false
        }
        persistLocationOptIn(enabled)
        activeWsClient()?.sendJson(JSONObject().put("type", "location_mode").put("enabled", enabled))
        if (!enabled) {
            pendingLocationRequest?.cancel()
            pendingLocationRequest = null
        }
        _uiState.update {
            it.copy(
                locationOptIn = enabled,
                locationStatus = if (enabled) "on-demand ready" else "off",
            )
        }
        if (sessionActive && !stopping) {
            runCatching { startForegroundCompat() }
        }
        return true
    }

    private fun persistLocationOptIn(enabled: Boolean) {
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
            .putBoolean(KEY_LOCATION_OPT_IN, enabled)
            .apply()
    }

    private fun loadSavedPrefs() {
        val prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
        val raw = prefs.getString(KEY_PAIRING_RAW, null).orEmpty()
        if (raw.isNotBlank()) {
            pairingConfig = runCatching { PairingConfig.parse(raw) }.getOrNull()
        }
        val savedLocOptIn = prefs.getBoolean(KEY_LOCATION_OPT_IN, false)
        val effectiveLocOptIn = savedLocOptIn && currentLocationProvider().hasPermission()
        if (savedLocOptIn && !effectiveLocOptIn) {
            persistLocationOptIn(false)
        }
        _uiState.update {
            it.copy(
                pairingConfigured = pairingConfig != null,
                locationOptIn = effectiveLocOptIn,
                locationStatus = if (effectiveLocOptIn) "on-demand ready" else "off",
            )
        }
    }

    fun startSession() {
        if (sessionActive) return
        val cfg = pairingConfig
        if (cfg == null) {
            _uiState.update { it.copy(voiceState = "pair required") }
            return
        }
        synchronized(connLock) {
            stopping = false
            sessionActive = true
            reconnectAttempt = 0
            reconnectScheduled = false
            helloCompleted = false
            activeNetworkKey = null
            networkLost = false
        }
        reconnectNoticeShown = false

        val initialRoute = AudioRoute.current(this)
        playAllowed = initialRoute == AudioRoute.HEADPHONES
        _uiState.update {
            it.copy(
                sessionActive = true,
                connectionState = "connecting",
                voiceState = "connecting",
                route = initialRoute,
                playbackSuppressed = false,
                suppressedReason = "",
            )
        }

        startForegroundCompat()
        acquireWakeLock()
        startMediaTrigger()
        startAudio()
        startPrivacyWatchers()
        watchRoute()
        watchNetwork()
        scope.launch { scheduleRepo?.let { DeadlineScheduler.resync(this@VoiceService, it) } }
        synchronized(connLock) {
            connectSocketLocked(resetBackoff = true)
        }
    }

    fun stopSession(stopSelf: Boolean = true) {
        val clientToClose: VoxboxWsClient?
        val httpToClose: OkHttpClient?
        synchronized(connLock) {
            stopping = true
            sessionActive = false
            playAllowed = false
            connGeneration += 1
            mainHandler.removeCallbacks(reconnectRunnable)
            reconnectScheduled = false
            reconnectAttempt = 0
            helloCompleted = false
            activeNetworkKey = null
            networkLost = false
            clientToClose = wsClient
            wsClient = null
            httpToClose = sharedOkHttpClient
            sharedOkHttpClient = null
            sharedClientConfig = null
        }

        pendingLocationRequest?.cancel()
        pendingLocationRequest = null

        netCallback?.let { cb ->
            netCallback = null
            runCatching {
                val cm = getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
                cm?.unregisterNetworkCallback(cb)
            }
        }
        routeWatcher?.stop()
        routeWatcher = null

        privacyWatchers?.stop()
        privacyWatchers = null

        mediaTrigger?.stop()
        mediaTrigger = null

        clientToClose?.close(immediate = false)
        httpToClose?.let { http ->
            runCatching { http.connectionPool.evictAll() }
            runCatching { http.dispatcher.executorService.shutdown() }
        }

        audioEngine?.release()
        audioEngine = null
        bargeGate.reset()
        activeTurnId = null
        currentTurnSpokenText = ""

        scope.launch {
            outboxSendMutex.withLock {
                sentInSession.clear()
            }
        }

        releaseWakeLock()
        runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }

        _uiState.update {
            it.copy(
                sessionActive = false,
                connectionState = "disconnected",
                voiceState = "idle",
                playbackSuppressed = false,
                suppressedReason = "",
            )
        }
        if (stopSelf) stopSelf()
    }

    /** Instant barge-in: flushes AudioTrack immediately, restores audio focus, notifies gateway. */
    fun triggerBargeIn(reason: String = "manual_barge_in") {
        audioEngine?.flushPlayback()
        bargeGate.reset()
        val turnId = activeTurnId
        activeTurnId = null
        currentTurnSpokenText = ""
        activeWsClient()?.sendJson(JSONObject().apply {
            put("type", "barge_in")
            put("reason", reason)
            if (!turnId.isNullOrBlank()) put("turn_id", turnId)
        })
        _uiState.update { it.copy(voiceState = "listening") }
    }

    private fun interruptLocalPlaybackOnDisconnect() {
        audioEngine?.flushPlayback()
        bargeGate.reset()
        activeTurnId = null
        currentTurnSpokenText = ""
    }

    /**
     * Send a text command. Clock/timer/local-status commands run on-device and are never queued
     * to the server; everything else keeps the existing Room outbox queue.
     */
    fun sendTextCommand(text: String) {
        val clean = text.trim()
        if (clean.isEmpty()) return
        commandQueue.trySend(clean)
    }

    /** Serializes command handling so FIFO order matches the order the user sent prompts. */
    private fun startCommandQueue() {
        scope.launch {
            for (command in commandQueue) {
                try {
                    executeTextCommand(command)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    // One failed command must not stall every later prompt in the queue.
                    Log.w(TAG, "command failed", e)
                }
            }
        }
    }

    /** Visible for testing: true when the command was handled locally (not queued). */
    internal suspend fun executeTextCommand(clean: String): Boolean {
        if (isMissedQuestion(clean)) {
            publishLocalReply(buildMissedReply(), kind = "missed_reply")
            return true
        }
        val local = localCommands?.handle(clean)
        if (local != null) {
            publishLocalReply(local, kind = "local_command")
            return true
        }
        val msgId = "and-${UUID.randomUUID()}"
        val payload = JSONObject().apply {
            put("type", "text")
            put("text", clean)
            put("client_msg_id", msgId)
        }.toString()
        val repo = outboxRepo
        if (repo == null) return false
        outboxSendMutex.withLock {
            val pending = repo.enqueueAndPending(msgId, payload)
            _uiState.update { it.copy(outboxCount = pending.size) }
            sendPendingLocked(pending)
        }
        return false
    }

    internal suspend fun pendingOutboxCount(): Int = outboxRepo?.size() ?: 0

    private fun isMissedQuestion(text: String): Boolean {
        val norm = text.trim().lowercase().replace(Regex("\\s+"), " ")
        return norm in setOf(
            "what did i miss",
            "what did i miss?",
            "what have i missed",
            "what have i missed?",
            "anything i miss",
            "catch me up",
        )
    }

    /** Local reply goes straight into the transcript/silent-result list; no server round-trip. */
    private fun publishLocalReply(text: String, kind: String) {
        val item = SilentResult(
            id = "local:${kind}:${System.nanoTime()}",
            kind = kind,
            title = if (kind == "missed_reply") "What you missed" else "Local",
            text = text,
            status = "local",
        )
        _uiState.update {
            it.copy(
                lastReply = text,
                silentResults = upsertSilentResultList(it.silentResults, item),
            )
        }
    }

    /**
     * Flush private playback before answering so a locked/ringing phone cannot keep speaking,
     * and record the in-flight reply as unread (kind unread_reply) for later review.
     */
    private suspend fun buildMissedReply(): String {
        val inFlight = currentTurnSpokenText.ifBlank {
            _uiState.value.lastReply.takeIf { _uiState.value.playbackSuppressed || activeTurnId != null }.orEmpty()
        }
        val wasPlaying = audioEngine?.isActivelyPlaying() == true
        audioEngine?.flushPlayback()
        bargeGate.reset()
        activeTurnId = null
        currentTurnSpokenText = ""
        if (wasPlaying && inFlight.isNotBlank()) {
            _uiState.update { st ->
                val unread = SilentResult(
                    id = "unread:${System.nanoTime()}",
                    kind = "unread_reply",
                    title = "Unread reply",
                    text = inFlight,
                    status = "unread",
                )
                st.copy(
                    silentResults = upsertSilentResultList(st.silentResults, unread),
                )
            }
        }

        val queued = outboxRepo?.pending().orEmpty()
        val queuedTexts = queued.mapNotNull { entity ->
            runCatching { JSONObject(entity.payloadJson).optString("text", "") }
                .getOrNull()?.takeIf { it.isNotBlank() }
        }
        val now = System.currentTimeMillis()
        // List what already fired plus anything about to fire soon, so "what did I miss" is
        // useful while offline instead of only reporting overdue rows.
        val deadlines = scheduleRepo?.all().orEmpty().filter {
            it.status == "active" &&
                (it.localFired || (it.dueAtMs > 0L && it.dueAtMs <= now + UPCOMING_DEADLINE_WINDOW_MS))
        }
        val deadlineParts = deadlines.take(5).map { d ->
            val name = d.label.ifBlank { d.kind }
            val remainingMs = d.dueAtMs - now
            val whenText = when {
                d.kind == "timer" && remainingMs > 0L -> "${(remainingMs / 1000L).coerceAtLeast(1L)}s left"
                d.kind == "timer" -> "done"
                d.localFired || (d.dueAtMs > 0L && remainingMs <= 0L) -> "overdue"
                d.timeStr.isNotBlank() -> d.timeStr
                else -> d.kind
            }
            "$name ($whenText)"
        }

        val parts = mutableListOf<String>()
        if (inFlight.isNotBlank()) parts.add("Unread reply: ${inFlight.take(200)}")
        if (queued.isNotEmpty()) {
            val summary = queuedTexts.take(3).joinToString("; ").ifBlank { "${queued.size} queued" }
            parts.add("${queued.size} prompt(s) still queued: $summary")
        }
        if (deadlineParts.isNotEmpty()) parts.add("Deadlines: ${deadlineParts.joinToString(", ")}")
        if (parts.isEmpty()) parts.add("Nothing missed.")
        return parts.joinToString(". ")
    }

    /** One-shot reconnect status shown once per reconnect cycle. */
    internal fun applyReconnectSummary(promptCount: Int) {
        if (promptCount <= 0 || reconnectNoticeShown) return
        reconnectNoticeShown = true
        val notice = "connection's back. your $promptCount prompts are running."
        _uiState.update { it.copy(connectionNotice = notice) }
        showSilentNotification("reconnect-summary", getString(R.string.app_name), notice)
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
            outboxSendMutex.withLock {
                val repo = outboxRepo ?: return@withLock
                val pending = repo.enqueueAndPending(clientMsgId, payloadJson)
                _uiState.update { it.copy(outboxCount = pending.size) }
                sendPendingLocked(pending)
            }
        }
    }

    private fun drainOutbox(resetSentTracking: Boolean = true) {
        scope.launch {
            outboxSendMutex.withLock {
                if (resetSentTracking) sentInSession.clear()
                val repo = outboxRepo ?: return@withLock
                val pending = repo.pending()
                _uiState.update { it.copy(outboxCount = pending.size) }
                sendPendingLocked(pending)
            }
        }
    }

    private fun sendPendingLocked(pending: List<OutboxEntity>) {
        val client = activeWsClient() ?: return
        if (!client.isOpen) return
        val ready = synchronized(connLock) { helloCompleted }
        if (!ready) return
        for (item in pending) {
            if (item.clientMsgId in sentInSession) continue
            if (!client.sendRawJson(item.payloadJson)) break
            sentInSession.add(item.clientMsgId)
        }
    }

    private fun refreshOutboxCount() {
        scope.launch {
            outboxSendMutex.withLock {
                val count = outboxRepo?.size() ?: 0
                _uiState.update { it.copy(outboxCount = count) }
            }
        }
    }

    internal suspend fun scheduleSnapshot(): List<DeadlineEntity> = scheduleRepo?.all().orEmpty()

    /** Visible for testing: apply a schedule_sync frame synchronously. */
    internal suspend fun applyScheduleFrame(obj: JSONObject) {
        val repo = scheduleRepo ?: return
        repo.applySnapshot(ScheduleSyncParser.parse(obj))
        DeadlineScheduler.resync(this, repo)
    }

    /**
     * Re-arms local alarms after reconnect and acknowledges deadlines already fired on-device.
     * result_ack is the existing control frame the server uses to mark an event delivered; it is
     * sent once connected so the server stops re-delivering the same deadline notification.
     */
    internal suspend fun syncScheduleAndAckLocallyFired() {
        val repo = scheduleRepo ?: return
        DeadlineScheduler.resync(this, repo)
        val client = activeWsClient()
        if (client == null || !client.isOpen) return
        for (row in repo.localFired()) {
            val ack = JSONObject().apply {
                put("type", "result_ack")
                put("event_id", row.protocolEventId.ifBlank { row.eventId })
            }
            if (client.sendJson(ack)) {
                repo.clearLocalFired(row.eventId, row.fireSeq)
            }
        }
    }

    private fun activeWsClient(): VoxboxWsClient? =
        synchronized(connLock) { wsClient } ?: wsClientOverrideForTest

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
        val engine = audioEngineOverrideForTest ?: AudioEngine(
            this,
            onPlaybackSuppressed = { reason, wasPlaying -> onPlaybackSuppressed(reason, wasPlaying) },
        )
        audioEngine = engine
        engine.setPlaybackDoneListener { drainedTurnId ->
            mainHandler.post {
                if (!sessionActive || stopping) return@post
                val turnId = drainedTurnId ?: activeTurnId
                if (activeTurnId == turnId) {
                    activeTurnId = null
                    currentTurnSpokenText = ""
                }
                val client = activeWsClient()
                if (client != null && client.isOpen) {
                    client.sendJson(JSONObject().apply {
                        put("type", "playback_done")
                        put("turn_id", turnId.orEmpty())
                    })
                }
                if (_uiState.value.connectionState == "connected") {
                    _uiState.update { it.copy(voiceState = "listening") }
                }
            }
        }
        runCatching {
            engine.startMic(object : AudioEngine.MicListener {
                override fun onFrame(pcm: ByteArray, length: Int) {
                    activeWsClient()?.sendAudioPcm(pcm, length, AudioEngine.SAMPLE_RATE)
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

    private fun startPrivacyWatchers() {
        if (privacyWatchers != null) return
        privacyWatchers = PrivacyWatchers(
            this,
            onCallActive = { active -> onCallStateChanged(active) },
            onInterrupt = { reason -> onPrivacyInterrupt(reason) },
        ).apply { start() }
    }

    private fun onCallStateChanged(active: Boolean) {
        if (callActive == active) return
        callActive = active
        activeWsClient()?.sendJson(JSONObject().apply {
            put("type", "call")
            put("active", active)
        })
    }

    /**
     * Privacy flush path used by screen-lock / incoming-call watchers and AudioEngine focus loss.
     * Any reply that was speaking is recorded as unread so "what did I miss?" can replay it.
     */
    internal fun onPrivacyInterrupt(reason: String) {
        val wasPlaying = audioEngine?.isActivelyPlaying() == true
        flushForPrivacy(reason, wasPlaying)
    }

    internal fun onPlaybackSuppressed(reason: String, wasPlaying: Boolean) {
        flushForPrivacy(reason, wasPlaying)
    }

    private fun flushForPrivacy(reason: String, wasPlaying: Boolean) {
        val text = currentTurnSpokenText
        audioEngine?.flushPlayback()
        bargeGate.reset()
        activeTurnId = null
        currentTurnSpokenText = ""
        if (wasPlaying && text.isNotBlank()) {
            val item = SilentResult(
                id = "unread:${System.nanoTime()}",
                kind = "unread_reply",
                title = "Unread reply",
                text = text,
                status = "unread",
            )
            _uiState.update { st ->
                st.copy(
                    playbackSuppressed = true,
                    suppressedReason = reason,
                    silentResults = upsertSilentResultList(st.silentResults, item),
                )
            }
        } else {
            _uiState.update { it.copy(playbackSuppressed = true, suppressedReason = reason) }
        }
    }

    private fun watchRoute() {
        routeWatcher = AudioRoute.watch(this) { newRoute ->
            onRouteChanged(newRoute)
        }
    }

    internal fun onRouteChanged(newRoute: String) {
        val allowed = newRoute == AudioRoute.HEADPHONES
        val wasPlaying = audioEngine?.isActivelyPlaying() == true
        playAllowed = allowed
        if (!allowed) {
            audioEngine?.flushPlayback()
            bargeGate.reset()
            if (wasPlaying) {
                recordSuppressedPlayback("Headphones disconnected")
            }
        } else {
            _uiState.update { it.copy(playbackSuppressed = false, suppressedReason = "") }
        }
        audioEngine?.refreshCommunication()
        activeWsClient()?.sendJson(JSONObject().apply {
            put("type", "route")
            put("route", newRoute)
        })
        _uiState.update { it.copy(route = newRoute) }
    }

    private fun watchNetwork() {
        runCatching {
            val cm = getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager ?: return
            synchronized(connLock) {
                activeNetworkKey = runCatching { cm.activeNetwork }.getOrNull()
                networkLost = false
            }
            val cb = object : ConnectivityManager.NetworkCallback() {
                override fun onAvailable(network: Network) {
                    mainHandler.post { onNetworkAvailable(network) }
                }

                override fun onLost(network: Network) {
                    mainHandler.post { onNetworkLost(network) }
                }
            }
            cm.registerDefaultNetworkCallback(cb)
            netCallback = cb
        }
    }

    internal fun onNetworkAvailable(networkKey: Any?) {
        synchronized(connLock) {
            if (!sessionActive || stopping) return
            val prev = activeNetworkKey
            val wasLost = networkLost
            activeNetworkKey = networkKey
            networkLost = false
            val shouldReconnect = reconnectScheduled ||
                wsClient == null ||
                wasLost ||
                (prev != null && prev != networkKey)
            if (!shouldReconnect) return
            interruptLocalPlaybackOnDisconnect()
            connectSocketLocked(resetBackoff = true)
        }
    }

    internal fun onNetworkLost(networkKey: Any?) {
        val oldClient: VoxboxWsClient?
        synchronized(connLock) {
            if (!sessionActive || stopping) return
            if (activeNetworkKey != null && networkKey != null && activeNetworkKey != networkKey) {
                return
            }
            networkLost = true
            activeNetworkKey = null
            connGeneration += 1
            helloCompleted = false
            oldClient = wsClient
            wsClient = null
            interruptLocalPlaybackOnDisconnect()
            _uiState.update { it.copy(connectionState = "reconnecting", voiceState = "reconnecting") }
            scheduleReconnectLocked()
        }
        oldClient?.close(immediate = true)
        scope.launch {
            outboxSendMutex.withLock { sentInSession.clear() }
        }
    }

    private fun getOrBuildHttpClientLocked(cfg: PairingConfig): OkHttpClient {
        val existing = sharedOkHttpClient
        if (existing != null && sharedClientConfig == cfg) {
            return existing
        }
        existing?.let { old ->
            runCatching { old.connectionPool.evictAll() }
            runCatching { old.dispatcher.executorService.shutdown() }
        }
        val built = VoxboxWsClient.buildClient(cfg)
        sharedOkHttpClient = built
        sharedClientConfig = cfg
        return built
    }

    private fun connectSocketLocked(resetBackoff: Boolean) {
        val cfg = pairingConfig ?: return
        if (!sessionActive || stopping) return
        mainHandler.removeCallbacks(reconnectRunnable)
        reconnectScheduled = false
        if (resetBackoff) reconnectAttempt = 0

        val gen = ++connGeneration
        helloCompleted = false
        val previous = wsClient
        wsClient = null
        previous?.close(immediate = true)

        val okHttp = getOrBuildHttpClientLocked(cfg)
        val listener = object : VoxboxWsClient.Listener {
            override fun onOpen() {
                synchronized(connLock) {
                    if (gen != connGeneration || !sessionActive || stopping) return
                    reconnectAttempt = 0
                }
                _uiState.update { it.copy(connectionState = "connected") }
            }

            override fun onControlFrame(json: JSONObject) {
                val active = synchronized(connLock) { gen == connGeneration && sessionActive && !stopping }
                if (!active) return
                handleControlFrame(json)
            }

            override fun onAudioFrame(audio: PcmFraming.DecodedAudio) {
                val active = synchronized(connLock) { gen == connGeneration && sessionActive && !stopping }
                if (!active) return
                handleIncomingAudioFrame(audio)
            }

            override fun onClosed(reason: String) {
                mainHandler.post {
                    synchronized(connLock) {
                        if (gen != connGeneration || !sessionActive || stopping) return@post
                        if (reason == "pair required") {
                            stopSession(stopSelf = false)
                            _uiState.update { it.copy(connectionState = reason, voiceState = reason) }
                            return@post
                        }
                        interruptLocalPlaybackOnDisconnect()
                        wsClient = null
                        helloCompleted = false
                        _uiState.update {
                            it.copy(connectionState = "reconnecting", voiceState = "reconnecting")
                        }
                        scheduleReconnectLocked()
                    }
                    scope.launch {
                        outboxSendMutex.withLock { sentInSession.clear() }
                    }
                }
            }
        }

        val client = wsFactoryOverrideForTest?.invoke(cfg, listener, okHttp)
            ?: VoxboxWsClient(cfg, listener, okHttp)
        wsClient = client
        client.connect(route = _uiState.value.route, inCall = callActive)
    }

    private fun scheduleReconnectLocked() {
        if (reconnectScheduled || !sessionActive || stopping) return
        reconnectScheduled = true
        val delay = ReconnectPolicy.delayMs(reconnectAttempt++, jitter.nextDouble())
        mainHandler.postDelayed(reconnectRunnable, delay)
    }

    internal fun handleIncomingAudioFrame(audio: PcmFraming.DecodedAudio) {
        val engine = audioEngine
        if (!playAllowed) {
            recordSuppressedPlayback("Headphones required (speaker route)")
            return
        }
        if (engine != null) {
            val played = engine.writePlayback(audio.pcm, audio.pcm.size, audio.sampleRate, activeTurnId)
            if (!played) {
                val reason = if (AudioRoute.current(this) != AudioRoute.HEADPHONES) {
                    "Headphones required (speaker route)"
                } else {
                    "Audio focus unavailable"
                }
                recordSuppressedPlayback(reason)
                return
            }
        }
        _uiState.update {
            it.copy(
                voiceState = "speaking",
                playbackSuppressed = false,
                suppressedReason = "",
            )
        }
    }

    private fun recordSuppressedPlayback(reason: String) {
        val key = "suppressed:${activeTurnId ?: suppressedTurnSeq}"
        val text = currentTurnSpokenText
            .ifBlank { _uiState.value.lastReply }
            .ifBlank { "Audio playback suppressed ($reason)" }
        _uiState.update { st ->
            val item = SilentResult(
                id = key,
                kind = "suppressed_playback",
                title = "Silent Reply",
                text = text,
                status = "suppressed",
            )
            st.copy(
                playbackSuppressed = true,
                suppressedReason = reason,
                silentResults = upsertSilentResultList(st.silentResults, item),
            )
        }
    }

    private fun updateSuppressedTextIfActive(newText: String) {
        if (newText.isBlank() || !_uiState.value.playbackSuppressed) return
        val key = "suppressed:${activeTurnId ?: suppressedTurnSeq}"
        _uiState.update { st ->
            val existing = st.silentResults.firstOrNull { it.id == key } ?: return@update st
            st.copy(silentResults = upsertSilentResultList(st.silentResults, existing.copy(text = newText)))
        }
    }

    private fun upsertSilentResult(item: SilentResult) {
        _uiState.update { st ->
            st.copy(silentResults = upsertSilentResultList(st.silentResults, item))
        }
    }

    private fun upsertSilentResultList(current: List<SilentResult>, item: SilentResult): List<SilentResult> =
        (listOf(item) + current.filterNot { it.id == item.id }).take(MAX_SILENT_RESULTS)

    private fun handleLocationRequest() {
        val provider = currentLocationProvider()
        if (!_uiState.value.locationOptIn) {
            _uiState.update { it.copy(locationStatus = "location ignored (opt-in off)") }
            return
        }
        if (!provider.hasPermission()) {
            persistLocationOptIn(false)
            _uiState.update {
                it.copy(locationOptIn = false, locationStatus = "location ignored (permission missing)")
            }
            return
        }
        pendingLocationRequest?.cancel()
        _uiState.update { it.copy(locationStatus = "fetching foreground fix...") }
        pendingLocationRequest = provider.fetchOnce(OnDemandLocationProvider.DEFAULT_TIMEOUT_MS) { fix ->
            mainHandler.post {
                pendingLocationRequest = null
                if (stopping || !_uiState.value.locationOptIn || !provider.hasPermission()) {
                    return@post
                }
                if (fix == null) {
                    _uiState.update { it.copy(locationStatus = "location unavailable") }
                    return@post
                }
                val payload = JSONObject().apply {
                    put("type", "loc")
                    put("lat", fix.lat)
                    put("lon", fix.lon)
                    put("accuracy_m", fix.accuracyM)
                    put("ts_ms", fix.tsMs)
                }
                activeWsClient()?.sendJson(payload)
                _uiState.update { it.copy(locationStatus = "shared fix (±${fix.accuracyM.toInt()}m)") }
            }
        }
    }

    /** Visible for testing: dispatches inbound server JSON control frames. */
    fun handleControlFrame(obj: JSONObject) {
        val turnId = obj.optString("turn_id", "").ifBlank { null }
        when (obj.optString("type")) {
            "hello" -> {
                synchronized(connLock) { helloCompleted = true }
                _uiState.update { it.copy(connectionState = "connected", voiceState = "listening") }
                if (_uiState.value.locationOptIn) {
                    activeWsClient()?.sendJson(JSONObject().put("type", "location_mode").put("enabled", true))
                }
                drainOutbox(resetSentTracking = true)
                scope.launch {
                    val queued = outboxRepo?.size() ?: 0
                    applyReconnectSummary(queued)
                }
                scope.launch { syncScheduleAndAckLocallyFired() }
            }
            "state" -> _uiState.update { it.copy(voiceState = obj.optString("state", it.voiceState)) }
            "asr" -> {
                if (turnId != null && activeTurnId == null) activeTurnId = turnId
                _uiState.update { it.copy(lastTranscript = obj.optString("text", "")) }
            }
            "reply_open" -> {
                activeTurnId = turnId
                currentTurnSpokenText = ""
                suppressedTurnSeq += 1
                _uiState.update { it.copy(lastReply = "") }
            }
            "reply_delta" -> {
                if (turnId != null && activeTurnId == null) activeTurnId = turnId
                val delta = obj.optString("text", "")
                _uiState.update { st ->
                    val updated = st.lastReply + delta
                    st.copy(lastReply = updated)
                }
                updateSuppressedTextIfActive(_uiState.value.lastReply)
            }
            "say" -> {
                if (turnId != null && activeTurnId == null) activeTurnId = turnId
                val spoken = obj.optString("text", "")
                if (spoken.isNotEmpty()) {
                    currentTurnSpokenText = spoken
                    _uiState.update { if (it.lastReply.isEmpty()) it.copy(lastReply = spoken) else it }
                    updateSuppressedTextIfActive(spoken)
                }
            }
            "barge_in" -> {
                audioEngine?.flushPlayback()
                bargeGate.reset()
                activeTurnId = null
                currentTurnSpokenText = ""
                _uiState.update { it.copy(voiceState = "listening") }
            }
            "playback_done" -> {
                if (audioEngine?.isActivelyPlaying() != true) {
                    _uiState.update {
                        if (it.connectionState == "connected" || it.connectionState == "disconnected") {
                            it.copy(voiceState = "listening")
                        } else it
                    }
                }
            }
            "job_result" -> {
                val jobId = obj.optString("job_id", "").ifBlank {
                    obj.optString("id", UUID.randomUUID().toString())
                }
                val text = obj.optString("text", "")
                val status = obj.optString("status", "done").ifBlank { "done" }
                val title = obj.optString("title", "Job $jobId").ifBlank { "Job $jobId" }
                upsertSilentResult(
                    SilentResult(
                        id = "job:$jobId",
                        kind = "job_result",
                        title = title,
                        text = text,
                        status = status,
                    )
                )
                val eventId = obj.optString("event_id")
                if (eventId.isNotBlank()) {
                    showSilentNotification(eventId, title, text)
                    activeWsClient()?.sendJson(JSONObject().put("type", "result_ack").put("event_id", eventId))
                }
            }
            "location_request" -> handleLocationRequest()
            "schedule_sync" -> scope.launch { applyScheduleFrame(obj) }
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
                        outboxSendMutex.withLock {
                            outboxRepo?.ack(id)
                            sentInSession.remove(id)
                            val count = outboxRepo?.size() ?: 0
                            _uiState.update { it.copy(outboxCount = count) }
                        }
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

    private fun showSilentNotification(eventId: String, title: String, text: String) {
        val manager = getSystemService(NotificationManager::class.java) ?: return
        if (!manager.areNotificationsEnabled()) return
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val notification = Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_voxbox).setContentTitle(title)
            .setContentText(text.take(120)).setStyle(Notification.BigTextStyle().bigText(text.take(2048)))
            .setContentIntent(open).setAutoCancel(true).setOnlyAlertOnce(true)
            .setVisibility(Notification.VISIBILITY_SECRET).build()
        runCatching { manager.notify(eventId, 1, notification) }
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
            var fgsTypes = ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE or
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            if (_uiState.value.locationOptIn && currentLocationProvider().hasPermission()) {
                fgsTypes = fgsTypes or ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION
            }
            runCatching { startForeground(NOTIF_ID, notif, fgsTypes) }
                .onFailure {
                    startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
                }
        } else if (Build.VERSION.SDK_INT >= 29) {
            val locationType = if (_uiState.value.locationOptIn && currentLocationProvider().hasPermission())
                ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION else 0
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE or locationType)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }

    companion object {
        private const val TAG = "VoiceService"
        const val ACTION_START = "dev.voxbox.client.action.START"
        const val ACTION_STOP = "dev.voxbox.client.action.STOP"
        private const val CHANNEL_ID = "voxbox_voice"
        private const val NOTIF_ID = 42
        private const val PREFS_NAME = "voxbox_prefs"
        private const val KEY_PAIRING_RAW = "pairing_raw"
        private const val KEY_LOCATION_OPT_IN = "location_opt_in"
        private const val MAX_SILENT_RESULTS = 25
        /** Timers/reminders inside this window are reported by "what did I miss" while offline. */
        private const val UPCOMING_DEADLINE_WINDOW_MS = 60L * 60L * 1000L
    }
}
