package dev.voxbox.client

import android.content.Context
import android.os.Looper
import androidx.test.core.app.ApplicationProvider
import dev.voxbox.client.audio.AudioEngine
import dev.voxbox.client.audio.AudioRoute
import dev.voxbox.client.location.LocationFix
import dev.voxbox.client.location.OnDemandLocationProvider
import dev.voxbox.client.net.PairingConfig
import dev.voxbox.client.net.PcmFraming
import dev.voxbox.client.net.VoxboxWsClient
import dev.voxbox.client.service.VoiceService
import okhttp3.OkHttpClient
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class LocationAndSilentResultsTest {

    private class FakeWsClient(
        cfg: PairingConfig,
        private val listener: Listener,
        okHttp: OkHttpClient,
    ) : VoxboxWsClient(cfg, listener, okHttp) {
        var openState: Boolean = true
        val sentFrames = mutableListOf<JSONObject>()

        override val isOpen: Boolean
            get() = openState

        override fun connect(route: String, inCall: Boolean) = Unit

        override fun sendRawJson(raw: String): Boolean {
            if (!openState) return false
            sentFrames.add(JSONObject(raw))
            return true
        }

        override fun close(immediate: Boolean) {
            openState = false
        }

        fun emitOpenAndHello() {
            openState = true
            listener.onOpen()
            listener.onControlFrame(JSONObject("""{"type":"hello","status":"ready"}"""))
        }
    }

    private class SpyAudioEngine(context: Context) : AudioEngine(context) {
        var routeAllowed: Boolean = true
        var writeCalls: Int = 0
        var flushCalls: Int = 0
        var activePlaying: Boolean = false
        var lastTurnIdWritten: String? = null
        private var doneCb: ((String?) -> Unit)? = null

        override fun setPlaybackDoneListener(listener: ((turnId: String?) -> Unit)?) {
            doneCb = listener
        }

        override fun startMic(listener: MicListener) = Unit
        override fun refreshCommunication() = Unit

        override fun writePlayback(pcm: ByteArray, length: Int, sampleRate: Int, turnId: String?): Boolean {
            writeCalls += 1
            if (!routeAllowed) return false
            activePlaying = true
            lastTurnIdWritten = turnId
            return true
        }

        override fun flushPlayback() {
            flushCalls += 1
            activePlaying = false
        }

        override fun isActivelyPlaying(): Boolean = activePlaying

        fun fireDrained(turnId: String? = lastTurnIdWritten) {
            activePlaying = false
            doneCb?.invoke(turnId)
        }
    }

    private class FakeLocationProvider(
        var permitted: Boolean = false,
        var fixToReturn: LocationFix? = LocationFix(51.5074, -0.1278, 11.5, 1_734_190_000_000L),
        var autoDeliver: Boolean = true,
    ) : OnDemandLocationProvider {
        var fetchCalls: Int = 0
        var cancelCalls: Int = 0
        var pendingCallback: ((LocationFix?) -> Unit)? = null

        override fun hasPermission(): Boolean = permitted

        override fun fetchOnce(
            timeoutMs: Long,
            onResult: (LocationFix?) -> Unit,
        ): OnDemandLocationProvider.Cancellable {
            fetchCalls += 1
            pendingCallback = onResult
            if (autoDeliver) {
                onResult(fixToReturn)
            }
            return object : OnDemandLocationProvider.Cancellable {
                override fun cancel() {
                    cancelCalls += 1
                    pendingCallback = null
                }
            }
        }
    }

    @Test
    fun jobResultAndSuppressedPlaybackAppearInSilentResultsWithoutAudio() {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        lateinit var ws: FakeWsClient
        val controller = Robolectric.buildService(VoiceService::class.java).create()
        val svc = controller.get()
        val audio = SpyAudioEngine(ctx).apply { routeAllowed = false }
        svc.audioEngineOverrideForTest = audio
        svc.wsFactoryOverrideForTest = { cfg, listener, okHttp ->
            FakeWsClient(cfg, listener, okHttp).also { ws = it }
        }

        assertTrue(svc.savePairing("voxbox://pair?host=127.0.0.1&port=8798&token=t1&tls=0").isSuccess)
        svc.startSession()
        ws.emitOpenAndHello()

        // 1. Incoming job_result renders silently and updates in-place by job_id
        svc.handleControlFrame(
            JSONObject("""{"type":"job_result","job_id":"job-9","text":"Building summary","status":"running"}""")
        )
        svc.handleControlFrame(
            JSONObject("""{"type":"job_result","job_id":"job-9","event_id":"job:9","text":"Summary ready: 3 items","status":"completed"}""")
        )
        assertEquals(1, svc.uiState.value.silentResults.size)
        val jobItem = svc.uiState.value.silentResults.first()
        assertEquals("completed", jobItem.status)
        assertEquals("Summary ready: 3 items", jobItem.text)
        assertTrue(ws.sentFrames.any { it.optString("type") == "result_ack" && it.optString("event_id") == "job:9" })
        assertEquals(0, audio.writeCalls)

        // 2. Speaker route suppresses TTS audio across multiple chunks (deduped to 1 silent result)
        svc.onRouteChanged(AudioRoute.SPEAKER)
        svc.handleControlFrame(JSONObject("""{"type":"reply_open","turn_id":"turn-sup-1"}"""))
        svc.handleControlFrame(JSONObject("""{"type":"say","turn_id":"turn-sup-1","text":"Quiet answer text"}"""))

        val frame = PcmFraming.DecodedAudio(PcmFraming.TAG_SERVER_PCM, 24000, ByteArray(480) { 2 })
        svc.handleIncomingAudioFrame(frame)
        svc.handleIncomingAudioFrame(frame)

        assertEquals(0, audio.writeCalls)
        assertTrue(svc.uiState.value.playbackSuppressed)
        val suppressedItems = svc.uiState.value.silentResults.filter { it.kind == "suppressed_playback" }
        assertEquals(1, suppressedItems.size)
        assertEquals("suppressed", suppressedItems.first().status)
        assertEquals("Quiet answer text", suppressedItems.first().text)

        controller.destroy()
    }

    @Test
    fun realPlaybackDrainSendsPlaybackDoneWithTurnIdAndRouteDropFlushes() {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        lateinit var ws: FakeWsClient
        val controller = Robolectric.buildService(VoiceService::class.java).create()
        val svc = controller.get()
        val audio = SpyAudioEngine(ctx).apply { routeAllowed = true }
        svc.audioEngineOverrideForTest = audio
        svc.wsFactoryOverrideForTest = { cfg, listener, okHttp ->
            FakeWsClient(cfg, listener, okHttp).also { ws = it }
        }

        svc.savePairing("voxbox://pair?host=127.0.0.1&port=8798&token=t1&tls=0")
        svc.startSession()
        ws.emitOpenAndHello()
        svc.onRouteChanged(AudioRoute.HEADPHONES)

        svc.handleControlFrame(JSONObject("""{"type":"reply_open","turn_id":"turn-42"}"""))
        svc.handleControlFrame(JSONObject("""{"type":"say","turn_id":"turn-42","text":"Hello"}"""))
        svc.handleIncomingAudioFrame(PcmFraming.DecodedAudio(PcmFraming.TAG_SERVER_PCM, 24000, ByteArray(320)))

        assertEquals("turn-42", audio.lastTurnIdWritten)
        assertEquals("speaking", svc.uiState.value.voiceState)

        // Server playback_done arrives while local AudioTrack is still draining -> stay speaking
        svc.handleControlFrame(JSONObject("""{"type":"playback_done","turn_id":"turn-42"}"""))
        assertEquals("speaking", svc.uiState.value.voiceState)

        // Real drain completes -> sends playback_done with turn_id
        audio.fireDrained("turn-42")
        Shadows.shadowOf(Looper.getMainLooper()).idle()

        val doneFrame = ws.sentFrames.lastOrNull { it.optString("type") == "playback_done" }
        assertTrue(doneFrame != null)
        assertEquals("turn-42", doneFrame!!.optString("turn_id"))
        assertEquals("listening", svc.uiState.value.voiceState)

        // Route drops to speaker mid-playback -> immediate flush + suppressed silent result
        svc.handleControlFrame(JSONObject("""{"type":"reply_open","turn_id":"turn-43"}"""))
        svc.handleControlFrame(JSONObject("""{"type":"say","turn_id":"turn-43","text":"Private note"}"""))
        svc.handleIncomingAudioFrame(PcmFraming.DecodedAudio(PcmFraming.TAG_SERVER_PCM, 24000, ByteArray(320)))
        val flushesBefore = audio.flushCalls
        svc.onRouteChanged(AudioRoute.SPEAKER)
        assertTrue(audio.flushCalls > flushesBefore)
        assertFalse(audio.activePlaying)
        assertTrue(svc.uiState.value.playbackSuppressed)

        controller.destroy()
    }

    @Test
    fun optInForegroundLocationRespondsOnlyWhenOptedInAndPermitted() {
        lateinit var ws: FakeWsClient
        val locProvider = FakeLocationProvider(permitted = false)
        val controller = Robolectric.buildService(VoiceService::class.java).create()
        val svc = controller.get()
        svc.locationProviderOverride = locProvider
        svc.wsFactoryOverrideForTest = { cfg, listener, okHttp ->
            FakeWsClient(cfg, listener, okHttp).also { ws = it }
        }

        svc.savePairing("voxbox://pair?host=127.0.0.1&port=8798&token=t1&tls=0")
        svc.startSession()
        ws.emitOpenAndHello()

        // Default opted-out: location_request must NOT query location or send loc
        assertFalse(svc.uiState.value.locationOptIn)
        svc.handleControlFrame(JSONObject("""{"type":"location_request"}"""))
        Shadows.shadowOf(Looper.getMainLooper()).idle()
        assertEquals(0, locProvider.fetchCalls)
        assertTrue(ws.sentFrames.none { it.optString("type") == "loc" })

        // Cannot opt in without Android permission
        assertFalse(svc.setLocationOptIn(true))
        assertFalse(svc.uiState.value.locationOptIn)

        // Grant permission + opt in -> single-shot location_request responds with {type:loc,lat,lon,accuracy_m,ts_ms}
        locProvider.permitted = true
        assertTrue(svc.setLocationOptIn(true))
        assertTrue(svc.uiState.value.locationOptIn)

        svc.handleControlFrame(JSONObject("""{"type":"location_request"}"""))
        Shadows.shadowOf(Looper.getMainLooper()).idle()
        assertEquals(1, locProvider.fetchCalls)

        val locFrame = ws.sentFrames.lastOrNull { it.optString("type") == "loc" }
        assertTrue(locFrame != null)
        assertEquals(51.5074, locFrame!!.getDouble("lat"), 1e-6)
        assertEquals(-0.1278, locFrame.getDouble("lon"), 1e-6)
        assertEquals(11.5, locFrame.getDouble("accuracy_m"), 1e-6)
        assertEquals(1_734_190_000_000L, locFrame.getLong("ts_ms"))

        // Opting out mid-flight cancels pending single-shot request
        locProvider.autoDeliver = false
        svc.handleControlFrame(JSONObject("""{"type":"location_request"}"""))
        assertEquals(2, locProvider.fetchCalls)
        svc.setLocationOptIn(false)
        assertEquals(1, locProvider.cancelCalls)

        controller.destroy()
    }
}
