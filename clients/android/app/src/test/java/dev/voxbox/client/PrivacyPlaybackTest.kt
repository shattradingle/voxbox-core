package dev.voxbox.client

import android.content.Context
import android.content.Intent
import android.media.AudioManager
import androidx.test.core.app.ApplicationProvider
import dev.voxbox.client.audio.AudioEngine
import dev.voxbox.client.audio.AudioFocusController
import dev.voxbox.client.audio.AudioRoute
import dev.voxbox.client.audio.PrivacyWatchers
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
class PrivacyPlaybackTest {

    private class FakeFocusBackend : AudioFocusController.FocusBackend {
        var listener: AudioManager.OnAudioFocusChangeListener? = null
        override fun requestTransientDuck(
            usage: Int,
            contentType: Int,
            onFocusChange: AudioManager.OnAudioFocusChangeListener,
        ): Boolean {
            listener = onFocusChange
            return true
        }

        override fun abandon() = Unit
    }

    private class FakeWsClient(
        cfg: PairingConfig,
        private val listener: Listener,
        okHttp: OkHttpClient,
    ) : VoxboxWsClient(cfg, listener, okHttp) {
        override val isOpen: Boolean = true
        override fun connect(route: String, inCall: Boolean) = Unit
        override fun sendRawJson(raw: String): Boolean = true
        override fun close(immediate: Boolean) = Unit

        fun hello() {
            listener.onOpen()
            listener.onControlFrame(JSONObject("""{"type":"hello","status":"ready"}"""))
        }
    }

    private class SpyAudioEngine(context: Context) : AudioEngine(context) {
        var flushCalls: Int = 0
        var activePlaying: Boolean = false

        override fun setPlaybackDoneListener(listener: ((turnId: String?) -> Unit)?) = Unit
        override fun startMic(listener: MicListener) = Unit
        override fun refreshCommunication() = Unit

        override fun writePlayback(pcm: ByteArray, length: Int, sampleRate: Int, turnId: String?): Boolean {
            activePlaying = true
            return true
        }

        override fun flushPlayback() {
            flushCalls += 1
            activePlaying = false
        }

        override fun isActivelyPlaying(): Boolean = activePlaying
        override fun release() = Unit
    }

    @Test
    fun audioEngineReportsLateFocusLossAsPrivacySuppression() {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        var route = AudioRoute.HEADPHONES
        val backend = FakeFocusBackend()
        var reason: String? = null
        var wasPlaying = false
        val engine = AudioEngine(
            context = ctx,
            routeChecker = { route },
            focusBackend = backend,
            onPlaybackSuppressed = { r, playing -> reason = r; wasPlaying = playing },
        )
        val pcm = ByteArray(640) { 1 }
        val played = engine.writePlayback(pcm, pcm.size, 16000, "turn-focus")

        if (played) {
            // Focus arrives after playback started; losing it late must flush and report.
            backend.listener?.onAudioFocusChange(AudioManager.AUDIOFOCUS_LOSS_TRANSIENT)
            assertEquals("Audio focus lost", reason)
            assertTrue(wasPlaying)
            assertFalse(engine.hasAudioFocus)
        } else {
            // Headless AudioTrack may fail; the callback wiring must still be exercisable.
            backend.listener?.onAudioFocusChange(AudioManager.AUDIOFOCUS_LOSS_TRANSIENT)
            assertEquals("Audio focus lost", reason)
            assertFalse(engine.hasAudioFocus)
        }
        engine.release()
    }

    @Test
    fun screenLockWatcherInterruptsAndUnregisters() {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        val reasons = mutableListOf<String>()
        val watchers = PrivacyWatchers(ctx) { reasons.add(it) }
        watchers.start()

        ctx.sendBroadcast(Intent(Intent.ACTION_SCREEN_OFF))
        Shadows.shadowOf(android.os.Looper.getMainLooper()).idle()
        assertEquals(listOf("screen locked"), reasons)

        watchers.stop()
        ctx.sendBroadcast(Intent(Intent.ACTION_SCREEN_OFF))
        Shadows.shadowOf(android.os.Looper.getMainLooper()).idle()
        assertEquals(1, reasons.size)
    }

    @Test
    fun incomingCallAndLateFocusLossFlushReplyAndMarkItUnread() {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        var ws: FakeWsClient? = null
        val controller = Robolectric.buildService(VoiceService::class.java).create()
        val svc = controller.get()
        val audio = SpyAudioEngine(ctx)
        svc.audioEngineOverrideForTest = audio
        svc.wsFactoryOverrideForTest = { cfg, listener, okHttp ->
            FakeWsClient(cfg, listener, okHttp).also { ws = it }
        }

        assertTrue(svc.savePairing("voxbox://pair?host=127.0.0.1&port=8798&token=t1&tls=0").isSuccess)
        svc.startSession()
        ws?.hello()
        svc.onRouteChanged(AudioRoute.HEADPHONES)

        // Incoming call mid-reply: flush immediately, record unread reply
        svc.handleControlFrame(JSONObject("""{"type":"reply_open","turn_id":"turn-call"}"""))
        svc.handleControlFrame(JSONObject("""{"type":"say","turn_id":"turn-call","text":"Private bank code 1234"}"""))
        svc.handleIncomingAudioFrame(PcmFraming.DecodedAudio(PcmFraming.TAG_SERVER_PCM, 24000, ByteArray(320)))
        assertTrue(audio.activePlaying)

        svc.onPrivacyInterrupt("incoming call")
        assertEquals(1, audio.flushCalls)
        assertFalse(audio.activePlaying)
        assertTrue(svc.uiState.value.playbackSuppressed)
        assertEquals("incoming call", svc.uiState.value.suppressedReason)
        val unread = svc.uiState.value.silentResults.filter { it.kind == "unread_reply" }
        assertEquals("Private bank code 1234", unread.first().text)
        assertEquals("unread", unread.first().status)

        // Late audio-focus loss after the reply started: same flush + unread path
        svc.handleControlFrame(JSONObject("""{"type":"reply_open","turn_id":"turn-focus"}"""))
        svc.handleControlFrame(JSONObject("""{"type":"say","turn_id":"turn-focus","text":"Second private reply"}"""))
        svc.handleIncomingAudioFrame(PcmFraming.DecodedAudio(PcmFraming.TAG_SERVER_PCM, 24000, ByteArray(320)))
        assertTrue(audio.activePlaying)
        svc.onPlaybackSuppressed("Audio focus lost", true)
        assertEquals(2, audio.flushCalls)
        val late = svc.uiState.value.silentResults.filter { it.kind == "unread_reply" }
        assertEquals("Second private reply", late.first().text)

        controller.destroy()
    }

    @Test
    fun speakerAndUnknownRoutesNeverAcceptPlayback() {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        val pcm = ByteArray(320) { 1 }
        for (route in listOf(AudioRoute.SPEAKER, "unknown_route")) {
            val engine = AudioEngine(
                context = ctx,
                routeChecker = { route },
                focusBackend = FakeFocusBackend(),
            )
            assertFalse(engine.writePlayback(pcm, pcm.size, 16000, "t-route"))
            assertFalse(engine.hasAudioFocus)
            engine.flushPlayback()
            engine.release()
        }
        // Unknown physical device types are never treated as private ears.
        assertFalse(AudioRoute.isEarType(9999))
    }
}
