package dev.voxbox.client

import android.Manifest
import android.app.Application
import android.content.Context
import android.telephony.TelephonyManager
import androidx.test.core.app.ApplicationProvider
import dev.voxbox.client.audio.AudioEngine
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
import java.io.BufferedReader
import java.io.InputStream
import java.io.InputStreamReader
import java.net.ServerSocket
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.Base64
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class CallStateReportingTest {

    private class FakeWsClient(
        cfg: PairingConfig,
        private val listener: Listener,
        okHttp: OkHttpClient,
    ) : VoxboxWsClient(cfg, listener, okHttp) {
        var openState: Boolean = false
        var connectRoute: String? = null
        var connectInCall: Boolean? = null
        val sentFrames = mutableListOf<JSONObject>()

        override val isOpen: Boolean
            get() = openState

        override fun connect(route: String, inCall: Boolean) {
            connectRoute = route
            connectInCall = inCall
        }

        override fun sendRawJson(raw: String): Boolean {
            if (!openState) return false
            sentFrames.add(JSONObject(raw))
            return true
        }

        override fun close(immediate: Boolean) {
            openState = false
        }

        fun openAndHello() {
            openState = true
            listener.onOpen()
            listener.onControlFrame(JSONObject("""{"type":"hello","status":"ready"}"""))
        }
    }

    private class QuietAudioEngine(context: Context) : AudioEngine(context) {
        override fun setPlaybackDoneListener(listener: ((turnId: String?) -> Unit)?) = Unit
        override fun startMic(listener: MicListener) = Unit
        override fun refreshCommunication() = Unit
        override fun writePlayback(pcm: ByteArray, length: Int, sampleRate: Int, turnId: String?): Boolean = false
        override fun flushPlayback() = Unit
        override fun isActivelyPlaying(): Boolean = false
        override fun release() = Unit
    }

    private fun readFully(input: InputStream, buffer: ByteArray) {
        var offset = 0
        while (offset < buffer.size) {
            val read = input.read(buffer, offset, buffer.size - offset)
            if (read < 0) break
            offset += read
        }
    }

    private fun readMaskedFrameText(input: InputStream): String {
        val first = input.read()
        val second = input.read()
        if (first < 0 || second < 0) return ""
        val masked = second and 0x80 != 0
        var length = second and 0x7f
        if (length == 126) {
            length = (input.read() shl 8) or input.read()
        } else if (length == 127) {
            val wide = ByteArray(8)
            readFully(input, wide)
            length = 0
            for (byte in wide) {
                length = (length shl 8) or (byte.toInt() and 0xff)
            }
        }
        val mask = ByteArray(if (masked) 4 else 0)
        if (masked) readFully(input, mask)
        val payload = ByteArray(length)
        readFully(input, payload)
        if (masked) {
            for (index in payload.indices) {
                payload[index] = (payload[index].toInt() xor mask[index % 4].toInt()).toByte()
            }
        }
        return String(payload, StandardCharsets.UTF_8)
    }

    @Test
    fun wsClientHelloCarriesRouteAndCallState() {
        val server = ServerSocket(0)
        val helloRef = AtomicReference<String?>(null)
        val accepted = CountDownLatch(1)
        val serverThread = Thread {
            runCatching {
                server.accept().use { sock ->
                    sock.soTimeout = 3000
                    val input = sock.getInputStream()
                    val reader = BufferedReader(InputStreamReader(input, StandardCharsets.US_ASCII))
                    var wsKey = ""
                    while (true) {
                        val line = reader.readLine() ?: break
                        if (line.isEmpty()) break
                        if (line.lowercase().startsWith("sec-websocket-key:")) {
                            wsKey = line.substringAfter(":").trim()
                        }
                    }
                    val seed = (wsKey + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11")
                        .toByteArray(StandardCharsets.UTF_8)
                    val acceptVal = Base64.getEncoder()
                        .encodeToString(MessageDigest.getInstance("SHA-1").digest(seed))
                    val response = (
                        "HTTP/1.1 101 Switching Protocols\r\n" +
                            "Upgrade: websocket\r\n" +
                            "Connection: Upgrade\r\n" +
                            "Sec-WebSocket-Accept: $acceptVal\r\n\r\n"
                        ).toByteArray(StandardCharsets.UTF_8)
                    sock.getOutputStream().write(response)
                    sock.getOutputStream().flush()
                    accepted.countDown()
                    helloRef.set(readMaskedFrameText(input))
                }
            }
        }.apply { start() }

        val opened = CountDownLatch(1)
        val cfg = PairingConfig(host = "127.0.0.1", port = server.localPort, token = "t1", tls = false)
        val client = VoxboxWsClient(cfg, object : VoxboxWsClient.Listener {
            override fun onOpen() {
                opened.countDown()
            }

            override fun onControlFrame(json: JSONObject) = Unit
            override fun onAudioFrame(audio: PcmFraming.DecodedAudio) = Unit
            override fun onClosed(reason: String) = Unit
        })

        try {
            client.connect(route = AudioRoute.SPEAKER, inCall = true)
            assertTrue(accepted.await(3, TimeUnit.SECONDS))
            assertTrue(opened.await(3, TimeUnit.SECONDS))
            serverThread.join(3000)
            val raw = helloRef.get()
            assertTrue("missing hello frame", raw != null)
            val hello = JSONObject(raw!!)
            assertEquals("hello", hello.optString("type"))
            assertEquals("voxbox-android", hello.optString("client"))
            assertEquals("0.3.0", hello.optString("version"))
            assertTrue(hello.optBoolean("results"))
            assertEquals(AudioRoute.SPEAKER, hello.optString("route"))
            assertTrue(hello.optBoolean("in_call"))
            assertTrue(hello.optBoolean("call_active"))
            assertEquals("t1", hello.optString("token"))
        } finally {
            client.close(immediate = true)
            runCatching { server.close() }
            runCatching { serverThread.join(500) }
        }
    }

    @Test
    fun voiceServiceReportsRouteAndCallFramesAndPassesCallStateOnConnect() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        Shadows.shadowOf(app).grantPermissions(Manifest.permission.READ_PHONE_STATE)
        val tm = app.getSystemService(Context.TELEPHONY_SERVICE) as TelephonyManager
        Shadows.shadowOf(tm).setCallState(TelephonyManager.CALL_STATE_RINGING, "123")

        val created = mutableListOf<FakeWsClient>()
        val controller = Robolectric.buildService(VoiceService::class.java).create()
        val svc = controller.get()
        svc.audioEngineOverrideForTest = QuietAudioEngine(app)
        svc.wsFactoryOverrideForTest = { cfg, listener, okHttp ->
            FakeWsClient(cfg, listener, okHttp).also { created.add(it) }
        }

        assertTrue(svc.savePairing("voxbox://pair?host=127.0.0.1&port=8798&token=t1&tls=0").isSuccess)
        svc.startSession()
        assertEquals(1, created.size)
        val ws = created[0]
        assertEquals(svc.uiState.value.route, ws.connectRoute)
        assertEquals(true, ws.connectInCall)
        ws.openAndHello()

        svc.onRouteChanged(AudioRoute.HEADPHONES)
        val routeFrame = ws.sentFrames.lastOrNull { it.optString("type") == "route" }
        assertTrue(routeFrame != null)
        assertEquals(AudioRoute.HEADPHONES, routeFrame!!.optString("route"))

        Shadows.shadowOf(tm).setCallState(TelephonyManager.CALL_STATE_IDLE, null)
        val idleFrame = ws.sentFrames.lastOrNull { it.optString("type") == "call" }
        assertTrue(idleFrame != null)
        assertFalse(idleFrame!!.optBoolean("active", true))

        Shadows.shadowOf(tm).setCallState(TelephonyManager.CALL_STATE_OFFHOOK, null)
        val activeFrames = ws.sentFrames.filter {
            it.optString("type") == "call" && it.optBoolean("active")
        }
        assertEquals(1, activeFrames.size)
        val callFramesBefore = ws.sentFrames.count { it.optString("type") == "call" }
        Shadows.shadowOf(tm).setCallState(TelephonyManager.CALL_STATE_OFFHOOK, null)
        assertEquals(callFramesBefore, ws.sentFrames.count { it.optString("type") == "call" })

        controller.destroy()
    }

    @Test
    fun privacyWatcherTranslatesCallStateTransitions() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val activeStates = mutableListOf<Boolean>()
        val reasons = mutableListOf<String>()
        val watchers = PrivacyWatchers(
            app,
            onCallActive = { active -> activeStates.add(active) },
            onInterrupt = { reason -> reasons.add(reason) },
        )
        watchers.handleCallState(TelephonyManager.CALL_STATE_IDLE)
        watchers.handleCallState(TelephonyManager.CALL_STATE_RINGING)
        watchers.handleCallState(TelephonyManager.CALL_STATE_OFFHOOK)
        watchers.handleCallState(TelephonyManager.CALL_STATE_IDLE)

        assertEquals(listOf(false, true, true, false), activeStates)
        assertEquals(listOf("incoming call", "incoming call"), reasons)
    }
}
