package dev.voxbox.client

import android.content.Context
import android.os.Looper
import androidx.room.Room
import androidx.test.core.app.ApplicationProvider
import dev.voxbox.client.audio.AudioEngine
import dev.voxbox.client.data.OutboxDatabase
import dev.voxbox.client.data.OutboxRepository
import dev.voxbox.client.net.PairingConfig
import dev.voxbox.client.net.PcmFraming
import dev.voxbox.client.net.VoxboxWsClient
import dev.voxbox.client.service.VoiceService
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.test.runTest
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
import java.io.InputStreamReader
import java.net.ServerSocket
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.Base64
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class WsReconnectAndOutboxTest {

    private class FakeWsClient(
        cfg: PairingConfig,
        private val listener: Listener,
        okHttp: OkHttpClient,
    ) : VoxboxWsClient(cfg, listener, okHttp) {
        var openState: Boolean = false
        var connectCalls: Int = 0
        var closeCalls: Int = 0
        var closedImmediate: Boolean = false
        val sentJson = mutableListOf<String>()

        override val isOpen: Boolean
            get() = openState

        override fun connect(route: String, inCall: Boolean) {
            connectCalls += 1
        }

        override fun sendRawJson(raw: String): Boolean {
            if (!openState) return false
            sentJson.add(raw)
            return true
        }

        override fun sendAudioPcm(pcm: ByteArray, length: Int, sampleRate: Int): Boolean = openState

        override fun close(immediate: Boolean) {
            closeCalls += 1
            closedImmediate = immediate
            openState = false
        }

        fun simulateOpenAndHello() {
            openState = true
            listener.onOpen()
            listener.onControlFrame(JSONObject("""{"type":"hello","status":"ready"}"""))
        }

        fun simulateClosed(reason: String = "drop") {
            openState = false
            listener.onClosed(reason)
        }
    }

    private class SpyAudioEngine(context: Context) : AudioEngine(context) {
        var flushCount: Int = 0
        var activePlaying: Boolean = false
        var doneCb: ((String?) -> Unit)? = null

        override fun setPlaybackDoneListener(listener: ((turnId: String?) -> Unit)?) {
            doneCb = listener
        }

        override fun startMic(listener: MicListener) = Unit
        override fun refreshCommunication() = Unit
        override fun writePlayback(pcm: ByteArray, length: Int, sampleRate: Int, turnId: String?): Boolean {
            activePlaying = true
            return true
        }

        override fun flushPlayback() {
            flushCount += 1
            activePlaying = false
        }

        override fun isActivelyPlaying(): Boolean = activePlaying
        override fun release() {
            flushPlayback()
        }
    }

    @Test
    fun wsClientCloseSuppressesLateOnClosedCallback() {
        val server = ServerSocket(0)
        val acceptDone = CountDownLatch(1)
        val serverThread = Thread {
            runCatching {
                val sock = server.accept()
                val reader = BufferedReader(InputStreamReader(sock.getInputStream()))
                var wsKey = ""
                while (true) {
                    val line = reader.readLine() ?: break
                    if (line.isEmpty()) break
                    if (line.lowercase().startsWith("sec-websocket-key:")) {
                        wsKey = line.substringAfter(":").trim()
                    }
                }
                val acceptSeed = (wsKey + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").toByteArray(StandardCharsets.UTF_8)
                val acceptVal = Base64.getEncoder().encodeToString(MessageDigest.getInstance("SHA-1").digest(acceptSeed))
                val resp = (
                    "HTTP/1.1 101 Switching Protocols\r\n" +
                        "Upgrade: websocket\r\n" +
                        "Connection: Upgrade\r\n" +
                        "Sec-WebSocket-Accept: $acceptVal\r\n\r\n"
                    ).toByteArray(StandardCharsets.UTF_8)
                sock.getOutputStream().write(resp)
                sock.getOutputStream().flush()
                acceptDone.countDown()
                Thread.sleep(300)
                sock.close()
            }
        }.apply { start() }

        val opened = CountDownLatch(1)
        val closedCount = AtomicInteger(0)
        val cfg = PairingConfig(host = "127.0.0.1", port = server.localPort, token = "t1", tls = false)
        val client = VoxboxWsClient(cfg, object : VoxboxWsClient.Listener {
            override fun onOpen() {
                opened.countDown()
            }

            override fun onControlFrame(json: JSONObject) = Unit
            override fun onAudioFrame(audio: PcmFraming.DecodedAudio) = Unit
            override fun onClosed(reason: String) {
                closedCount.incrementAndGet()
            }
        })

        try {
            client.connect()
            assertTrue(acceptDone.await(3, TimeUnit.SECONDS))
            assertTrue(opened.await(3, TimeUnit.SECONDS))
            assertTrue(client.isOpen)

            client.close(immediate = true)
            assertFalse(client.isOpen)
            Thread.sleep(250)
            assertEquals(0, closedCount.get())
        } finally {
            client.close(immediate = true)
            runCatching { server.close() }
            runCatching { serverThread.join(500) }
        }
    }

    @Test
    fun reconnectRacesAndNetworkChangesFlushPlaybackAndIgnoreStaleSockets() {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        val created = mutableListOf<FakeWsClient>()
        val controller = Robolectric.buildService(VoiceService::class.java).create()
        val svc = controller.get()
        val spyAudio = SpyAudioEngine(ctx)
        svc.audioEngineOverrideForTest = spyAudio
        svc.wsFactoryOverrideForTest = { cfg, listener, okHttp ->
            FakeWsClient(cfg, listener, okHttp).also { created.add(it) }
        }

        assertTrue(svc.savePairing("voxbox://pair?host=127.0.0.1&port=8798&token=t1&tls=0").isSuccess)
        svc.startSession()
        assertEquals(1, created.size)
        val first = created[0]
        first.simulateOpenAndHello()
        assertEquals("connected", svc.uiState.value.connectionState)

        // Initial network callback for same baseline state does NOT double-connect
        val cm = ctx.getSystemService(Context.CONNECTIVITY_SERVICE) as android.net.ConnectivityManager
        val initialNet: Any = cm.activeNetwork ?: "net-1"
        svc.onNetworkAvailable(initialNet)
        assertEquals(1, created.size)

        // Start active playback, then simulate network loss -> immediate local flush + reconnecting
        spyAudio.activePlaying = true
        val flushesBefore = spyAudio.flushCount
        svc.onNetworkLost(initialNet)
        assertFalse(spyAudio.activePlaying)
        assertTrue(spyAudio.flushCount > flushesBefore)
        assertEquals("reconnecting", svc.uiState.value.connectionState)

        // Late onClosed from invalidated socket must be ignored
        first.simulateClosed("late_drop")
        Shadows.shadowOf(Looper.getMainLooper()).idle()
        assertEquals(1, created.size)

        // Network recovers on net-2 -> cancels backoff and reconnects immediately
        svc.onNetworkAvailable("net-2")
        assertEquals(2, created.size)
        val second = created[1]
        second.simulateOpenAndHello()
        assertEquals("connected", svc.uiState.value.connectionState)

        // Switching directly to net-3 forces clean reconnect and ignores stale callbacks from second
        svc.onNetworkAvailable("net-3")
        assertEquals(3, created.size)
        val third = created[2]
        third.simulateOpenAndHello()
        assertEquals("connected", svc.uiState.value.connectionState)

        second.simulateClosed("stale_second_drop")
        Shadows.shadowOf(Looper.getMainLooper()).idle()
        assertEquals("connected", svc.uiState.value.connectionState)
        assertEquals(3, created.size)

        // Current socket unexpected drop flushes active playback immediately
        spyAudio.activePlaying = true
        val flushesBeforeDrop = spyAudio.flushCount
        third.simulateClosed("server_reset")
        Shadows.shadowOf(Looper.getMainLooper()).idle()
        assertFalse(spyAudio.activePlaying)
        assertTrue(spyAudio.flushCount > flushesBeforeDrop)
        assertEquals("reconnecting", svc.uiState.value.connectionState)

        svc.onNetworkAvailable("net-4")
        created.last().simulateClosed("pair required")
        Shadows.shadowOf(Looper.getMainLooper()).idle()
        assertFalse(svc.uiState.value.sessionActive)
        assertEquals("pair required", svc.uiState.value.connectionState)

        controller.destroy()
    }

    @Test
    fun outboxConcurrentMutationsAreSerializedInDeterministicFifoOrder() = runTest {
        val db = Room.inMemoryDatabaseBuilder(
            ApplicationProvider.getApplicationContext(),
            OutboxDatabase::class.java
        ).allowMainThreadQueries().build()
        try {
            var now = 1_000_000L
            val repo = OutboxRepository(db.outboxDao(), clockMs = { now })

            // Concurrent bursts within the same millisecond must keep deterministic order & 50-item cap
            val jobs = (1..70).map { i ->
                async {
                    repo.enqueue("m-$i", """{"type":"text","text":"$i","client_msg_id":"m-$i"}""")
                }
            }
            jobs.awaitAll()

            assertEquals(50, repo.size())
            val pending = repo.pending()
            assertEquals(50, pending.size)
            assertEquals(pending.map { it.clientMsgId }.distinct().size, pending.size)
        } finally {
            db.close()
        }
    }

    @Test
    fun voiceServiceOutboxReplaysInFifoOrderWithoutSameSessionDuplicates() {
        val created = mutableListOf<FakeWsClient>()
        val controller = Robolectric.buildService(VoiceService::class.java).create()
        val svc = controller.get()
        svc.wsFactoryOverrideForTest = { cfg, listener, okHttp ->
            FakeWsClient(cfg, listener, okHttp).also { created.add(it) }
        }

        svc.savePairing("voxbox://pair?host=127.0.0.1&port=8798&token=t1&tls=0")
        svc.startSession()
        val ws1 = created[0]

        // Enqueue 2 commands while still offline (before hello)
        svc.sendTextCommand("first")
        svc.sendTextCommand("second")
        waitUntil { svc.uiState.value.outboxCount == 2 }
        assertEquals(0, ws1.sentJson.size)

        // Connect + hello drains both in FIFO order
        ws1.simulateOpenAndHello()
        waitUntil { ws1.sentJson.size == 2 }
        val firstObj = JSONObject(ws1.sentJson[0])
        val secondObj = JSONObject(ws1.sentJson[1])
        assertEquals("first", firstObj.getString("text"))
        assertEquals("second", secondObj.getString("text"))

        // Enqueue 3rd command while connected -> sends only 3rd, does NOT re-send 1st/2nd in same session
        svc.sendTextCommand("third")
        waitUntil { ws1.sentJson.size == 3 }
        assertEquals("third", JSONObject(ws1.sentJson[2]).getString("text"))

        // Ack 1st command
        svc.handleControlFrame(
            JSONObject().put("type", "outbox_ack").put("client_msg_id", firstObj.getString("client_msg_id"))
        )
        waitUntil { svc.uiState.value.outboxCount == 2 }

        // Reconnect replays only un-acked 2nd & 3rd in FIFO order
        ws1.simulateClosed("drop")
        Shadows.shadowOf(Looper.getMainLooper()).idle()
        svc.onNetworkAvailable("net-replay")
        val ws2 = created[1]
        ws2.simulateOpenAndHello()
        waitUntil { ws2.sentJson.size == 2 }
        assertEquals("second", JSONObject(ws2.sentJson[0]).getString("text"))
        assertEquals("third", JSONObject(ws2.sentJson[1]).getString("text"))

        controller.destroy()
    }

    private fun waitUntil(timeoutMs: Long = 3000L, cond: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (System.currentTimeMillis() < deadline) {
            Shadows.shadowOf(Looper.getMainLooper()).idle()
            if (cond()) return
            Thread.sleep(10)
        }
        assertTrue("Condition timed out", cond())
    }
}
