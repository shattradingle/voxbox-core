package dev.voxbox.client.net

import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString
import org.json.JSONObject

/**
 * OkHttp WSS/WS client with TOFU SHA-256 certificate pinning, tagged PCM streaming,
 * JSON control frame dispatch, and stale-callback/close race guards.
 */
open class VoxboxWsClient(
    private val config: PairingConfig,
    private val listener: Listener,
    private val client: OkHttpClient = buildClient(config),
) {
    interface Listener {
        fun onOpen()
        fun onControlFrame(json: JSONObject)
        fun onAudioFrame(audio: PcmFraming.DecodedAudio)
        fun onClosed(reason: String)
    }

    private val lock = Any()
    private var activeSocket: WebSocket? = null
    @Volatile private var open: Boolean = false
    @Volatile private var closedByCaller: Boolean = false

    open val isOpen: Boolean
        get() = synchronized(lock) { open && !closedByCaller && activeSocket != null }

    open fun connect(route: String = "headphones", inCall: Boolean = false) {
        val req = Request.Builder().url(config.wsUrl).build()
        val wsListener = object : WebSocketListener() {
            private fun isCurrent(webSocket: WebSocket): Boolean =
                synchronized(lock) { !closedByCaller && activeSocket === webSocket }

            override fun onOpen(webSocket: WebSocket, response: Response) {
                synchronized(lock) {
                    if (closedByCaller || activeSocket !== webSocket) {
                        runCatching { webSocket.cancel() }
                        return
                    }
                    open = true
                }
                val hello = JSONObject().apply {
                    put("type", "hello")
                    put("client", "voxbox-android")
                    put("version", "0.3.0")
                    put("results", true)
                    put("route", route)
                    put("in_call", inCall)
                    put("call_active", inCall)
                    if (config.token.isNotBlank()) put("token", config.token)
                }
                webSocket.send(hello.toString())
                listener.onOpen()
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                if (!isCurrent(webSocket)) return
                val obj = runCatching { JSONObject(text) }.getOrNull() ?: return
                if (obj.optString("type") == "ping") {
                    val pong = JSONObject().apply {
                        put("type", "pong")
                        put("ts", obj.opt("ts"))
                    }
                    webSocket.send(pong.toString())
                    return
                }
                listener.onControlFrame(obj)
            }

            override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                if (!isCurrent(webSocket)) return
                val decoded = PcmFraming.decode(bytes.toByteArray())
                listener.onAudioFrame(decoded)
            }

            override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                synchronized(lock) {
                    if (activeSocket === webSocket) {
                        open = false
                    }
                }
                runCatching { webSocket.close(1000, null) }
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                val shouldNotify = synchronized(lock) {
                    if (activeSocket !== webSocket) return@synchronized false
                    open = false
                    activeSocket = null
                    !closedByCaller
                }
                if (shouldNotify) {
                    listener.onClosed(if (code == 4401) "pair required" else "closed:$code")
                }
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                val shouldNotify = synchronized(lock) {
                    if (activeSocket !== webSocket) return@synchronized false
                    open = false
                    activeSocket = null
                    !closedByCaller
                }
                if (shouldNotify) {
                    val pairingError = t is javax.net.ssl.SSLPeerUnverifiedException ||
                        t is javax.net.ssl.SSLHandshakeException || response?.code == 401
                    listener.onClosed(if (pairingError) "pair required" else t.javaClass.simpleName)
                }
            }
        }

        val previous: WebSocket?
        synchronized(lock) {
            previous = activeSocket
            closedByCaller = false
            open = false
            activeSocket = client.newWebSocket(req, wsListener)
        }
        if (previous != null) {
            runCatching { previous.cancel() }
        }
    }

    open fun sendJson(obj: JSONObject): Boolean = sendRawJson(obj.toString())

    open fun sendRawJson(raw: String): Boolean {
        val ws = synchronized(lock) {
            if (open && !closedByCaller) activeSocket else null
        }
        return ws?.send(raw) == true
    }

    open fun sendAudioPcm(pcm: ByteArray, length: Int = pcm.size, sampleRate: Int = 16000): Boolean {
        if (length <= 0) return false
        val ws = synchronized(lock) {
            if (open && !closedByCaller) activeSocket else null
        } ?: return false
        val framed = PcmFraming.encode(pcm, length, PcmFraming.TAG_CLIENT_PCM, sampleRate)
        return ws.send(framed.toByteString(0, framed.size))
    }

    open fun close(immediate: Boolean = false) {
        val ws = synchronized(lock) {
            closedByCaller = true
            open = false
            val current = activeSocket
            activeSocket = null
            current
        }
        if (ws != null) {
            runCatching {
                if (immediate) ws.cancel() else ws.close(1000, "client_stop")
            }
        }
    }

    companion object {
        fun buildClient(config: PairingConfig): OkHttpClient = TofuPinning.buildOkHttpClient(
            config.fingerprintSha256.takeIf { config.tls && it.isNotBlank() }
        )
    }
}
