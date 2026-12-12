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
 * and JSON control frame dispatch.
 */
class VoxboxWsClient(
    private val config: PairingConfig,
    private val listener: Listener,
    private val client: OkHttpClient = TofuPinning.buildOkHttpClient(
        config.fingerprintSha256.takeIf { config.tls && it.isNotBlank() }
    ),
) {
    interface Listener {
        fun onOpen()
        fun onControlFrame(json: JSONObject)
        fun onAudioFrame(audio: PcmFraming.DecodedAudio)
        fun onClosed(reason: String)
    }

    @Volatile private var socket: WebSocket? = null
    @Volatile private var open: Boolean = false

    val isOpen: Boolean
        get() = open && socket != null

    fun connect(route: String = "headphones") {
        val req = Request.Builder().url(config.wsUrl).build()
        socket = client.newWebSocket(req, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                open = true
                val hello = JSONObject().apply {
                    put("type", "hello")
                    put("client", "voxbox-android")
                    put("version", "0.1.0")
                    put("route", route)
                    if (config.token.isNotBlank()) put("token", config.token)
                }
                webSocket.send(hello.toString())
                listener.onOpen()
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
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
                val decoded = PcmFraming.decode(bytes.toByteArray())
                listener.onAudioFrame(decoded)
            }

            override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                open = false
                webSocket.close(1000, null)
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                open = false
                listener.onClosed(reason.ifBlank { "closed:$code" })
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                open = false
                listener.onClosed(t.message ?: t.javaClass.simpleName)
            }
        })
    }

    fun sendJson(obj: JSONObject): Boolean {
        val ws = socket
        return if (open && ws != null) ws.send(obj.toString()) else false
    }

    fun sendRawJson(raw: String): Boolean {
        val ws = socket
        return if (open && ws != null) ws.send(raw) else false
    }

    fun sendAudioPcm(pcm: ByteArray, length: Int = pcm.size, sampleRate: Int = 16000): Boolean {
        val ws = socket
        if (!open || ws == null || length <= 0) return false
        val framed = PcmFraming.encode(pcm, length, PcmFraming.TAG_CLIENT_PCM, sampleRate)
        return ws.send(framed.toByteString(0, framed.size))
    }

    fun close() {
        open = false
        val ws = socket
        socket = null
        runCatching { ws?.close(1000, "client_stop") }
    }
}
