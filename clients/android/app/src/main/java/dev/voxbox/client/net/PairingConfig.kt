package dev.voxbox.client.net

import android.net.Uri
import org.json.JSONObject

/**
 * Pairing configuration parsed from `voxbox pair` QR URI or JSON payload.
 * Never hardcodes host, IP, or auth tokens in source.
 */
data class PairingConfig(
    val host: String,
    val port: Int = DEFAULT_PORT,
    val token: String = "",
    val fingerprintSha256: String = "",
    val tls: Boolean = true,
) {
    val wsUrl: String
        get() = "${if (tls) "wss" else "ws"}://$host:$port/ws"

    companion object {
        const val DEFAULT_PORT: Int = 8798

        fun parse(raw: String): PairingConfig {
            val text = raw.trim()
            if (text.startsWith("voxbox://")) {
                val uri = Uri.parse(text)
                val host = uri.getQueryParameter("host").orEmpty()
                val port = uri.getQueryParameter("port")?.toIntOrNull() ?: DEFAULT_PORT
                val token = uri.getQueryParameter("token").orEmpty()
                val fp = uri.getQueryParameter("fp")
                    ?: uri.getQueryParameter("fingerprint_sha256")
                    ?: ""
                val tls = uri.getQueryParameter("tls")?.lowercase() !in setOf("0", "false", "no")
                require(host.isNotBlank()) { "Pairing URI missing host" }
                return PairingConfig(
                    host = host,
                    port = port,
                    token = token,
                    fingerprintSha256 = if (fp.isNotBlank()) TofuPinning.normalizeFingerprint(fp) else "",
                    tls = tls,
                )
            }
            val json = JSONObject(text)
            val host = json.optString("host", "")
            require(host.isNotBlank()) { "Pairing JSON missing host" }
            val port = json.optInt("port", DEFAULT_PORT)
            val token = json.optString("token", "")
            val fp = json.optString("fingerprint_sha256", json.optString("fp", ""))
            val tls = json.optBoolean("tls", true)
            return PairingConfig(
                host = host,
                port = port,
                token = token,
                fingerprintSha256 = if (fp.isNotBlank()) TofuPinning.normalizeFingerprint(fp) else "",
                tls = tls,
            )
        }
    }
}

/**
 * Tagged binary 16 kHz mono int16 PCM framing matching voxbox/protocol/transport_ws.py (`VP` magic).
 */
object PcmFraming {
    const val MAGIC_0: Byte = 0x56 // 'V'
    const val MAGIC_1: Byte = 0x50 // 'P'
    const val TAG_CLIENT_PCM: Byte = 1
    const val TAG_SERVER_PCM: Byte = 2

    data class DecodedAudio(
        val directionTag: Byte,
        val sampleRate: Int,
        val pcm: ByteArray,
    )

    private fun rateCode(sr: Int): Byte = when (sr) {
        16000 -> 0
        24000 -> 1
        22050 -> 2
        48000 -> 3
        else -> 0
    }

    private fun codeToRate(code: Byte): Int = when (code.toInt()) {
        0 -> 16000
        1 -> 24000
        2 -> 22050
        3 -> 48000
        else -> 16000
    }

    fun encode(pcm: ByteArray, length: Int = pcm.size, tag: Byte = TAG_CLIENT_PCM, sampleRate: Int = 16000): ByteArray {
        val n = length.coerceAtMost(pcm.size)
        val out = ByteArray(4 + n)
        out[0] = MAGIC_0
        out[1] = MAGIC_1
        out[2] = tag
        out[3] = rateCode(sampleRate)
        System.arraycopy(pcm, 0, out, 4, n)
        return out
    }

    fun decode(raw: ByteArray, defaultSampleRate: Int = 16000): DecodedAudio {
        if (raw.size >= 4 && raw[0] == MAGIC_0 && raw[1] == MAGIC_1) {
            return DecodedAudio(
                directionTag = raw[2],
                sampleRate = codeToRate(raw[3]),
                pcm = raw.copyOfRange(4, raw.size),
            )
        }
        return DecodedAudio(
            directionTag = TAG_SERVER_PCM,
            sampleRate = defaultSampleRate,
            pcm = raw,
        )
    }
}
