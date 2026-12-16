package dev.voxbox.client.net

import okhttp3.OkHttpClient
import java.security.MessageDigest
import java.security.SecureRandom
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import java.util.concurrent.TimeUnit
import javax.net.ssl.HostnameVerifier
import javax.net.ssl.SSLContext
import javax.net.ssl.X509TrustManager

/**
 * SHA-256 Trust-On-First-Use (TOFU) certificate pinning for self-signed Tailscale/LAN WSS.
 */
object TofuPinning {

    fun normalizeFingerprint(raw: String): String {
        val cleaned = raw.trim().lowercase()
            .removePrefix("sha256:")
            .replace(":", "")
            .replace("-", "")
            .replace(" ", "")
        return "sha256:$cleaned"
    }

    fun computeFingerprint(derBytes: ByteArray): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(derBytes)
        val hex = digest.joinToString("") { "%02x".format(it) }
        return "sha256:$hex"
    }

    fun matchesPin(derBytes: ByteArray, expectedFingerprint: String): Boolean {
        val expected = normalizeFingerprint(expectedFingerprint)
        val actual = computeFingerprint(derBytes)
        return MessageDigest.isEqual(actual.toByteArray(), expected.toByteArray())
    }

    fun createTrustManager(expectedFingerprint: String): X509TrustManager {
        val normalized = normalizeFingerprint(expectedFingerprint)
        return object : X509TrustManager {
            override fun checkClientTrusted(chain: Array<out X509Certificate>?, authType: String?) = Unit

            override fun checkServerTrusted(chain: Array<out X509Certificate>?, authType: String?) {
                val leaf = chain?.firstOrNull()
                    ?: throw CertificateException("Empty server certificate chain")
                if (!matchesPin(leaf.encoded, normalized)) {
                    throw CertificateException(
                        "TOFU SHA-256 pin mismatch: got ${computeFingerprint(leaf.encoded)}"
                    )
                }
            }

            override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
        }
    }

    fun buildOkHttpClient(expectedFingerprint: String?): OkHttpClient {
        val builder = OkHttpClient.Builder()
            .connectTimeout(10, TimeUnit.SECONDS)
            .readTimeout(0, TimeUnit.MILLISECONDS)
            .pingInterval(15, TimeUnit.SECONDS)

        if (!expectedFingerprint.isNullOrBlank()) {
            val tm = createTrustManager(expectedFingerprint)
            val sslCtx = SSLContext.getInstance("TLS").apply {
                init(null, arrayOf(tm), SecureRandom())
            }
            builder.sslSocketFactory(sslCtx.socketFactory, tm)
            // Certificate identity is cryptographically anchored by exact leaf SHA-256 pin.
            builder.hostnameVerifier(HostnameVerifier { _, _ -> true })
        }
        return builder.build()
    }
}
