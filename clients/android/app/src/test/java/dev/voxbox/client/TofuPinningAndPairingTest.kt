package dev.voxbox.client

import dev.voxbox.client.net.PairingConfig
import dev.voxbox.client.net.PcmFraming
import dev.voxbox.client.net.TofuPinning
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.math.BigInteger
import java.security.Principal
import java.security.PublicKey
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import java.util.Date

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class TofuPinningAndPairingTest {

    private class StubCert(private val der: ByteArray) : X509Certificate() {
        override fun getEncoded(): ByteArray = der
        override fun checkValidity() = Unit
        override fun checkValidity(date: Date?) = Unit
        override fun getVersion(): Int = 3
        override fun getSerialNumber(): BigInteger = BigInteger.ONE
        override fun getIssuerDN(): Principal = Principal { "CN=voxbox" }
        override fun getSubjectDN(): Principal = Principal { "CN=voxbox" }
        override fun getNotBefore(): Date = Date(0)
        override fun getNotAfter(): Date = Date(Long.MAX_VALUE)
        override fun getTBSCertificate(): ByteArray = der
        override fun getSignature(): ByteArray = ByteArray(0)
        override fun getSigAlgName(): String = "SHA256withECDSA"
        override fun getSigAlgOID(): String = "1.2.840.10045.4.3.2"
        override fun getSigAlgParams(): ByteArray? = null
        override fun getIssuerUniqueID(): BooleanArray? = null
        override fun getSubjectUniqueID(): BooleanArray? = null
        override fun getKeyUsage(): BooleanArray? = null
        override fun getBasicConstraints(): Int = -1
        override fun getCriticalExtensionOIDs(): MutableSet<String> = mutableSetOf()
        override fun getExtensionValue(oid: String?): ByteArray? = null
        override fun getNonCriticalExtensionOIDs(): MutableSet<String> = mutableSetOf()
        override fun hasUnsupportedCriticalExtension(): Boolean = false
        override fun verify(key: PublicKey?) = Unit
        override fun verify(key: PublicKey?, sigProvider: String?) = Unit
        override fun toString(): String = "StubCert"
        override fun getPublicKey(): PublicKey = throw UnsupportedOperationException()
    }

    @Test
    fun tofuTrustManagerAcceptsMatchingSha256AndRejectsMismatch() {
        val certBytes = "synthetic-x509-der-payload".toByteArray()
        val fp = TofuPinning.computeFingerprint(certBytes)
        assertTrue(fp.startsWith("sha256:"))
        assertEquals(64, fp.removePrefix("sha256:").length)

        assertTrue(TofuPinning.matchesPin(certBytes, fp.uppercase().removePrefix("SHA256:")))
        assertFalse(TofuPinning.matchesPin(certBytes, "sha256:" + "0".repeat(64)))

        val tm = TofuPinning.createTrustManager(fp)
        tm.checkServerTrusted(arrayOf(StubCert(certBytes)), "ECDHE_ECDSA")

        var rejected = false
        try {
            tm.checkServerTrusted(arrayOf(StubCert("tampered-cert".toByteArray())), "ECDHE_ECDSA")
        } catch (_: CertificateException) {
            rejected = true
        }
        assertTrue(rejected)
    }

    @Test
    fun pairingParsesUriAndJsonAndPcmFramingRoundtrips() {
        val fp = "sha256:" + "ab".repeat(32)
        val uri = "voxbox://pair?v=1&host=127.0.0.1&port=8798&token=tok123&tls=1&fp=$fp"
        val cfg = PairingConfig.parse(uri)
        assertEquals("127.0.0.1", cfg.host)
        assertEquals(8798, cfg.port)
        assertEquals("tok123", cfg.token)
        assertEquals(fp, cfg.fingerprintSha256)
        assertEquals("wss://127.0.0.1:8798/ws", cfg.wsUrl)

        val jsonCfg = PairingConfig.parse(
            """{"host":"voxbox.local","port":8798,"token":"t2","tls":false,"fingerprint_sha256":""}"""
        )
        assertEquals("ws://voxbox.local:8798/ws", jsonCfg.wsUrl)

        val pcm = byteArrayOf(1, 2, 3, 4, 5, 6)
        val framed = PcmFraming.encode(pcm, tag = PcmFraming.TAG_CLIENT_PCM, sampleRate = 16000)
        val decoded = PcmFraming.decode(framed)
        assertEquals(PcmFraming.TAG_CLIENT_PCM, decoded.directionTag)
        assertEquals(16000, decoded.sampleRate)
        assertArrayEquals(pcm, decoded.pcm)
    }
}
