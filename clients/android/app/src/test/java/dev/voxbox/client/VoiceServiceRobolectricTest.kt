package dev.voxbox.client

import android.content.ComponentName
import android.content.pm.ServiceInfo
import androidx.test.core.app.ApplicationProvider
import dev.voxbox.client.service.VoiceService
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class VoiceServiceRobolectricTest {

    @Test
    fun manifestDeclaresConnectedDeviceAndMicrophoneForegroundService() {
        val ctx = ApplicationProvider.getApplicationContext<android.content.Context>()
        val info = ctx.packageManager.getServiceInfo(
            ComponentName(ctx, VoiceService::class.java),
            0
        )
        val expected = ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE or
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
        assertEquals(expected, info.foregroundServiceType and expected)
    }

    @Test
    fun handlesRichCardsApprovalsMetricsAndBargeIn() {
        val controller = Robolectric.buildService(VoiceService::class.java).create()
        val svc = controller.get()

        svc.handleControlFrame(
            JSONObject(
                """{"type":"card","id":"c1","kind":"route","title":"Bus 42","summary":"9 min","payload":{"walk":"14m"}}"""
            )
        )
        svc.handleControlFrame(
            JSONObject(
                """{"type":"approval_request","approval_id":"apr-1","tool":"send_draft","summary":"Send reply","sha256":"deadbeef"}"""
            )
        )
        svc.handleControlFrame(
            JSONObject(
                """{"type":"metrics","vad_ms":12,"stt_ms":110,"llm_ttft_ms":180,"tts_ttfa_ms":95,"total_ms":397,"rss_mb":420}"""
            )
        )

        val st = svc.uiState.value
        assertEquals(1, st.cards.size)
        assertEquals("Bus 42", st.cards.first().title)
        assertEquals(1, st.approvals.size)
        assertEquals("apr-1", st.approvals.first().approvalId)
        assertEquals(397, st.metrics.totalMs)

        // 1-tap approval updates state immediately
        svc.respondApproval("apr-1", approved = true)
        assertEquals("approved", svc.uiState.value.approvals.first().resolved)

        // Barge-in moves state to listening
        svc.handleControlFrame(JSONObject("""{"type":"state","state":"speaking"}"""))
        assertEquals("speaking", svc.uiState.value.voiceState)
        svc.triggerBargeIn("earbud_play")
        assertEquals("listening", svc.uiState.value.voiceState)

        // Pairing config parses cleanly
        val res = svc.savePairing("voxbox://pair?host=127.0.0.1&port=8798&token=t1&tls=0")
        assertTrue(res.isSuccess)
        assertTrue(svc.uiState.value.pairingConfigured)

        controller.destroy()
    }
}
