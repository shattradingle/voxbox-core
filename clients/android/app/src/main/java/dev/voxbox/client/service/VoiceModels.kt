package dev.voxbox.client.service

import dev.voxbox.client.audio.AudioRoute

data class RichCard(
    val id: String,
    val kind: String,
    val title: String,
    val summary: String,
    val fields: List<Pair<String, String>> = emptyList(),
)

data class PendingApproval(
    val approvalId: String,
    val tool: String,
    val summary: String,
    val sha256: String,
    val resolved: String? = null,
)

data class SilentResult(
    val id: String,
    val kind: String,
    val title: String,
    val text: String,
    val status: String,
    val tsMs: Long = System.currentTimeMillis(),
)

data class LatencySnapshot(
    val vadMs: Int = 0,
    val sttMs: Int = 0,
    val llmTtftMs: Int = 0,
    val ttsTtfaMs: Int = 0,
    val totalMs: Int = 0,
    val rssMb: Int = 0,
)

data class VoiceUiState(
    val sessionActive: Boolean = false,
    val connectionState: String = "disconnected",
    val voiceState: String = "idle",
    val route: String = AudioRoute.SPEAKER,
    val lastTranscript: String = "",
    val lastReply: String = "",
    val cards: List<RichCard> = emptyList(),
    val approvals: List<PendingApproval> = emptyList(),
    val silentResults: List<SilentResult> = emptyList(),
    val playbackSuppressed: Boolean = false,
    val suppressedReason: String = "",
    val locationOptIn: Boolean = false,
    val locationStatus: String = "",
    val metrics: LatencySnapshot = LatencySnapshot(),
    val outboxCount: Int = 0,
    val pairingConfigured: Boolean = false,
    /** Brief one-shot status after reconnect, e.g. queued prompts started running. */
    val connectionNotice: String = "",
)
