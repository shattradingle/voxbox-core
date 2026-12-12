package dev.voxbox.client.net

import kotlin.math.roundToLong

/**
 * Exponential reconnect backoff: 1s, 2s, 4s, 8s, capped at 15s, with +/-15% jitter.
 */
object ReconnectPolicy {
    const val FIRST_MS: Long = 1000L
    const val CAP_MS: Long = 15000L

    fun baseDelayMs(attempt: Int): Long = when (attempt) {
        0 -> 1000L
        1 -> 2000L
        2 -> 4000L
        3 -> 8000L
        else -> CAP_MS
    }

    fun delayMs(attempt: Int, jitter01: Double): Long {
        val j = jitter01.coerceIn(0.0, 1.0)
        val raw = (baseDelayMs(attempt) * (0.85 + j * 0.30)).roundToLong()
        return raw.coerceIn(1L, CAP_MS)
    }
}
