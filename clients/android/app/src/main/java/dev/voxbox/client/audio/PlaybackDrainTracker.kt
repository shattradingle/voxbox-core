package dev.voxbox.client.audio

/**
 * Tracks real AudioTrack playback drain without premature firing on Bluetooth HAL tick gaps.
 */
class PlaybackDrainTracker(
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {
    private var headBase: Long = 0L
    private var framesWritten: Long = 0L
    private var sampleRate: Int = 16000
    private var lastWriteMs: Long = 0L
    private var lastHead: Long = -1L
    private var stallStartMs: Long = -1L

    @Synchronized
    fun reset(headBase: Long = 0L) {
        this.headBase = headBase
        this.framesWritten = 0L
        this.sampleRate = 16000
        this.lastWriteMs = clockMs()
        this.lastHead = -1L
        this.stallStartMs = -1L
    }

    @Synchronized
    fun onChunkQueued(frames: Long, sampleRate: Int) {
        if (frames <= 0L) return
        framesWritten += frames
        if (sampleRate > 0) {
            this.sampleRate = sampleRate
        }
        lastWriteMs = clockMs()
        lastHead = -1L
        stallStartMs = -1L
    }

    @Synchronized
    fun onWriteFinished() {
        lastWriteMs = clockMs()
        stallStartMs = -1L
    }

    @Synchronized
    fun totalFramesWritten(): Long = framesWritten

    @Synchronized
    fun currentHeadBase(): Long = headBase

    @Synchronized
    fun msSinceLastWrite(): Long = (clockMs() - lastWriteMs).coerceAtLeast(0L)

    @Synchronized
    fun checkDrained(
        head: Long,
        queueEmpty: Boolean,
        writeInFlight: Boolean,
        isPlaying: Boolean,
    ): Boolean {
        if (framesWritten <= 0L || !queueEmpty || writeInFlight || !isPlaying) {
            lastHead = -1L
            stallStartMs = -1L
            return false
        }
        val now = clockMs()
        val sinceWrite = now - lastWriteMs
        if (sinceWrite < MIN_QUIET_MS) {
            lastHead = -1L
            stallStartMs = -1L
            return false
        }
        val expectedMs = (framesWritten * 1000L) / sampleRate.coerceAtLeast(8000)
        if (head < 0L) {
            return sinceWrite >= expectedMs + FALLBACK_MARGIN_MS
        }
        if (head < headBase) {
            headBase = 0L
        }
        val played = (head - headBase).coerceAtLeast(0L)
        if (played >= framesWritten) {
            return true
        }
        if (played > 0L && sinceWrite >= STALL_WAIT_MS) {
            if (lastHead == head) {
                if (stallStartMs < 0L) {
                    stallStartMs = now
                } else if (now - stallStartMs >= STALL_DURATION_MS) {
                    return true
                }
            } else {
                lastHead = head
                stallStartMs = now
            }
        }
        return sinceWrite >= expectedMs + FALLBACK_MARGIN_MS
    }

    companion object {
        const val MIN_QUIET_MS: Long = 140L
        const val STALL_WAIT_MS: Long = 250L
        const val STALL_DURATION_MS: Long = 220L
        const val FALLBACK_MARGIN_MS: Long = 350L
    }
}
