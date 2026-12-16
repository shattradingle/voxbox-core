package dev.voxbox.client.audio

/**
 * Outdoor-safe speech barge-in gate.
 * Requires 6 consecutive 20 ms frames (120 ms) of speech-like energy & zero-crossing rate
 * while assistant audio is actively playing, rejecting broadband wind/traffic spikes.
 */
class BargeGate(rmsThreshold: Double = DEFAULT_THRESHOLD) {
    private val threshold: Double = if (rmsThreshold > 0.0) rmsThreshold else DEFAULT_THRESHOLD
    private var frames: Int = 0

    fun onFrame(activelyPlaying: Boolean, rms: Double, zcr: Double): Boolean {
        if (!activelyPlaying) {
            frames = 0
            return false
        }
        if (rms <= threshold || zcr < ZCR_MIN || zcr > ZCR_MAX) {
            frames = 0
            return false
        }
        frames += 1
        if (frames >= REQUIRED_FRAMES) {
            frames = 0
            return true
        }
        return false
    }

    fun reset() {
        frames = 0
    }

    fun consecutiveFrames(): Int = frames

    companion object {
        const val REQUIRED_FRAMES: Int = 6
        const val ZCR_MIN: Double = 0.02
        const val ZCR_MAX: Double = 0.28
        const val DEFAULT_THRESHOLD: Double = 0.075
    }
}
