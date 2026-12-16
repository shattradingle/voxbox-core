package dev.voxbox.client

import dev.voxbox.client.audio.BargeGate
import dev.voxbox.client.net.ReconnectPolicy
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class BargeGateAndReconnectTest {

    @Test
    fun bargeGateRequiresSixConsecutiveSpeechFramesWhilePlaying() {
        val gate = BargeGate(rmsThreshold = 0.075)
        // Not playing -> never triggers
        repeat(10) {
            assertFalse(gate.onFrame(activelyPlaying = false, rms = 0.25, zcr = 0.10))
        }
        // Broadband wind (ZCR too high) -> resets count
        assertFalse(gate.onFrame(true, 0.30, 0.45))
        assertEquals(0, gate.consecutiveFrames())

        // 5 speech frames -> not yet
        repeat(5) {
            assertFalse(gate.onFrame(true, 0.20, 0.12))
        }
        assertEquals(5, gate.consecutiveFrames())
        // 6th speech frame -> triggers barge-in and resets
        assertTrue(gate.onFrame(true, 0.20, 0.12))
        assertEquals(0, gate.consecutiveFrames())
    }

    @Test
    fun reconnectPolicyExponentialBackoffAndCap() {
        assertEquals(1000L, ReconnectPolicy.baseDelayMs(0))
        assertEquals(2000L, ReconnectPolicy.baseDelayMs(1))
        assertEquals(4000L, ReconnectPolicy.baseDelayMs(2))
        assertEquals(8000L, ReconnectPolicy.baseDelayMs(3))
        assertEquals(15000L, ReconnectPolicy.baseDelayMs(4))
        assertEquals(15000L, ReconnectPolicy.baseDelayMs(99))

        assertEquals(850L, ReconnectPolicy.delayMs(0, 0.0))
        assertEquals(1150L, ReconnectPolicy.delayMs(0, 1.0))
        assertEquals(15000L, ReconnectPolicy.delayMs(5, 1.0))
    }
}
