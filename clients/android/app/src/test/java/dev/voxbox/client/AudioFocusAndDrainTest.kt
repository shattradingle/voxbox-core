package dev.voxbox.client

import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioManager
import androidx.test.core.app.ApplicationProvider
import dev.voxbox.client.audio.AudioEngine
import dev.voxbox.client.audio.AudioFocusController
import dev.voxbox.client.audio.AudioRoute
import dev.voxbox.client.audio.PlaybackDrainTracker
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class AudioFocusAndDrainTest {

    private class FakeFocusBackend(var grantNext: Boolean = true) : AudioFocusController.FocusBackend {
        var requestCalls: Int = 0
        var abandonCalls: Int = 0
        var lastFocusGain: Int = -1
        var lastUsage: Int = -1
        var listener: AudioManager.OnAudioFocusChangeListener? = null

        override fun requestTransientDuck(
            usage: Int,
            contentType: Int,
            onFocusChange: AudioManager.OnAudioFocusChangeListener,
        ): Boolean {
            requestCalls += 1
            lastFocusGain = AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK
            lastUsage = usage
            listener = onFocusChange
            return grantNext
        }

        override fun abandon() {
            abandonCalls += 1
        }
    }

    @Test
    fun focusRequestsTransientMayDuckOnceAndRestoresOnAbandonOrLoss() {
        val backend = FakeFocusBackend(grantNext = true)
        var lostCount = 0
        val ctrl = AudioFocusController(backend = backend, onFocusLost = { lostCount += 1 })

        assertTrue(ctrl.ensureFocusForPlayback(communication = false))
        assertTrue(ctrl.hasFocus)
        assertEquals(1, backend.requestCalls)
        assertEquals(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK, backend.lastFocusGain)

        // Idempotent while already held
        assertTrue(ctrl.ensureFocusForPlayback(communication = false))
        assertEquals(1, backend.requestCalls)

        // Restore music on abandon
        ctrl.abandonFocus()
        assertFalse(ctrl.hasFocus)
        assertEquals(1, backend.abandonCalls)

        // Idempotent abandon
        ctrl.abandonFocus()
        assertEquals(1, backend.abandonCalls)

        // Transient focus loss triggers callback and clears focus
        assertTrue(ctrl.ensureFocusForPlayback(communication = true))
        backend.listener?.onAudioFocusChange(AudioManager.AUDIOFOCUS_LOSS_TRANSIENT)
        assertFalse(ctrl.hasFocus)
        assertEquals(1, lostCount)
    }

    @Test
    fun drainTrackerWaitsForRealDrainAndAvoidsBluetoothStallFalsePositives() {
        var now = 10_000L
        val tracker = PlaybackDrainTracker(clockMs = { now })
        tracker.reset(headBase = 0L)
        tracker.onChunkQueued(frames = 8000L, sampleRate = 16000) // 500 ms audio

        // Write still in flight or queue non-empty -> never drained
        assertFalse(tracker.checkDrained(head = 8000L, queueEmpty = false, writeInFlight = false, isPlaying = true))
        assertFalse(tracker.checkDrained(head = 8000L, queueEmpty = true, writeInFlight = true, isPlaying = true))

        // Mid-playback BT timestamp pause (head stalled for only 60 ms) -> must NOT drain early
        now += 260L
        assertFalse(tracker.checkDrained(head = 4000L, queueEmpty = true, writeInFlight = false, isPlaying = true))
        now += 60L
        assertFalse(tracker.checkDrained(head = 4000L, queueEmpty = true, writeInFlight = false, isPlaying = true))

        // Sustained head stall (>= 220 ms) after quiet window -> drains
        now += 200L
        assertTrue(tracker.checkDrained(head = 4000L, queueEmpty = true, writeInFlight = false, isPlaying = true))

        // Exact hardware drain after quiet window
        tracker.reset(headBase = 1000L)
        tracker.onChunkQueued(frames = 3200L, sampleRate = 16000) // 200 ms
        now += 100L
        assertFalse(tracker.checkDrained(head = 4200L, queueEmpty = true, writeInFlight = false, isPlaying = true))
        now += 50L // total 150 ms >= 140 ms quiet
        assertTrue(tracker.checkDrained(head = 4200L, queueEmpty = true, writeInFlight = false, isPlaying = true))
    }

    @Test
    fun drainTrackerFallsBackToExpectedDurationWhenHeadStuckAtZero() {
        var now = 5_000L
        val tracker = PlaybackDrainTracker(clockMs = { now })
        tracker.reset(headBase = 0L)
        tracker.onChunkQueued(frames = 16000L, sampleRate = 16000) // 1000 ms

        now += 1000L
        assertFalse(tracker.checkDrained(head = 0L, queueEmpty = true, writeInFlight = false, isPlaying = true))
        now += 400L // 1400 ms >= 1000 + 350 ms margin
        assertTrue(tracker.checkDrained(head = 0L, queueEmpty = true, writeInFlight = false, isPlaying = true))
    }

    @Test
    fun audioRouteEarTypeAllowsHeadphonesAndRejectsSpeakers() {
        assertTrue(AudioRoute.isEarType(AudioDeviceInfo.TYPE_BLUETOOTH_A2DP))
        assertTrue(AudioRoute.isEarType(AudioDeviceInfo.TYPE_BLUETOOTH_SCO))
        assertTrue(AudioRoute.isEarType(AudioDeviceInfo.TYPE_WIRED_HEADPHONES))
        assertTrue(AudioRoute.isEarType(AudioDeviceInfo.TYPE_WIRED_HEADSET))
        assertTrue(AudioRoute.isEarType(AudioDeviceInfo.TYPE_USB_HEADSET))
        assertTrue(AudioRoute.isEarType(26)) // TYPE_BLE_HEADSET

        assertFalse(AudioRoute.isEarType(AudioDeviceInfo.TYPE_BUILTIN_SPEAKER))
        assertFalse(AudioRoute.isEarType(AudioDeviceInfo.TYPE_BUILTIN_EARPIECE))
        assertFalse(AudioRoute.isEarType(27)) // TYPE_BLE_SPEAKER
        assertFalse(AudioRoute.isEarType(30)) // TYPE_BLE_BROADCAST
    }

    @Test
    fun audioEngineSuppressesSpeakerRouteAndRestoresFocusOnFlush() {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        var route = AudioRoute.SPEAKER
        val backend = FakeFocusBackend(grantNext = true)
        val engine = AudioEngine(
            context = ctx,
            routeChecker = { route },
            focusBackend = backend,
        )
        val pcm = ByteArray(640) { 1 }

        // Speaker route must block playback without requesting focus
        assertFalse(engine.writePlayback(pcm, pcm.size, 16000, turnId = "t-spk"))
        assertFalse(engine.hasAudioFocus)
        assertEquals(0, backend.requestCalls)

        // Headphones route allows playback and ducks music via audio focus
        route = AudioRoute.HEADPHONES
        val played = engine.writePlayback(pcm, pcm.size, 16000, turnId = "t-hp")
        if (played) {
            assertTrue(engine.hasAudioFocus)
            assertEquals(1, backend.requestCalls)
            engine.flushPlayback()
            assertFalse(engine.hasAudioFocus)
            assertEquals(1, backend.abandonCalls)
        } else {
            // If AudioTrack hardware creation fails in a headless JVM, focus must still be abandoned.
            assertFalse(engine.hasAudioFocus)
            assertEquals(backend.requestCalls, backend.abandonCalls)
        }
        engine.release()
    }
}
