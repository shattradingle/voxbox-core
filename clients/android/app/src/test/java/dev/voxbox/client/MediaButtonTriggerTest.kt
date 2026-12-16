package dev.voxbox.client

import androidx.test.core.app.ApplicationProvider
import dev.voxbox.client.audio.MediaButtonTrigger
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class MediaButtonTriggerTest {

    @Test
    fun dedupSuppressesTapsWithin600MsWindow() {
        var now = 10_000L
        val fired = mutableListOf<String>()
        val trigger = MediaButtonTrigger(
            context = ApplicationProvider.getApplicationContext(),
            onEarbudTap = { fired.add(it) },
            clockMs = { now },
        )

        assertTrue(trigger.dispatchTap("play"))
        now += 250L
        assertFalse(trigger.dispatchTap("pause"))
        now += 349L // 599 ms since first tap
        assertFalse(trigger.dispatchTap("key_85"))
        now += 1L // 600 ms since first tap
        assertTrue(trigger.dispatchTap("play"))

        assertEquals(listOf("play", "play"), fired)
    }

    @Test
    fun startAndStopLifecycle() {
        val trigger = MediaButtonTrigger(
            context = ApplicationProvider.getApplicationContext(),
            onEarbudTap = {},
        )
        trigger.start()
        assertTrue(trigger.isActive())
        trigger.stop()
        assertFalse(trigger.isActive())
    }
}
