package dev.voxbox.client

import android.app.AlarmManager
import android.content.Context
import androidx.room.Room
import androidx.test.core.app.ApplicationProvider
import dev.voxbox.client.data.ScheduleDatabase
import dev.voxbox.client.data.ScheduleRepository
import dev.voxbox.client.service.LocalCommands
import dev.voxbox.client.service.VoiceService
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class LocalCommandsTest {

    private lateinit var context: Context
    private lateinit var db: ScheduleDatabase
    private lateinit var repo: ScheduleRepository

    @Before
    fun setUp() {
        context = ApplicationProvider.getApplicationContext()
        db = Room.inMemoryDatabaseBuilder(context, ScheduleDatabase::class.java)
            .allowMainThreadQueries().build()
        repo = ScheduleRepository(db.deadlineDao())
    }

    @After
    fun tearDown() {
        db.close()
    }

    @Test
    fun clockTimerStatusAndCancelRunLocally() = runBlocking {
        var now = 1_700_000_000_000L
        val commands = LocalCommands(context, repo, clockMs = { now })

        assertTrue(commands.clockReply().matches(Regex("It's \\d\\d:\\d\\d\\.$")))
        assertNull(commands.handle("what's the weather"))

        // "timer for 5 minutes" -> local timer row + AlarmManager entry
        val setReply = commands.handle("timer for 5 minutes")
        assertTrue(setReply!!.startsWith("Timer set for 5m"))
        val timer = repo.localTimers().single()
        assertEquals(now + 300_000L, timer.dueAtMs)
        assertTrue(timer.eventId.startsWith("timer:local-"))

        val am = context.getSystemService(Context.ALARM_SERVICE) as AlarmManager
        val alarm = Shadows.shadowOf(am).peekNextScheduledAlarm()
        assertTrue(alarm != null)
        assertEquals(timer.dueAtMs.coerceAtLeast(now + 250L), alarm!!.triggerAtTime)

        // How long left
        now += 60_000L
        val left = commands.handle("how long left")
        assertEquals("Timers: timer: 4m left.", left)
        assertEquals(240_000L, repo.localTimers().single().dueAtMs - now)

        // Cancel local timer (row cancelled, alarm cancelled)
        val cancelled = commands.handle("cancel timer")
        assertEquals("Cancelled timer.", cancelled)
        assertTrue(repo.localTimers().isEmpty())
        assertNull(Shadows.shadowOf(am).peekNextScheduledAlarm())
        assertNull(commands.parseDurationSeconds("nonsense"))
    }

    @Test
    fun durationParsingHandlesMixedUnits() {
        val commands = LocalCommands(context, repo)
        assertEquals(90L, commands.parseDurationSeconds("90 seconds"))
        assertEquals(5L * 60L, commands.parseDurationSeconds("5 minutes"))
        assertEquals(90L * 60L, commands.parseDurationSeconds("1 hour 30 minutes"))
        assertEquals(2L * 3600L + 10L * 60L, commands.parseDurationSeconds("2h 10m"))
        assertEquals(120L, commands.parseDurationSeconds("2")) // bare number = minutes
        assertNull(commands.parseDurationSeconds("soon"))
        assertNull(commands.parseDurationSeconds("0 minutes"))
    }

    @Test
    fun serviceLocalCommandsSkipOutboxAndMissedReplyListsQueuedWork() { runBlocking {
        val controller = Robolectric.buildService(VoiceService::class.java).create()
        val svc = controller.get()

        // Clock is local and never queued
        assertTrue(svc.executeTextCommand("time"))
        assertEquals(0, svc.pendingOutboxCount())
        assertTrue(svc.uiState.value.silentResults.any { it.kind == "local_command" })

        // Local timer is local and never queued
        assertTrue(svc.executeTextCommand("timer for 7 minutes"))
        assertEquals(0, svc.pendingOutboxCount())
        assertTrue(svc.scheduleSnapshot().any { it.kind == "timer" && it.status == "active" })
        assertTrue(svc.executeTextCommand("how long left"))
        assertTrue(svc.uiState.value.lastReply.contains("left"))

        // Unknown command still uses the server outbox
        assertFalse(svc.executeTextCommand("what's the weather"))
        assertEquals(1, svc.pendingOutboxCount())

        // "what did I miss?" reports queued outbox + cached deadlines locally
        assertTrue(svc.executeTextCommand("what did I miss?"))
        val missed = svc.uiState.value.silentResults.first { it.kind == "missed_reply" }
        assertTrue(missed.text.contains("1 prompt(s) still queued"))
        assertTrue(missed.text.contains("what's the weather"))
        assertTrue(missed.text.contains("s left")) // timer deadline cached locally
        assertEquals(1, svc.pendingOutboxCount())

        assertTrue(svc.executeTextCommand("cancel timer"))
        assertTrue(svc.scheduleSnapshot().none { it.status == "active" })

        controller.destroy()
    } }

    @Test
    fun reconnectSummaryIsShownOnceForQueuedPrompts() {
        val controller = Robolectric.buildService(VoiceService::class.java).create()
        val svc = controller.get()

        svc.applyReconnectSummary(3)
        assertEquals(
            "connection's back. your 3 prompts are running.",
            svc.uiState.value.connectionNotice,
        )

        // Second reconnect/hello with queued prompts must not duplicate the notice
        svc.applyReconnectSummary(5)
        assertEquals(
            "connection's back. your 3 prompts are running.",
            svc.uiState.value.connectionNotice,
        )

        // No queued prompts -> no notice
        svc.applyReconnectSummary(0)
        assertEquals("connection's back. your 3 prompts are running.", svc.uiState.value.connectionNotice)

        controller.destroy()
    }

    @Test
    fun scheduleSyncFrameIsMirroredByTheService() { runBlocking {
        val controller = Robolectric.buildService(VoiceService::class.java).create()
        val svc = controller.get()

        svc.applyScheduleFrame(
            org.json.JSONObject(
                """
                {"type":"schedule_sync","items":[
                  {"event_id":"alarm:al-9:1","id":"al-9","kind":"alarm","label":"standup",
                   "body":"","due_at":1734190000.0,"time_str":"09:00","status":"active",
                   "fire_seq":1,"recurrence":null,"updated_at":1734189000.0}
                ],"tombstones":[]}
                """
            )
        )
        assertEquals(1, svc.scheduleSnapshot().size)
        assertEquals("standup", svc.scheduleSnapshot().single().label)

        // Tombstone deletes the mirrored event
        svc.applyScheduleFrame(
            org.json.JSONObject("""{"type":"schedule_sync","items":[],"tombstones":[{"event_id":"alarm:al-9:1"}]}""")
        )
        assertTrue(svc.scheduleSnapshot().isEmpty())

        controller.destroy()
    } }
}
