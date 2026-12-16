package dev.voxbox.client

import androidx.room.Room
import androidx.test.core.app.ApplicationProvider
import dev.voxbox.client.data.ScheduleDatabase
import dev.voxbox.client.data.ScheduleRepository
import dev.voxbox.client.data.ScheduleSyncParser
import kotlinx.coroutines.test.runTest
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class ScheduleRepositoryTest {

    private lateinit var db: ScheduleDatabase
    private lateinit var repo: ScheduleRepository

    @Before
    fun setUp() {
        db = Room.inMemoryDatabaseBuilder(
            ApplicationProvider.getApplicationContext(),
            ScheduleDatabase::class.java
        ).allowMainThreadQueries().build()
        repo = ScheduleRepository(db.deadlineDao())
    }

    @After
    fun tearDown() {
        db.close()
    }

    private fun frame(json: String) = ScheduleSyncParser.parse(JSONObject(json))

    @Test
    fun parsesServerSecondsIntoMillisAndUpsertsByEventAndFireSeq() = runTest {
        val payload = frame(
            """
            {"type":"schedule_sync","items":[
              {"event_id":"timer:tmr-1:1","id":"tmr-1","kind":"timer","label":"tea",
               "body":"","due_at":1734190000.5,"time_str":null,"status":"active",
               "fire_seq":1,"recurrence":null,"updated_at":1734189000.0}
            ]}
            """
        )
        assertEquals(1, repo.applySnapshot(payload))
        val row = repo.all().single()
        assertEquals("timer:tmr-1", row.eventId)
        assertEquals("timer:tmr-1:1", row.protocolEventId)
        assertEquals(1, row.fireSeq)
        assertEquals("tea", row.label)
        assertEquals(1_734_190_000_500L, row.dueAtMs)
        assertEquals(1_734_189_000_000L, row.updatedAtMs)
    }

    @Test
    fun newerFireSeqReplacesOldAndStaleFireSeqIsIgnored() = runTest {
        repo.applySnapshot(
            frame(
                """{"type":"schedule_sync","items":[
                  {"event_id":"timer:tmr-2:1","id":"tmr-2","kind":"timer","label":"tea",
                   "due_at":1000.0,"status":"active","fire_seq":1,"updated_at":1000.0}]}"""
            )
        )
        // Snooze: fire_seq 2 replaces fire_seq 1
        repo.applySnapshot(
            frame(
                """{"type":"schedule_sync","items":[
                  {"event_id":"timer:tmr-2:2","id":"tmr-2","kind":"timer","label":"tea",
                   "due_at":2000.0,"status":"active","fire_seq":2,"updated_at":2000.0}]}"""
            )
        )
        assertEquals(listOf(2), repo.all().map { it.fireSeq })
        assertEquals(2_000_000L, repo.all().single().dueAtMs)

        // Stale in-flight fire_seq 1 must not resurrect the old deadline
        repo.applySnapshot(
            frame(
                """{"type":"schedule_sync","items":[
                  {"event_id":"timer:tmr-2:1","id":"tmr-2","kind":"timer","label":"stale",
                   "due_at":3000.0,"status":"active","fire_seq":1,"updated_at":3000.0}]}"""
            )
        )
        val row = repo.all().single()
        assertEquals(2, row.fireSeq)
        assertEquals("tea", row.label)
    }

    @Test
    fun sameFireSeqEditAppliesOnlyWhenNewerAndTombstonesDelete() = runTest {
        repo.applySnapshot(
            frame(
                """{"type":"schedule_sync","items":[
                  {"event_id":"alarm:al-1:1","id":"al-1","kind":"alarm","label":"standup",
                   "due_at":5000.0,"status":"active","fire_seq":1,"updated_at":5000.0}]}"""
            )
        )
        // Older edit for the same fire_seq is ignored
        repo.applySnapshot(
            frame(
                """{"type":"schedule_sync","items":[
                  {"event_id":"alarm:al-1:1","id":"al-1","kind":"alarm","label":"older",
                   "due_at":4000.0,"status":"active","fire_seq":1,"updated_at":4000.0}]}"""
            )
        )
        assertEquals("standup", repo.all().single().label)

        // Newer edit wins
        repo.applySnapshot(
            frame(
                """{"type":"schedule_sync","items":[
                  {"event_id":"alarm:al-1:1","id":"al-1","kind":"alarm","label":"standup 2",
                   "due_at":6000.0,"status":"active","fire_seq":1,"updated_at":6000.0}]}"""
            )
        )
        assertEquals("standup 2", repo.all().single().label)

        // Stale tombstone (older fire_seq than stored) does nothing
        repo.applySnapshot(
            frame("""{"type":"schedule_sync","tombstones":[{"event_id":"alarm:al-1:1","fire_seq":1}]}""")
        )
        assertEquals(1, repo.all().size)

        // Tombstone without seq deletes the event entirely
        repo.applySnapshot(
            frame("""{"type":"schedule_sync","tombstones":[{"event_id":"alarm:al-1:1"}]}""")
        )
        assertTrue(repo.all().isEmpty())
    }

    @Test
    fun localTimerInsertCancelAndDueSelection() = runTest {
        val item = dev.voxbox.client.data.DeadlineItem(
            eventId = "timer:local-a:1",
            itemId = "local-a",
            kind = "timer",
            label = "tea",
            body = "",
            dueAtMs = 600_000L,
            timeStr = "",
            status = "active",
            fireSeq = 1,
            recurrence = "",
            updatedAtMs = 1_000L,
        )
        val stored = repo.insertLocal(item)
        assertEquals(1, repo.localTimers().size)
        assertEquals("active", stored.status)

        assertEquals(1, repo.dueLocal(nowMs = 700_000L).size)
        assertEquals(0, repo.dueLocal(nowMs = 500_000L).size)

        repo.markLocalFired(stored.eventId, stored.fireSeq)
        assertEquals(1, repo.localFired().size)
        assertEquals(0, repo.dueLocal(nowMs = 700_000L).size)

        repo.cancel(stored)
        assertEquals(0, repo.localTimers().size)
        assertEquals("cancelled", repo.all().single().status)
    }
}
