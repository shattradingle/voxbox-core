package dev.voxbox.client

import androidx.room.Room
import androidx.test.core.app.ApplicationProvider
import dev.voxbox.client.data.OutboxDatabase
import dev.voxbox.client.data.OutboxRepository
import kotlinx.coroutines.test.runTest
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class OutboxRepositoryTest {

    private lateinit var db: OutboxDatabase

    @Before
    fun setUp() {
        db = Room.inMemoryDatabaseBuilder(
            ApplicationProvider.getApplicationContext(),
            OutboxDatabase::class.java
        ).allowMainThreadQueries().build()
    }

    @After
    fun tearDown() {
        db.close()
    }

    @Test
    fun enforces50CommandCapAndIdempotencyAndAckRemoval() = runTest {
        var now = 1_000_000L
        val repo = OutboxRepository(db.outboxDao(), clockMs = { now })

        // Enqueue 55 commands; oldest 5 must be evicted
        for (i in 1..55) {
            now += 100L
            repo.enqueue("cmd-$i", """{"type":"text","text":"m$i","client_msg_id":"cmd-$i"}""")
        }
        assertEquals(50, repo.size())
        val items = repo.pending()
        assertEquals("cmd-6", items.first().clientMsgId)
        assertEquals("cmd-55", items.last().clientMsgId)

        // Duplicate client_msg_id is ignored (idempotent)
        repo.enqueue("cmd-55", """{"type":"text","text":"dup"}""")
        assertEquals(50, repo.size())

        // Ack removes item
        assertTrue(repo.ack("cmd-55"))
        assertFalse(repo.ack("cmd-55"))
        assertEquals(49, repo.size())
    }

    @Test
    fun prunesCommandsOlderThan48Hours() = runTest {
        var now = 1_000_000L
        val repo = OutboxRepository(db.outboxDao(), clockMs = { now })
        repo.enqueue("old-1", """{"type":"text","text":"stale"}""")

        now += OutboxRepository.TTL_MS + 1000L
        repo.enqueue("fresh-1", """{"type":"text","text":"new"}""")

        val remaining = repo.pending()
        assertEquals(1, remaining.size)
        assertEquals("fresh-1", remaining.first().clientMsgId)
    }
}
