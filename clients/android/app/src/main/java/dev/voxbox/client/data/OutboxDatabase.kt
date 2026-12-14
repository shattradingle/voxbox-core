package dev.voxbox.client.data

import android.content.Context
import androidx.room.ColumnInfo
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.Transaction
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

@Entity(tableName = "outbox_commands")
data class OutboxEntity(
    @PrimaryKey
    @ColumnInfo(name = "client_msg_id")
    val clientMsgId: String,
    @ColumnInfo(name = "payload_json")
    val payloadJson: String,
    @ColumnInfo(name = "created_at_ms")
    val createdAtMs: Long,
)

@Dao
interface OutboxDao {
    @Insert(onConflict = OnConflictStrategy.IGNORE)
    suspend fun insert(entity: OutboxEntity)

    @Query("SELECT * FROM outbox_commands ORDER BY created_at_ms ASC, rowid ASC")
    suspend fun listPending(): List<OutboxEntity>

    @Query("SELECT COUNT(*) FROM outbox_commands")
    suspend fun count(): Int

    @Query("DELETE FROM outbox_commands WHERE client_msg_id = :clientMsgId")
    suspend fun deleteById(clientMsgId: String): Int

    @Query("DELETE FROM outbox_commands WHERE created_at_ms < :cutoffMs")
    suspend fun deleteOlderThan(cutoffMs: Long): Int

    @Query(
        """
        DELETE FROM outbox_commands WHERE client_msg_id IN (
            SELECT client_msg_id FROM outbox_commands
            ORDER BY created_at_ms ASC, rowid ASC
            LIMIT :excessCount
        )
        """
    )
    suspend fun deleteOldest(excessCount: Int): Int

    @Transaction
    suspend fun enqueueBounded(entity: OutboxEntity, cutoffMs: Long, maxCommands: Int) {
        deleteOlderThan(cutoffMs)
        insert(entity)
        val total = count()
        if (total > maxCommands) {
            deleteOldest(total - maxCommands)
        }
    }
}

@Database(entities = [OutboxEntity::class], version = 1, exportSchema = false)
abstract class OutboxDatabase : RoomDatabase() {
    abstract fun outboxDao(): OutboxDao

    companion object {
        fun create(context: Context): OutboxDatabase =
            Room.databaseBuilder(
                context.applicationContext,
                OutboxDatabase::class.java,
                "voxbox_outbox.db"
            ).build()
    }
}

/**
 * Offline command outbox enforcing:
 * - Idempotent client_msg_id primary key
 * - Max 50 queued commands (FIFO eviction of oldest)
 * - 48-hour TTL automatic pruning
 */
class OutboxRepository(
    private val dao: OutboxDao,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {
    private val mutex = Mutex()

    suspend fun enqueue(clientMsgId: String, payloadJson: String) {
        mutex.withLock {
            val now = clockMs()
            dao.enqueueBounded(
                entity = OutboxEntity(
                    clientMsgId = clientMsgId,
                    payloadJson = payloadJson,
                    createdAtMs = now,
                ),
                cutoffMs = now - TTL_MS,
                maxCommands = MAX_COMMANDS,
            )
        }
    }

    suspend fun enqueueAndPending(clientMsgId: String, payloadJson: String): List<OutboxEntity> {
        return mutex.withLock {
            val now = clockMs()
            dao.enqueueBounded(
                entity = OutboxEntity(
                    clientMsgId = clientMsgId,
                    payloadJson = payloadJson,
                    createdAtMs = now,
                ),
                cutoffMs = now - TTL_MS,
                maxCommands = MAX_COMMANDS,
            )
            dao.listPending()
        }
    }

    suspend fun ack(clientMsgId: String): Boolean = mutex.withLock {
        dao.deleteById(clientMsgId) > 0
    }

    suspend fun pending(): List<OutboxEntity> = mutex.withLock {
        dao.deleteOlderThan(clockMs() - TTL_MS)
        dao.listPending()
    }

    suspend fun size(): Int = mutex.withLock {
        dao.deleteOlderThan(clockMs() - TTL_MS)
        dao.count()
    }

    suspend fun pruneExpired(nowMs: Long = clockMs()): Int = mutex.withLock {
        dao.deleteOlderThan(nowMs - TTL_MS)
    }

    companion object {
        const val MAX_COMMANDS: Int = 50
        const val TTL_MS: Long = 48L * 60L * 60L * 1000L
    }
}
