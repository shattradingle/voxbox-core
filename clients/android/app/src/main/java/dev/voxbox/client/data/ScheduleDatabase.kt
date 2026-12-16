package dev.voxbox.client.data

import android.content.Context
import androidx.room.ColumnInfo
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase

/**
 * Local mirror of the server deadline/timer/alarm snapshot.
 *
 * Primary key is (event_id, fire_seq): a snooze bumps fire_seq and replaces the earlier row for
 * the same event. Rows with a stale fire_seq are ignored during reconciliation.
 */
@Entity(tableName = "deadlines", primaryKeys = ["event_id", "fire_seq"])
data class DeadlineEntity(
    @ColumnInfo(name = "event_id")
    val eventId: String,
    @ColumnInfo(name = "fire_seq")
    val fireSeq: Int,
    @ColumnInfo(name = "item_id")
    val itemId: String,
    /** Full protocol id (`kind:id:fire_seq`) used for result_ack. */
    @ColumnInfo(name = "protocol_event_id")
    val protocolEventId: String,
    @ColumnInfo(name = "kind")
    val kind: String,
    @ColumnInfo(name = "label")
    val label: String,
    @ColumnInfo(name = "body")
    val body: String,
    /** Epoch milliseconds; 0 when the server sent no due time. */
    @ColumnInfo(name = "due_at_ms")
    val dueAtMs: Long,
    @ColumnInfo(name = "time_str")
    val timeStr: String,
    @ColumnInfo(name = "status")
    val status: String,
    @ColumnInfo(name = "recurrence")
    val recurrence: String,
    @ColumnInfo(name = "updated_at_ms")
    val updatedAtMs: Long,
    /** True once this device already raised the local alarm/notification for this fire_seq. */
    @ColumnInfo(name = "local_fired")
    val localFired: Boolean = false,
)

@Dao
interface DeadlineDao {
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(entity: DeadlineEntity)

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertAll(entities: List<DeadlineEntity>)

    @Query("SELECT * FROM deadlines WHERE event_id = :eventId ORDER BY fire_seq ASC")
    suspend fun rowsForEvent(eventId: String): List<DeadlineEntity>

    @Query("SELECT * FROM deadlines ORDER BY due_at_ms ASC, event_id ASC")
    suspend fun listAll(): List<DeadlineEntity>

    @Query("DELETE FROM deadlines WHERE event_id = :eventId")
    suspend fun deleteByEvent(eventId: String): Int

    @Query("DELETE FROM deadlines WHERE event_id = :eventId AND fire_seq < :fireSeq")
    suspend fun deleteBelow(eventId: String, fireSeq: Int): Int

    @Query("UPDATE deadlines SET local_fired = 1 WHERE event_id = :eventId AND fire_seq = :fireSeq")
    suspend fun markLocalFired(eventId: String, fireSeq: Int): Int

    @Query("UPDATE deadlines SET local_fired = 0 WHERE event_id = :eventId AND fire_seq = :fireSeq")
    suspend fun clearLocalFired(eventId: String, fireSeq: Int): Int

    @Query("SELECT * FROM deadlines WHERE local_fired = 1 ORDER BY due_at_ms ASC")
    suspend fun listLocalFired(): List<DeadlineEntity>
}

@Database(entities = [DeadlineEntity::class], version = 1, exportSchema = false)
abstract class ScheduleDatabase : RoomDatabase() {
    abstract fun deadlineDao(): DeadlineDao

    companion object {
        fun create(context: Context): ScheduleDatabase =
            Room.databaseBuilder(
                context.applicationContext,
                ScheduleDatabase::class.java,
                "voxbox_schedule.db"
            ).build()
    }
}
