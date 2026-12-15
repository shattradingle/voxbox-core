package dev.voxbox.client.data

import org.json.JSONObject

/** A single deadline from a `schedule_sync` frame, already converted to epoch milliseconds. */
data class DeadlineItem(
    val eventId: String,
    val itemId: String,
    val kind: String,
    val label: String,
    val body: String,
    val dueAtMs: Long,
    val timeStr: String,
    val status: String,
    val fireSeq: Int,
    val recurrence: String,
    val updatedAtMs: Long,
    /** Full `kind:id:fire_seq` id used by the server result_ack protocol. */
    val protocolEventId: String = "$kind:$itemId:$fireSeq",
) {
    fun toEntity(localFired: Boolean = false): DeadlineEntity = DeadlineEntity(
        eventId = eventId,
        fireSeq = fireSeq,
        itemId = itemId,
        protocolEventId = protocolEventId.ifBlank { eventId },
        kind = kind,
        label = label,
        body = body,
        dueAtMs = dueAtMs,
        timeStr = timeStr,
        status = status,
        recurrence = recurrence,
        updatedAtMs = updatedAtMs,
        localFired = localFired,
    )
}

/**
 * Tombstone from a `schedule_sync` frame. A null fireSeq deletes the event regardless of seq;
 * `updatedAtMs` is the server delete timestamp used to spot a delayed tombstone.
 */
data class DeadlineTombstone(
    val eventId: String,
    val fireSeq: Int? = null,
    val updatedAtMs: Long = 0L,
)

data class ScheduleSyncPayload(
    val items: List<DeadlineItem>,
    val tombstones: List<DeadlineTombstone>,
)

/**
 * Parses the server `schedule_sync` snapshot frame.
 *
 * Server timestamps are epoch seconds (float); values already in milliseconds are accepted too.
 * The stored reconcile key is the stable `kind:id` part of `event_id`; the full
 * `kind:id:fire_seq` id is kept for the server's due/result_ack protocol.
 */
object ScheduleSyncParser {

    fun parse(frame: JSONObject): ScheduleSyncPayload {
        val items = mutableListOf<DeadlineItem>()
        val tombstones = mutableListOf<DeadlineTombstone>()
        val rawItems = frame.optJSONArray("items")
        if (rawItems != null) {
            for (i in 0 until rawItems.length()) {
                val obj = rawItems.optJSONObject(i) ?: continue
                parseItem(obj)?.let { items.add(it) }
            }
        }
        for (key in listOf("tombstones", "deleted", "cancelled")) {
            val arr = frame.optJSONArray(key) ?: continue
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i)
                if (obj != null) {
                    val eventId = obj.optString("event_id", obj.optString("id", ""))
                    if (eventId.isNotBlank()) {
                        val seq = obj.optInt("fire_seq", 0).takeIf { it > 0 }
                        val updatedAt = epochMillis(obj.opt("updated_at") ?: obj.opt("deleted_at"))
                        tombstones.add(
                            DeadlineTombstone(normalizeEventKey(eventId), seq, updatedAt)
                        )
                    }
                } else {
                    val id = arr.optString(i, "")
                    if (id.isNotBlank()) tombstones.add(DeadlineTombstone(normalizeEventKey(id)))
                }
            }
        }
        return ScheduleSyncPayload(items, tombstones)
    }

    private fun parseItem(obj: JSONObject): DeadlineItem? {
        val itemId = obj.optString("id", "")
        val kind = obj.optString("kind", "").ifBlank { "reminder" }
        val fireSeq = obj.optInt("fire_seq", 1).coerceAtLeast(1)
        val rawEventId = obj.optString("event_id", "")
        val protocolEventId = rawEventId.ifBlank {
            if (itemId.isBlank()) "" else "$kind:$itemId:$fireSeq"
        }
        val eventId = stableEventKey(protocolEventId, kind, itemId)
        if (eventId.isBlank()) return null
        return DeadlineItem(
            eventId = eventId,
            itemId = itemId.ifBlank { eventId },
            kind = kind,
            label = obj.optString("label", ""),
            body = obj.optString("body", ""),
            dueAtMs = epochMillis(obj.opt("due_at")),
            timeStr = obj.optString("time_str", ""),
            status = obj.optString("status", "active").ifBlank { "active" },
            fireSeq = fireSeq,
            recurrence = obj.opt("recurrence")?.toString()?.takeUnless { it == "null" }.orEmpty(),
            updatedAtMs = epochMillis(obj.opt("updated_at")),
            protocolEventId = protocolEventId,
        )
    }

    private val protocolIdRe = Regex("^([a-z_]+):(.+):(\\d+)$")

    /**
     * The server due/ack id is `kind:id:fire_seq`, while schedule_sync may carry that same id for a
     * specific fire. Reconcile on the stable `kind:id` part and keep the full id separately so
     * snoozes/edits of one event replace each other instead of creating parallel rows.
     */
    fun normalizeEventKey(raw: String): String {
        val m = protocolIdRe.matchEntire(raw.trim()) ?: return raw.trim()
        return "${m.groupValues[1]}:${m.groupValues[2]}"
    }

    private fun stableEventKey(protocolEventId: String, kind: String, itemId: String): String {
        if (protocolEventId.isNotBlank()) {
            val normalized = normalizeEventKey(protocolEventId)
            if (normalized.isNotBlank()) return normalized
        }
        return if (itemId.isNotBlank()) "$kind:$itemId" else ""
    }

    /** Server uses epoch seconds; accept milliseconds (and numeric strings) without guessing wrong. */
    private fun epochMillis(raw: Any?): Long {
        val value = when (raw) {
            is Number -> raw.toDouble()
            is String -> raw.toDoubleOrNull() ?: 0.0
            else -> 0.0
        }
        if (value <= 0.0) return 0L
        return if (value >= 1e11) value.toLong() else (value * 1000.0).toLong()
    }
}

/**
 * Reconciles server snapshots into the local Room mirror.
 *
 * Rules:
 * - A row only replaces/creates when its fire_seq is >= the highest stored seq for that event.
 *   Lower seq is stale and ignored; equal seq is an edit, applied only when updated_at is newer.
 * - A higher fire_seq (snooze/recurrence) removes older pending rows for that event.
 * - Tombstones delete every row for the event; a tombstone with an older fire_seq than what is
 *   stored is stale and ignored so a delayed delete cannot erase a fresher snooze. A tombstone for
 *   the stored fire_seq whose delete timestamp predates the stored edit is also stale.
 */
class ScheduleRepository(
    private val dao: DeadlineDao,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {

    suspend fun applySnapshot(payload: ScheduleSyncPayload): Int {
        var changed = 0
        for (item in payload.items) {
            val existing = dao.rowsForEvent(item.eventId)
            val maxSeq = existing.maxOfOrNull { it.fireSeq } ?: 0
            if (item.fireSeq < maxSeq) continue // stale fire_seq
            if (item.fireSeq == maxSeq) {
                val current = existing.firstOrNull { it.fireSeq == item.fireSeq }
                if (current != null && current.updatedAtMs > item.updatedAtMs) continue // stale edit
            } else if (existing.isNotEmpty()) {
                dao.deleteBelow(item.eventId, item.fireSeq)
            }
            dao.upsert(item.toEntity())
            changed += 1
        }
        for (tombstone in payload.tombstones) {
            val rows = dao.rowsForEvent(tombstone.eventId)
            if (rows.isEmpty()) continue
            val maxSeq = rows.maxOf { it.fireSeq }
            if (tombstone.fireSeq != null) {
                if (maxSeq > tombstone.fireSeq) continue // stale delete for a superseded fire
                // A delayed tombstone for the same fire must not erase a newer edit of that row.
                val stored = rows.firstOrNull { it.fireSeq == tombstone.fireSeq }
                if (stored != null && stored.updatedAtMs > tombstone.updatedAtMs) continue
            }
            changed += dao.deleteByEvent(tombstone.eventId)
        }
        return changed
    }

    suspend fun all(): List<DeadlineEntity> = dao.listAll()

    suspend fun active(): List<DeadlineEntity> =
        dao.listAll().filter { it.status == "active" && it.dueAtMs > 0L }

    /** True when an active deadline is due (or overdue) and was not delivered yet. */
    suspend fun dueLocal(nowMs: Long = clockMs()): List<DeadlineEntity> =
        dao.listAll().filter {
            it.status == "active" && it.dueAtMs > 0L && it.dueAtMs <= nowMs && !it.localFired
        }

    suspend fun localTimers(): List<DeadlineEntity> =
        dao.listAll().filter { it.kind == "timer" && it.status == "active" }

    suspend fun insertLocal(item: DeadlineItem): DeadlineEntity {
        val entity = item.toEntity()
        dao.upsert(entity)
        return entity
    }

    suspend fun cancel(entity: DeadlineEntity) {
        dao.upsert(entity.copy(status = "cancelled", updatedAtMs = clockMs()))
    }

    suspend fun markLocalFired(eventId: String, fireSeq: Int) {
        dao.markLocalFired(eventId, fireSeq)
    }

    suspend fun clearLocalFired(eventId: String, fireSeq: Int) {
        dao.clearLocalFired(eventId, fireSeq)
    }

    suspend fun localFired(): List<DeadlineEntity> = dao.listLocalFired()

    suspend fun pendingAcks(): List<DeadlineEntity> = dao.listLocalFired()

    suspend fun onEventAcked(eventId: String, fireSeq: Int) {
        dao.clearLocalFired(eventId, fireSeq)
    }
}
