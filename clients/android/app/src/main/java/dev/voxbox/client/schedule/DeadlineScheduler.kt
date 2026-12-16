package dev.voxbox.client.schedule

import android.app.AlarmManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import dev.voxbox.client.data.DeadlineEntity
import dev.voxbox.client.data.ScheduleRepository
import kotlinx.coroutines.runBlocking

/**
 * Schedules local AlarmManager entries for mirrored deadlines so timers/alarms/reminders still
 * fire when the server is unreachable or the app process was killed.
 *
 * Uses setAndAllowWhileIdle (inexact, no SCHEDULE_EXACT_ALARM permission) with RTC_WAKEUP so a
 * due reminder can still arrive after deep sleep. A SharedPreferences index of scheduled keys is
 * kept so deletes, tombstones, completed/cancelled rows, and reboot reschedules can cancel stale
 * PendingIntents without needing the deleted row.
 */
object DeadlineScheduler {

    const val EXTRA_EVENT_ID = "event_id"
    const val EXTRA_FIRE_SEQ = "fire_seq"
    const val EXTRA_KIND = "kind"
    const val EXTRA_LABEL = "label"
    const val EXTRA_BODY = "body"

    private const val INDEX_PREFS = "voxbox_alarm_index"
    private const val INDEX_KEY = "scheduled_keys"

    private fun key(eventId: String, fireSeq: Int): String = "$eventId@$fireSeq"

    private fun requestCode(eventId: String, fireSeq: Int): Int = key(eventId, fireSeq).hashCode()

    private fun pendingIntent(context: Context, entity: DeadlineEntity): PendingIntent {
        val intent = Intent(context, DeadlineAlarmReceiver::class.java).apply {
            action = DeadlineAlarmReceiver.ACTION_FIRE
            putExtra(EXTRA_EVENT_ID, entity.eventId)
            putExtra(EXTRA_FIRE_SEQ, entity.fireSeq)
            putExtra(EXTRA_KIND, entity.kind)
            putExtra(EXTRA_LABEL, entity.label)
            putExtra(EXTRA_BODY, entity.body)
        }
        return PendingIntent.getBroadcast(
            context,
            requestCode(entity.eventId, entity.fireSeq),
            intent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
    }

    private fun alarmManager(context: Context): AlarmManager? =
        context.getSystemService(Context.ALARM_SERVICE) as? AlarmManager

    /** Schedule a single active, future deadline. Returns true when an alarm was armed. */
    fun schedule(context: Context, entity: DeadlineEntity, nowMs: Long = System.currentTimeMillis()): Boolean {
        if (entity.status != "active" || entity.dueAtMs <= 0L) return false
        val am = alarmManager(context) ?: return false
        if (entity.dueAtMs <= nowMs - 1000L) return false
        val triggerAt = entity.dueAtMs.coerceAtLeast(nowMs + 250L)
        return runCatching {
            am.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, triggerAt, pendingIntent(context, entity))
            rememberScheduled(context, setOf(key(entity.eventId, entity.fireSeq)))
            true
        }.getOrDefault(false)
    }

    fun cancel(context: Context, eventId: String, fireSeq: Int) {
        val am = alarmManager(context)
        val pi = PendingIntent.getBroadcast(
            context,
            requestCode(eventId, fireSeq),
            Intent(context, DeadlineAlarmReceiver::class.java)
                .setAction(DeadlineAlarmReceiver.ACTION_FIRE),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        runCatching { am?.cancel(pi) }
        runCatching { pi.cancel() }
    }

    /**
     * Reconcile the AlarmManager index against the local mirror: arm every active future deadline
     * and cancel every previously armed key that is no longer present (delete/tombstone/cancel/
     * completion). Safe to call on every schedule_sync and on BOOT_COMPLETED.
     */
    suspend fun resync(
        context: Context,
        repo: ScheduleRepository,
        nowMs: Long = System.currentTimeMillis(),
    ): Int {
        val now = nowMs
        val rows = repo.all()
        val wanted = rows.filter { it.status == "active" && it.dueAtMs > now }
        val wantedKeys = wanted.map { key(it.eventId, it.fireSeq) }.toSet()
        val previous = scheduledKeys(context)
        for (staleKey in previous - wantedKeys) {
            val split = staleKey.substringBeforeLast('@')
            val seq = staleKey.substringAfterLast('@').toIntOrNull() ?: 0
            cancel(context, split, seq)
        }
        var armed = 0
        for (row in wanted) {
            if (schedule(context, row, nowMs = now)) armed += 1
        }
        rememberScheduled(context, wantedKeys)
        return armed
    }

    /** Boot/resume path: reopen the mirror and re-arm everything still pending. */
    fun resyncBlocking(context: Context): Int {
        val db = dev.voxbox.client.data.ScheduleDatabase.create(context)
        return try {
            runBlocking { resync(context, ScheduleRepository(db.deadlineDao())) }
        } finally {
            runCatching { db.close() }
        }
    }

    private fun scheduledKeys(context: Context): Set<String> {
        val raw = context.getSharedPreferences(INDEX_PREFS, Context.MODE_PRIVATE)
            .getString(INDEX_KEY, "")
            .orEmpty()
        return raw.split('\n').filter { it.isNotBlank() }.toSet()
    }

    private fun rememberScheduled(context: Context, keys: Set<String>) {
        context.getSharedPreferences(INDEX_PREFS, Context.MODE_PRIVATE)
            .edit()
            .putString(INDEX_KEY, keys.joinToString("\n"))
            .apply()
    }
}
