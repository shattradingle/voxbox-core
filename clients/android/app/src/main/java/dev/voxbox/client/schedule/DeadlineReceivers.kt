package dev.voxbox.client.schedule

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import dev.voxbox.client.R
import dev.voxbox.client.data.ScheduleDatabase
import dev.voxbox.client.data.ScheduleRepository
import dev.voxbox.client.ui.MainActivity
import kotlinx.coroutines.runBlocking

/**
 * Notification wording for local deadline alarms. Deliberately kind-specific and never assumes a
 * reminder is a wake-up alarm ("wake up"/"wake-up" wording is never generated).
 */
object DeadlineNotifications {
    const val CHANNEL_ID = "voxbox_deadlines"

    fun text(kind: String, label: String, body: String): Pair<String, String> {
        val cleanLabel = label.trim()
        val cleanBody = body.trim()
        return when (kind) {
            "timer" -> {
                val title = if (cleanLabel.isBlank() || cleanLabel == "timer") "Timer done" else "Timer done: $cleanLabel"
                title to cleanBody
            }
            "alarm" -> {
                val title = if (cleanLabel.isBlank() || cleanLabel == "alarm") "Alarm" else "Alarm: $cleanLabel"
                title to cleanBody
            }
            else -> {
                val title = if (cleanLabel.isBlank()) {
                    "Reminder"
                } else {
                    "Reminder: ${cleanLabel.take(80)}"
                }
                title to cleanBody.ifBlank { cleanLabel }
            }
        }
    }

    fun ensureChannel(context: Context) {
        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        if (nm.getNotificationChannel(CHANNEL_ID) != null) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            context.getString(R.string.deadline_channel_name),
            NotificationManager.IMPORTANCE_HIGH,
        ).apply {
            description = context.getString(R.string.deadline_channel_desc)
            setShowBadge(true)
            // Content is hidden on the lock screen; the alert itself still fires.
            lockscreenVisibility = Notification.VISIBILITY_PRIVATE
        }
        nm.createNotificationChannel(channel)
    }

    fun show(context: Context, eventId: String, fireSeq: Int, kind: String, label: String, body: String) {
        ensureChannel(context)
        val manager = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        if (!manager.areNotificationsEnabled()) return
        val (title, text) = text(kind, label, body)
        val open = PendingIntent.getActivity(
            context,
            0,
            Intent(context, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val notification = Notification.Builder(context, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_voxbox)
            .setContentTitle(title)
            .setContentText(text.take(120))
            .setStyle(Notification.BigTextStyle().bigText(text.take(2048)))
            .setContentIntent(open)
            .setAutoCancel(true)
            .setVisibility(Notification.VISIBILITY_PRIVATE)
            .build()
        runCatching { manager.notify("${eventId}@$fireSeq".hashCode(), notification) }
    }
}

/**
 * Fires local alarms for mirrored deadlines even when the server is unreachable or the app was
 * killed. Marks the row local_fired so the reconnect path can send `result_ack` for it, which
 * stops the server from re-delivering the same deadline as a server notification.
 */
class DeadlineAlarmReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != ACTION_FIRE) return
        val eventId = intent.getStringExtra(DeadlineScheduler.EXTRA_EVENT_ID) ?: return
        val fireSeq = intent.getIntExtra(DeadlineScheduler.EXTRA_FIRE_SEQ, 1)
        val kind = intent.getStringExtra(DeadlineScheduler.EXTRA_KIND).orEmpty()
        val label = intent.getStringExtra(DeadlineScheduler.EXTRA_LABEL).orEmpty()
        val body = intent.getStringExtra(DeadlineScheduler.EXTRA_BODY).orEmpty()

        val db = ScheduleDatabase.create(context)
        try {
            runBlocking {
                val repo = ScheduleRepository(db.deadlineDao())
                repo.markLocalFired(eventId, fireSeq)
            }
        } finally {
            runCatching { db.close() }
        }
        DeadlineNotifications.show(context, eventId, fireSeq, kind, label, body)
    }

    companion object {
        const val ACTION_FIRE = "dev.voxbox.client.action.DEADLINE_FIRE"
    }
}

/** Re-arms mirrored deadlines after reboot; the AlarmManager queue does not survive a restart. */
class BootReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val action = intent.action ?: return
        if (action != Intent.ACTION_BOOT_COMPLETED &&
            action != Intent.ACTION_MY_PACKAGE_REPLACED
        ) {
            return
        }
        runCatching { DeadlineScheduler.resyncBlocking(context) }
    }
}
