package dev.voxbox.client

import android.app.AlarmManager
import android.app.Notification
import android.app.NotificationManager
import android.content.Context
import android.content.Intent
import androidx.room.Room
import androidx.test.core.app.ApplicationProvider
import dev.voxbox.client.data.DeadlineItem
import dev.voxbox.client.data.ScheduleDatabase
import dev.voxbox.client.data.ScheduleRepository
import dev.voxbox.client.schedule.BootReceiver
import dev.voxbox.client.schedule.DeadlineAlarmReceiver
import dev.voxbox.client.schedule.DeadlineNotifications
import dev.voxbox.client.schedule.DeadlineScheduler
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class DeadlineSchedulerTest {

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

    private fun item(dueAtMs: Long, seq: Int = 1, status: String = "active") = DeadlineItem(
        eventId = "timer:tmr-sched:$seq",
        itemId = "tmr-sched",
        kind = "timer",
        label = "tea",
        body = "",
        dueAtMs = dueAtMs,
        timeStr = "",
        status = status,
        fireSeq = seq,
        recurrence = "",
        updatedAtMs = 1_000L,
    )

    @Test
    fun schedulesFutureAlarmAndResyncCancelsRemovedDeadline() = runBlocking {
        repo.insertLocal(item(System.currentTimeMillis() + 60_000L))
        val am = context.getSystemService(Context.ALARM_SERVICE) as AlarmManager
        val shadow = Shadows.shadowOf(am)

        assertEquals(1, DeadlineScheduler.resync(context, repo))
        val alarm = shadow.peekNextScheduledAlarm()
        assertNotNull(alarm)
        assertTrue(alarm.allowWhileIdle)
        assertEquals(AlarmManager.RTC_WAKEUP, alarm.type)
        assertTrue(alarm.triggerAtTime >= System.currentTimeMillis() + 55_000L)

        // Tombstone / cancellation removes the row -> resync must cancel the PendingIntent
        DeadlineScheduler.cancel(context, "timer:tmr-sched:1", 1)
        assertNull(shadow.peekNextScheduledAlarm())

        // Delivered rows are not re-armed
        repo.insertLocal(item(System.currentTimeMillis() + 60_000L, status = "delivered"))
        assertEquals(0, DeadlineScheduler.resync(context, repo))
        assertNull(shadow.peekNextScheduledAlarm())
    }

    @Test
    fun alarmReceiverShowsLocalNotificationMarksFiredAndNeverSaysWakeUp() = runBlocking {
        val dueAt = System.currentTimeMillis() + 60_000L
        val stored = repo.insertLocal(item(dueAt))
        val intent = Intent(context, DeadlineAlarmReceiver::class.java).apply {
            action = DeadlineAlarmReceiver.ACTION_FIRE
            putExtra(DeadlineScheduler.EXTRA_EVENT_ID, stored.eventId)
            putExtra(DeadlineScheduler.EXTRA_FIRE_SEQ, stored.fireSeq)
            putExtra(DeadlineScheduler.EXTRA_KIND, "alarm")
            putExtra(DeadlineScheduler.EXTRA_LABEL, "standup")
            putExtra(DeadlineScheduler.EXTRA_BODY, "daily standup")
        }
        // Receiver opens its own database file, so mirror the row into that DB first.
        val fileDb = ScheduleDatabase.create(context)
        try {
            ScheduleRepository(fileDb.deadlineDao()).insertLocal(item(dueAt))
        } finally {
            fileDb.close()
        }

        val receiver = DeadlineAlarmReceiver()
        runCatching { receiver.onReceive(context, intent) } // goAsync not used; executes synchronously

        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val notifications = Shadows.shadowOf(nm).activeNotifications
        assertEquals(1, notifications.size)
        val notification = notifications.first().notification
        assertEquals(DeadlineNotifications.CHANNEL_ID, notification.channelId)
        val title = notification.extras.getString(Notification.EXTRA_TITLE).orEmpty()
        val text = notification.extras.getString(Notification.EXTRA_TEXT).orEmpty()
        assertTrue(title.contains("Alarm"))
        assertFalse(title.lowercase().contains("wake"))
        assertFalse(text.lowercase().contains("wake"))

        val reloaded = ScheduleDatabase.create(context)
        try {
            val fired = ScheduleRepository(reloaded.deadlineDao()).localFired()
            assertEquals(listOf(stored.eventId), fired.map { it.eventId })
        } finally {
            reloaded.close()
        }
    }

    @Test
    fun bootReceiverReschedulesFromPersistedMirror() = runBlocking {
        val dueAt = System.currentTimeMillis() + 120_000L
        val fileDb = ScheduleDatabase.create(context)
        try {
            ScheduleRepository(fileDb.deadlineDao()).insertLocal(
                item(dueAt).copy(eventId = "timer:tmr-boot:1", itemId = "tmr-boot")
            )
        } finally {
            fileDb.close()
        }

        val am = context.getSystemService(Context.ALARM_SERVICE) as AlarmManager
        val shadow = Shadows.shadowOf(am)
        assertNull(shadow.peekNextScheduledAlarm())

        BootReceiver().onReceive(context, Intent(Intent.ACTION_BOOT_COMPLETED))
        val alarm = shadow.peekNextScheduledAlarm()
        assertNotNull(alarm)
        assertTrue(alarm.triggerAtTime >= System.currentTimeMillis() + 110_000L)
    }

    @Test
    fun notificationTextIsKindSpecificAndPrivacySafe() {
        val timer = DeadlineNotifications.text("timer", "tea", "")
        assertEquals("Timer done: tea", timer.first)

        val reminder = DeadlineNotifications.text("reminder", "", "call mum")
        assertEquals("Reminder", reminder.first)
        assertEquals("call mum", reminder.second)

        val alarm = DeadlineNotifications.text("alarm", "", "")
        assertEquals("Alarm", alarm.first)

        for (kind in listOf("timer", "alarm", "reminder")) {
            val text = DeadlineNotifications.text(kind, "thing", "body").let { it.first + " " + it.second }
            assertFalse(text.lowercase().contains("wake"))
        }
    }
}
