package dev.voxbox.client.service

import android.content.Context
import dev.voxbox.client.data.DeadlineItem
import dev.voxbox.client.data.ScheduleRepository
import dev.voxbox.client.schedule.DeadlineScheduler
import java.util.Calendar
import java.util.UUID
import java.util.regex.Pattern

/**
 * Commands that run entirely on-device so clock, local timers, and cached state still work with no
 * server connection. `handle` returns null for anything that must keep using the server outbox.
 *
 * Local timers are intentionally local-only (created in the Room deadline mirror and armed with
 * AlarmManager). Clock and timer status/cancel commands are always local.
 */
class LocalCommands(
    private val context: Context,
    private val repo: ScheduleRepository,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {

    private val timeRe = Pattern.compile(
        "^(?:what(?:'s| is) the time|what time is it|check (?:the )?time|current time|time|clock)$",
        Pattern.CASE_INSENSITIVE,
    )
    private val timerSetRe = Pattern.compile(
        "^(?:set|start|create|make)?\\s*(?:a\\s+)?timer\\s+(?:for\\s+|of\\s+)?(.+)$",
        Pattern.CASE_INSENSITIVE,
    )
    private val timerLeftRe = Pattern.compile(
        "^(?:how long(?: left| is left| left on (?:the |my )?timer)?|how much time(?: is)? left|" +
            "time left|check (?:the |my )?timers?|list (?:the |my )?timers?|timers?)$",
        Pattern.CASE_INSENSITIVE,
    )
    private val timerCancelRe = Pattern.compile(
        "^(?:cancel|stop|clear|delete|remove)\\s+(?:the\\s+|my\\s+)?(?:timer|timers?)\\s*(?:(?:called|named)\\s+)?(.+)?$",
        Pattern.CASE_INSENSITIVE,
    )
    private val durationRe = Pattern.compile(
        "(\\d+(?:\\.\\d+)?)\\s*(hours?|hrs?|hr|h|minutes?|mins?|min|m|seconds?|secs?|sec|s)\\b",
        Pattern.CASE_INSENSITIVE,
    )
    private val namedRe = Pattern.compile(
        "\\s*(?:called|named|labelled|labeled)\\s+(.+)$",
        Pattern.CASE_INSENSITIVE,
    )

    suspend fun handle(text: String): String? {
        val norm = text.trim().lowercase().replace(Regex("\\s+"), " ")
        if (norm.isEmpty()) return null

        if (timeRe.matcher(norm).matches()) return clockReply()

        if (timerLeftRe.matcher(norm).matches()) return timerStatusReply()

        val cancel = timerCancelRe.matcher(norm)
        if (cancel.matches()) return cancelTimers(cancel.group(1)?.trim())

        val set = timerSetRe.matcher(norm)
        if (set.matches()) {
            val body = set.group(1)?.trim().orEmpty()
            val named = namedRe.matcher(body)
            val hasName = named.find()
            val label = if (hasName) named.group(1)?.trim().orEmpty() else ""
            val durationText = if (hasName) body.substring(0, named.start()) else body
            val seconds = parseDurationSeconds(durationText)
            if (seconds == null) return "I need a duration, like \"timer for 5 minutes\"."
            return createTimer(seconds, label)
        }
        return null
    }

    fun clockReply(nowMs: Long = clockMs()): String {
        val cal = Calendar.getInstance().apply { timeInMillis = nowMs }
        return "It's %02d:%02d.".format(cal.get(Calendar.HOUR_OF_DAY), cal.get(Calendar.MINUTE))
    }

    suspend fun timerStatusReply(nowMs: Long = clockMs()): String {
        val timers = repo.localTimers().sortedBy { it.dueAtMs }
        if (timers.isEmpty()) return "No timers running."
        val parts = timers.map { t ->
            val remaining = t.dueAtMs - nowMs
            val name = t.label.ifBlank { "timer" }
            if (remaining <= 0L) "$name: done" else "$name: ${formatDuration(remaining)} left"
        }
        return "Timers: ${parts.joinToString(", ")}."
    }

    private suspend fun createTimer(seconds: Long, label: String): String {
        val now = clockMs()
        val localId = "local-${UUID.randomUUID().toString().take(8)}"
        val item = DeadlineItem(
            eventId = "timer:$localId",
            itemId = localId,
            protocolEventId = "timer:$localId:1",
            kind = "timer",
            label = label.ifBlank { "timer" },
            body = "",
            dueAtMs = now + seconds * 1000L,
            timeStr = "",
            status = "active",
            fireSeq = 1,
            recurrence = "",
            updatedAtMs = now,
        )
        val stored = repo.insertLocal(item)
        DeadlineScheduler.schedule(context, stored, nowMs = now)
        val human = formatDuration(seconds * 1000L)
        return if (label.isBlank()) "Timer set for $human." else "Timer set for $human ($label)."
    }

    suspend fun cancelTimers(query: String?): String {
        val wanted = query?.trim().orEmpty()
        val timers = repo.localTimers().filter { t ->
            wanted.isBlank() || wanted.equals("all", ignoreCase = true) ||
                t.label.contains(wanted, ignoreCase = true) ||
                t.itemId.contains(wanted, ignoreCase = true)
        }
        if (timers.isEmpty()) return "No matching timer."
        for (t in timers) {
            repo.cancel(t)
            DeadlineScheduler.cancel(context, t.eventId, t.fireSeq)
        }
        return if (timers.size == 1) "Cancelled timer." else "Cancelled ${timers.size} timers."
    }

    /** Accepts "5 minutes", "90s", "1 hour 30 minutes", "2h 10m". */
    fun parseDurationSeconds(text: String): Long? {
        var totalMs = 0.0
        var found = false
        val m = durationRe.matcher(text)
        while (m.find()) {
            val amount = m.group(1)?.toDoubleOrNull() ?: continue
            val unit = m.group(2)?.lowercase().orEmpty()
            val multiplier = when (unit.first()) {
                'h' -> 3600.0
                'm' -> 60.0
                else -> 1.0
            }
            totalMs += amount * multiplier * 1000.0
            found = true
        }
        if (!found) {
            val bare = text.trim().toDoubleOrNull()
            if (bare != null && bare > 0.0) {
                totalMs = bare * 60_000.0
                found = true
            }
        }
        return if (!found || totalMs <= 0.0) null else (totalMs / 1000.0).toLong().coerceAtLeast(1L)
    }

    fun formatDuration(ms: Long): String {
        val totalSeconds = (ms / 1000L).coerceAtLeast(1L)
        val hours = totalSeconds / 3600L
        val minutes = (totalSeconds % 3600L) / 60L
        val seconds = totalSeconds % 60L
        val parts = mutableListOf<String>()
        if (hours > 0) parts.add("${hours}h")
        if (minutes > 0) parts.add("${minutes}m")
        if (seconds > 0 && hours == 0L) parts.add("${seconds}s")
        return parts.joinToString(" ")
    }
}
