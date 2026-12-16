package dev.voxbox.client.audio

import android.content.Context
import android.content.Intent
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.os.Build
import android.view.KeyEvent

/**
 * Earbud AVRCP touch trigger backed by an active MediaSession kept in STATE_PAUSED
 * so music apps retain control while actively playing, with strict 600 ms deduplication.
 */
class MediaButtonTrigger(
    private val context: Context,
    private val onEarbudTap: (source: String) -> Unit,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {
    private var session: MediaSession? = null
    private var lastFireMs: Long = Long.MIN_VALUE

    fun start() {
        if (session != null) return
        runCatching {
            val appCtx = context.applicationContext ?: context
            val ms = MediaSession(appCtx, "VoxboxMediaTrigger")
            @Suppress("DEPRECATION")
            ms.setFlags(
                MediaSession.FLAG_HANDLES_MEDIA_BUTTONS or
                    MediaSession.FLAG_HANDLES_TRANSPORT_CONTROLS
            )
            ms.setCallback(object : MediaSession.Callback() {
                override fun onPlay() { dispatchTap("play") }
                override fun onPause() { dispatchTap("pause") }
                override fun onStop() { dispatchTap("stop") }
                override fun onSkipToNext() { dispatchTap("next") }
                override fun onSkipToPrevious() { dispatchTap("previous") }

                override fun onMediaButtonEvent(mediaButtonIntent: Intent): Boolean {
                    val ke: KeyEvent? = if (Build.VERSION.SDK_INT >= 33) {
                        mediaButtonIntent.getParcelableExtra(
                            Intent.EXTRA_KEY_EVENT,
                            KeyEvent::class.java
                        )
                    } else {
                        @Suppress("DEPRECATION")
                        mediaButtonIntent.getParcelableExtra(Intent.EXTRA_KEY_EVENT)
                    }
                    if (ke != null && ke.action == KeyEvent.ACTION_DOWN) {
                        dispatchTap("key_${ke.keyCode}")
                    }
                    return true
                }
            })
            ms.setPlaybackState(
                PlaybackState.Builder()
                    .setActions(
                        PlaybackState.ACTION_PLAY or
                            PlaybackState.ACTION_PAUSE or
                            PlaybackState.ACTION_PLAY_PAUSE or
                            PlaybackState.ACTION_SKIP_TO_NEXT or
                            PlaybackState.ACTION_SKIP_TO_PREVIOUS
                    )
                    .setState(PlaybackState.STATE_PAUSED, 0L, 1.0f)
                    .build()
            )
            ms.isActive = true
            session = ms
        }
    }

    fun stop() {
        val current = session
        session = null
        if (current != null) {
            runCatching {
                current.isActive = false
                current.release()
            }
        }
    }

    fun isActive(): Boolean = session != null

    /** Visible for testing: applies the 600 ms dedup gate before firing callback. */
    fun dispatchTap(source: String): Boolean {
        val now = clockMs()
        if (lastFireMs != Long.MIN_VALUE && (now - lastFireMs) < DEDUPE_MS) {
            return false
        }
        lastFireMs = now
        runCatching { onEarbudTap(source) }
        return true
    }

    companion object {
        const val DEDUPE_MS: Long = 600L
    }
}
