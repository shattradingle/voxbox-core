package dev.voxbox.client.audio

import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager

/**
 * Serialized transient-ducking AudioFocus manager for Voxbox playback.
 * Requests AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK only while assistant audio is actively playing,
 * and restores background music immediately on drain, barge-in, route loss, or disconnect.
 */
class AudioFocusController(
    private val backend: FocusBackend,
    private val onFocusLost: () -> Unit = {},
) {
    interface FocusBackend {
        fun requestTransientDuck(
            usage: Int,
            contentType: Int,
            onFocusChange: AudioManager.OnAudioFocusChangeListener,
        ): Boolean

        fun abandon()
    }

    private val lock = Any()
    @Volatile
    var hasFocus: Boolean = false
        private set

    private val focusListener = AudioManager.OnAudioFocusChangeListener { focusChange ->
        when (focusChange) {
            AudioManager.AUDIOFOCUS_LOSS,
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT -> {
                val shouldNotify = synchronized(lock) {
                    val had = hasFocus
                    hasFocus = false
                    had
                }
                if (shouldNotify) {
                    runCatching { onFocusLost() }
                }
            }
        }
    }

    fun ensureFocusForPlayback(communication: Boolean): Boolean {
        synchronized(lock) {
            if (hasFocus) return true
            val usage = if (communication) {
                AudioAttributes.USAGE_VOICE_COMMUNICATION
            } else {
                AudioAttributes.USAGE_ASSISTANT
            }
            val granted = runCatching {
                backend.requestTransientDuck(
                    usage = usage,
                    contentType = AudioAttributes.CONTENT_TYPE_SPEECH,
                    onFocusChange = focusListener,
                )
            }.getOrDefault(false)
            hasFocus = granted
            return granted
        }
    }

    fun abandonFocus() {
        synchronized(lock) {
            if (!hasFocus) return
            hasFocus = false
            runCatching { backend.abandon() }
        }
    }

    class AndroidFocusBackend(private val audioManager: AudioManager?) : FocusBackend {
        private var activeRequest: AudioFocusRequest? = null

        override fun requestTransientDuck(
            usage: Int,
            contentType: Int,
            onFocusChange: AudioManager.OnAudioFocusChangeListener,
        ): Boolean {
            val am = audioManager ?: return false
            val attrs = AudioAttributes.Builder()
                .setUsage(usage)
                .setContentType(contentType)
                .build()
            val req = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
                .setAudioAttributes(attrs)
                .setAcceptsDelayedFocusGain(false)
                .setWillPauseWhenDucked(false)
                .setOnAudioFocusChangeListener(onFocusChange)
                .build()
            val res = am.requestAudioFocus(req)
            if (res == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
                activeRequest = req
                return true
            }
            return false
        }

        override fun abandon() {
            val am = audioManager ?: return
            val req = activeRequest ?: return
            activeRequest = null
            am.abandonAudioFocusRequest(req)
        }
    }
}
