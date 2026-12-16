package dev.voxbox.client.audio

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Handler
import android.os.Looper
import androidx.core.content.ContextCompat

/**
 * Audio output route detection and headset communication device selector.
 */
object AudioRoute {
    const val HEADPHONES = "headphones"
    const val SPEAKER = "speaker"

    /** Broadcast action the service can send itself to drop private playback (screen lock/call/tests). */
    const val ACTION_PRIVATE_REPLY_INTERRUPT = "dev.voxbox.client.action.PRIVATE_REPLY_INTERRUPT"

    private const val TYPE_BLE_HEADSET = 26
    private const val TYPE_BLE_SPEAKER = 27
    private const val TYPE_BLE_BROADCAST = 30

    class Watcher(
        private val appCtx: Context,
        private val audioManager: AudioManager,
        private val callback: AudioDeviceCallback,
        private val noisyReceiver: BroadcastReceiver?,
    ) {
        fun stop() {
            runCatching { audioManager.unregisterAudioDeviceCallback(callback) }
            noisyReceiver?.let { r -> runCatching { appCtx.unregisterReceiver(r) } }
        }
    }

    private fun audioManager(context: Context): AudioManager? {
        val appCtx = context.applicationContext ?: context
        return appCtx.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
    }

    fun isEarType(type: Int): Boolean = when (type) {
        AudioDeviceInfo.TYPE_BLUETOOTH_A2DP,
        AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
        AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
        AudioDeviceInfo.TYPE_WIRED_HEADSET,
        AudioDeviceInfo.TYPE_USB_HEADSET,
        AudioDeviceInfo.TYPE_USB_DEVICE,
        AudioDeviceInfo.TYPE_HEARING_AID,
        TYPE_BLE_HEADSET -> true
        TYPE_BLE_SPEAKER,
        TYPE_BLE_BROADCAST -> false
        else -> false
    }

    private fun isKnownSpeakerType(type: Int): Boolean = when (type) {
        AudioDeviceInfo.TYPE_BUILTIN_SPEAKER,
        AudioDeviceInfo.TYPE_BUILTIN_EARPIECE,
        TYPE_BLE_SPEAKER,
        TYPE_BLE_BROADCAST,
        AudioDeviceInfo.TYPE_LINE_ANALOG,
        AudioDeviceInfo.TYPE_LINE_DIGITAL,
        AudioDeviceInfo.TYPE_AUX_LINE,
        AudioDeviceInfo.TYPE_HDMI,
        AudioDeviceInfo.TYPE_HDMI_ARC -> true
        else -> false
    }

    fun current(context: Context): String {
        return runCatching {
            val am = audioManager(context) ?: return SPEAKER
            val outputs = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
            if (outputs.any { isEarType(it.type) }) return HEADPHONES
            val byName = outputs.any { d ->
                if (isKnownSpeakerType(d.type)) return@any false
                val name = d.productName?.toString()?.lowercase().orEmpty()
                name.contains("headphone") || name.contains("earbud") ||
                    name.contains("airpod") || name.contains("buds")
            }
            if (byName) HEADPHONES else SPEAKER
        }.getOrDefault(SPEAKER)
    }

    fun findHeadset(context: Context): AudioDeviceInfo? {
        return runCatching {
            val am = audioManager(context) ?: return null
            var sco: AudioDeviceInfo? = null
            var wired: AudioDeviceInfo? = null
            var usb: AudioDeviceInfo? = null
            for (d in am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)) {
                when (d.type) {
                    TYPE_BLE_HEADSET -> return d
                    AudioDeviceInfo.TYPE_BLUETOOTH_SCO -> if (sco == null) sco = d
                    AudioDeviceInfo.TYPE_WIRED_HEADSET -> if (wired == null) wired = d
                    AudioDeviceInfo.TYPE_USB_HEADSET -> if (usb == null) usb = d
                }
            }
            sco ?: wired ?: usb
        }.getOrNull()
    }

    fun findPlaybackHeadphone(context: Context): AudioDeviceInfo? {
        return runCatching {
            val am = audioManager(context) ?: return null
            val outputs = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
            outputs.firstOrNull { it.type == TYPE_BLE_HEADSET }
                ?: outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP }
                ?: outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO }
                ?: outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET }
                ?: outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES }
                ?: outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_USB_HEADSET }
                ?: outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_HEARING_AID }
                ?: outputs.firstOrNull { isEarType(it.type) }
        }.getOrNull()
    }

    fun hasBluetoothOutput(context: Context): Boolean {
        return runCatching {
            val am = audioManager(context) ?: return false
            am.getDevices(AudioManager.GET_DEVICES_OUTPUTS).any { d ->
                d.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP ||
                    d.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                    d.type == TYPE_BLE_HEADSET
            }
        }.getOrDefault(false)
    }

    fun watch(context: Context, onRouteChanged: (String) -> Unit): Watcher? {
        return runCatching {
            val appCtx = context.applicationContext ?: context
            val am = audioManager(appCtx) ?: return null
            val handler = Handler(Looper.getMainLooper())
            val cb = object : AudioDeviceCallback() {
                override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>?) = fire()
                override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>?) = fire()
                private fun fire() {
                    handler.post { runCatching { onRouteChanged(current(appCtx)) } }
                }
            }
            am.registerAudioDeviceCallback(cb, handler)

            val noisy = object : BroadcastReceiver() {
                override fun onReceive(ctx: Context?, intent: Intent?) {
                    if (intent?.action == AudioManager.ACTION_AUDIO_BECOMING_NOISY) {
                        // Becoming noisy means headphones disconnected -> report speaker immediately.
                        runCatching { onRouteChanged(SPEAKER) }
                    }
                }
            }
            val registeredNoisy = runCatching {
                ContextCompat.registerReceiver(
                    appCtx,
                    noisy,
                    IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY),
                    ContextCompat.RECEIVER_NOT_EXPORTED,
                )
                noisy
            }.getOrNull()

            Watcher(appCtx, am, cb, registeredNoisy)
        }.getOrNull()
    }
}
