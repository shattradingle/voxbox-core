package dev.voxbox.client.audio

import android.content.Context
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Handler
import android.os.Looper

/**
 * Audio output route detection and headset communication device selector.
 */
object AudioRoute {
    const val HEADPHONES = "headphones"
    const val SPEAKER = "speaker"

    private const val TYPE_BLE_HEADSET = 26
    private const val TYPE_BLE_SPEAKER = 27

    class Watcher(
        private val audioManager: AudioManager,
        private val callback: AudioDeviceCallback,
    ) {
        fun stop() {
            runCatching { audioManager.unregisterAudioDeviceCallback(callback) }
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
        TYPE_BLE_SPEAKER -> false
        else -> false
    }

    fun current(context: Context): String {
        return runCatching {
            val am = audioManager(context) ?: return SPEAKER
            val outputs = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
            if (outputs.any { isEarType(it.type) }) return HEADPHONES
            val byName = outputs.any { d ->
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
            val am = audioManager(context) ?: return null
            val handler = Handler(Looper.getMainLooper())
            val cb = object : AudioDeviceCallback() {
                override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>?) = fire()
                override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>?) = fire()
                private fun fire() {
                    handler.post { runCatching { onRouteChanged(current(context)) } }
                }
            }
            am.registerAudioDeviceCallback(cb, handler)
            Watcher(am, cb)
        }.getOrNull()
    }
}
