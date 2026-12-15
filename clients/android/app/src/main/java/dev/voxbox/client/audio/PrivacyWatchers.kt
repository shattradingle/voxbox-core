package dev.voxbox.client.audio

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.Looper
import android.telephony.PhoneStateListener
import android.telephony.TelephonyManager
import androidx.core.content.ContextCompat

/**
 * Non-audio privacy interrupts that must flush private reply playback immediately:
 * - screen lock / screen off mid-reply
 * - incoming or active phone call (call audio could leak into a speaker)
 *
 * Route changes and audio-focus losses are handled inside AudioEngine/AudioRoute. These watchers
 * only report the reason; the service decides whether a reply was in flight and marks it unread.
 */
class PrivacyWatchers(
    private val context: Context,
    private val onCallActive: (Boolean) -> Unit = {},
    private val onInterrupt: (reason: String) -> Unit,
) {
    private var receiver: BroadcastReceiver? = null
    private var phoneListener: PhoneStateListener? = null
    private var telephony: TelephonyManager? = null

    fun start() {
        if (receiver != null) return
        val appCtx = context.applicationContext ?: context

        val r = object : BroadcastReceiver() {
            override fun onReceive(ctx: Context?, intent: Intent?) {
                when (intent?.action) {
                    Intent.ACTION_SCREEN_OFF -> onInterrupt("screen locked")
                    AudioRoute.ACTION_PRIVATE_REPLY_INTERRUPT -> onInterrupt("private reply interrupt")
                }
            }
        }
        runCatching {
            val filter = IntentFilter().apply {
                addAction(Intent.ACTION_SCREEN_OFF)
                addAction(AudioRoute.ACTION_PRIVATE_REPLY_INTERRUPT)
            }
            ContextCompat.registerReceiver(
                appCtx,
                r,
                filter,
                ContextCompat.RECEIVER_NOT_EXPORTED,
            )
            receiver = r
        }

        runCatching {
            val tm = appCtx.getSystemService(Context.TELEPHONY_SERVICE) as? TelephonyManager ?: return@runCatching
            @Suppress("DEPRECATION")
            val listener = object : PhoneStateListener() {
                override fun onCallStateChanged(state: Int, phoneNumber: String?) {
                    handleCallState(state)
                }
            }
            @Suppress("DEPRECATION")
            tm.listen(listener, PhoneStateListener.LISTEN_CALL_STATE)
            telephony = tm
            phoneListener = listener
            val initialActive = runCatching {
                @Suppress("DEPRECATION")
                val state = tm.callState
                state == TelephonyManager.CALL_STATE_RINGING ||
                    state == TelephonyManager.CALL_STATE_OFFHOOK
            }.getOrNull()
            if (initialActive != null) onCallActive(initialActive)
        }
    }

    internal fun handleCallState(state: Int) {
        val active = state == TelephonyManager.CALL_STATE_RINGING ||
            state == TelephonyManager.CALL_STATE_OFFHOOK
        onCallActive(active)
        if (active) onInterrupt("incoming call")
    }

    fun stop() {
        receiver?.let { r -> runCatching { (context.applicationContext ?: context).unregisterReceiver(r) } }
        receiver = null
        val tm = telephony
        val listener = phoneListener
        if (tm != null && listener != null) {
            runCatching {
                @Suppress("DEPRECATION")
                tm.listen(listener, PhoneStateListener.LISTEN_NONE)
            }
        }
        telephony = null
        phoneListener = null
    }
}
