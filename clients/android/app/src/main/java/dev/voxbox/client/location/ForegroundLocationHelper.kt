package dev.voxbox.client.location

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Build
import android.os.Bundle
import android.os.CancellationSignal
import android.os.Handler
import android.os.Looper
import androidx.core.content.ContextCompat
import java.util.concurrent.atomic.AtomicBoolean

data class LocationFix(
    val lat: Double,
    val lon: Double,
    val accuracyM: Double,
    val tsMs: Long,
)

interface OnDemandLocationProvider {
    interface Cancellable {
        fun cancel()
    }

    fun hasPermission(): Boolean
    fun fetchOnce(timeoutMs: Long = DEFAULT_TIMEOUT_MS, onResult: (LocationFix?) -> Unit): Cancellable

    companion object {
        const val DEFAULT_TIMEOUT_MS: Long = 6000L
    }
}

/**
 * Single-shot foreground location helper with explicit permission check and NO continuous tracking.
 */
class AndroidOnDemandLocationProvider(
    context: Context,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) : OnDemandLocationProvider {

    private val appCtx: Context = context.applicationContext ?: context
    private val mainHandler = Handler(Looper.getMainLooper())

    override fun hasPermission(): Boolean = hasFinePermission() || hasCoarsePermission()

    private fun hasFinePermission(): Boolean =
        ContextCompat.checkSelfPermission(appCtx, Manifest.permission.ACCESS_FINE_LOCATION) ==
            PackageManager.PERMISSION_GRANTED

    private fun hasCoarsePermission(): Boolean =
        ContextCompat.checkSelfPermission(appCtx, Manifest.permission.ACCESS_COARSE_LOCATION) ==
            PackageManager.PERMISSION_GRANTED

    @SuppressLint("MissingPermission")
    override fun fetchOnce(
        timeoutMs: Long,
        onResult: (LocationFix?) -> Unit,
    ): OnDemandLocationProvider.Cancellable {
        if (!hasPermission()) {
            onResult(null)
            return NoopCancellable
        }
        val lm = appCtx.getSystemService(Context.LOCATION_SERVICE) as? LocationManager
        if (lm == null) {
            onResult(null)
            return NoopCancellable
        }

        val candidates = candidateProviders(lm)
        if (candidates.isEmpty()) {
            onResult(recentLastKnown(lm))
            return NoopCancellable
        }

        val completed = AtomicBoolean(false)
        val signal = CancellationSignal()
        var legacyListener: LocationListener? = null

        fun finish(fix: LocationFix?) {
            if (!completed.compareAndSet(false, true)) return
            runCatching { signal.cancel() }
            legacyListener?.let { l -> runCatching { lm.removeUpdates(l) } }
            onResult(fix)
        }

        val timeoutRunnable = Runnable {
            finish(recentLastKnown(lm))
        }
        mainHandler.postDelayed(timeoutRunnable, timeoutMs.coerceAtLeast(500L))

        val provider = candidates.first()
        if (Build.VERSION.SDK_INT >= 30) {
            runCatching {
                lm.getCurrentLocation(provider, signal, appCtx.mainExecutor) { loc ->
                    mainHandler.removeCallbacks(timeoutRunnable)
                    finish(loc?.toFix() ?: recentLastKnown(lm))
                }
            }.onFailure {
                mainHandler.removeCallbacks(timeoutRunnable)
                finish(recentLastKnown(lm))
            }
        } else {
            val listener = object : LocationListener {
                override fun onLocationChanged(location: Location) {
                    mainHandler.removeCallbacks(timeoutRunnable)
                    finish(location.toFix())
                }

                @Deprecated("Deprecated in Java")
                override fun onStatusChanged(provider: String?, status: Int, extras: Bundle?) = Unit
                override fun onProviderEnabled(provider: String) = Unit
                override fun onProviderDisabled(provider: String) = Unit
            }
            legacyListener = listener
            runCatching {
                @Suppress("DEPRECATION")
                lm.requestSingleUpdate(provider, listener, Looper.getMainLooper())
            }.onFailure {
                mainHandler.removeCallbacks(timeoutRunnable)
                finish(recentLastKnown(lm))
            }
        }

        return object : OnDemandLocationProvider.Cancellable {
            override fun cancel() {
                if (completed.compareAndSet(false, true)) {
                    mainHandler.removeCallbacks(timeoutRunnable)
                    runCatching { signal.cancel() }
                    legacyListener?.let { l -> runCatching { lm.removeUpdates(l) } }
                }
            }
        }
    }

    private fun candidateProviders(lm: LocationManager): List<String> {
        val ordered = mutableListOf<String>()
        if (hasFinePermission()) {
            if (Build.VERSION.SDK_INT >= 31) ordered.add(LocationManager.FUSED_PROVIDER)
            ordered.add(LocationManager.GPS_PROVIDER)
            ordered.add(LocationManager.NETWORK_PROVIDER)
        } else if (hasCoarsePermission()) {
            ordered.add(LocationManager.NETWORK_PROVIDER)
            ordered.add(LocationManager.PASSIVE_PROVIDER)
        }
        return ordered.filter { p -> runCatching { lm.isProviderEnabled(p) }.getOrDefault(false) }
    }

    @SuppressLint("MissingPermission")
    private fun recentLastKnown(lm: LocationManager): LocationFix? {
        val now = clockMs()
        val providers = if (hasFinePermission()) {
            listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER)
        } else {
            listOf(LocationManager.NETWORK_PROVIDER, LocationManager.PASSIVE_PROVIDER)
        }
        var best: Location? = null
        for (p in providers) {
            val loc = runCatching { lm.getLastKnownLocation(p) }.getOrNull() ?: continue
            val ageMs = now - loc.time
            if (ageMs in 0L..MAX_LAST_KNOWN_AGE_MS) {
                if (best == null || loc.time > best.time) {
                    best = loc
                }
            }
        }
        return best?.toFix()
    }

    private fun Location.toFix(): LocationFix = LocationFix(
        lat = latitude,
        lon = longitude,
        accuracyM = if (hasAccuracy()) accuracy.toDouble() else 0.0,
        tsMs = if (time > 0L) time else clockMs(),
    )

    private object NoopCancellable : OnDemandLocationProvider.Cancellable {
        override fun cancel() = Unit
    }

    companion object {
        private const val MAX_LAST_KNOWN_AGE_MS: Long = 120_000L
    }
}
