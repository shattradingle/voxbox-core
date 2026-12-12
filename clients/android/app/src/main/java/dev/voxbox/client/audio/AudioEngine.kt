package dev.voxbox.client.audio

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import java.util.ArrayDeque
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Full-duplex 16 kHz mono int16 audio engine:
 * - VOICE_COMMUNICATION AudioRecord with platform AcousticEchoCanceler (AEC / AEC3)
 * - Headset communication routing (BLE / SCO / wired / USB)
 * - Non-blocking AudioTrack playback queue with instant flush on barge-in
 * - Playback drain detector emitting playback_done
 */
class AudioEngine(context: Context) {

    interface MicListener {
        fun onFrame(pcm: ByteArray, length: Int)
        fun onLevel(rms: Double, zcr: Double)
    }

    private val appCtx: Context = context.applicationContext ?: context
    private val audioManager: AudioManager? =
        appCtx.getSystemService(Context.AUDIO_SERVICE) as? AudioManager

    @Volatile private var rec: AudioRecord? = null
    @Volatile private var aec: AcousticEchoCanceler? = null
    @Volatile private var ns: NoiseSuppressor? = null
    @Volatile private var track: AudioTrack? = null
    @Volatile private var trackSampleRate: Int = 0
    @Volatile private var running: Boolean = false
    @Volatile private var playRunning: Boolean = false
    @Volatile private var drainRunning: Boolean = false
    @Volatile private var communication: Boolean = false
    @Volatile private var commDeviceId: Int = -1
    @Volatile private var scoRequestedAt: Long = 0L
    @Volatile private var lastWriteMs: Long = 0L
    @Volatile private var framesWritten: Long = 0L
    @Volatile private var headBase: Long = 0L
    @Volatile private var drainFired: Boolean = true
    @Volatile private var playbackDoneListener: (() -> Unit)? = null

    private var micThread: Thread? = null
    private var playThread: Thread? = null
    private var drainThread: Thread? = null

    private val playLock = Object()
    private val playQueue = ArrayDeque<ByteArray>()

    val isAecEnabled: Boolean
        get() = runCatching { aec?.enabled == true }.getOrDefault(false)

    val isCommunicationMode: Boolean
        get() = communication

    fun setPlaybackDoneListener(listener: (() -> Unit)?) {
        playbackDoneListener = listener
    }

    @SuppressLint("MissingPermission")
    fun startMic(listener: MicListener) {
        val headset = AudioRoute.findHeadset(appCtx)
        enterCommunication(headset)

        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        val bufSize = max(minBuf, FRAME_SAMPLES * 2 * 32)
        val record = try {
            AudioRecord(
                MediaRecorder.AudioSource.VOICE_COMMUNICATION,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufSize
            ).also { r ->
                check(r.state == AudioRecord.STATE_INITIALIZED) { "AudioRecord init failed" }
                attachAudioEffects(r.audioSessionId)
                r.startRecording()
            }
        } catch (e: RuntimeException) {
            releaseAudioEffects()
            exitCommunication()
            throw e
        }
        rec = record
        running = true

        micThread = Thread({
            val buf = ByteArray(FRAME_SAMPLES * 2)
            while (running) {
                val n = runCatching { record.read(buf, 0, buf.size) }.getOrDefault(-1)
                if (n <= 0) continue
                listener.onFrame(buf, n)
                val (rms, zcr) = computeRmsAndZcr(buf, n)
                listener.onLevel(rms, zcr)
            }
        }, "voxbox-mic").apply { start() }

        startPlayThread()
        startDrainThread()
    }

    private fun attachAudioEffects(audioSessionId: Int) {
        releaseAudioEffects()
        runCatching {
            if (AcousticEchoCanceler.isAvailable()) {
                aec = AcousticEchoCanceler.create(audioSessionId)?.apply { enabled = true }
            }
        }
        runCatching {
            if (NoiseSuppressor.isAvailable()) {
                ns = NoiseSuppressor.create(audioSessionId)?.apply { enabled = true }
            }
        }
    }

    private fun releaseAudioEffects() {
        runCatching { aec?.release() }
        aec = null
        runCatching { ns?.release() }
        ns = null
    }

    fun stopMic() {
        running = false
        micThread?.let { t ->
            micThread = null
            runCatching { t.join(500) }
        }
        releaseAudioEffects()
        rec?.let { r ->
            rec = null
            runCatching { r.stop() }
            runCatching { r.release() }
        }
        exitCommunication()
    }

    private fun enterCommunication(headset: AudioDeviceInfo?) {
        val am = audioManager ?: return
        if (communication) return
        var ok = false
        try {
            if (headset != null) {
                am.mode = AudioManager.MODE_IN_COMMUNICATION
                ok = when {
                    Build.VERSION.SDK_INT >= 31 -> am.setCommunicationDevice(headset)
                    headset.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO -> {
                        startSco(am)
                        true
                    }
                    else -> true
                }
            }
            if (!ok && AudioRoute.hasBluetoothOutput(appCtx)) {
                am.mode = AudioManager.MODE_IN_COMMUNICATION
                startSco(am)
                ok = true
            }
            if (!ok) {
                am.mode = AudioManager.MODE_NORMAL
                return
            }
            communication = true
            commDeviceId = headset?.id ?: -1
        } catch (_: Throwable) {
            runCatching { am.mode = AudioManager.MODE_NORMAL }
            communication = false
            commDeviceId = -1
            scoRequestedAt = 0L
        }
    }

    @Suppress("DEPRECATION")
    private fun startSco(am: AudioManager) {
        scoRequestedAt = System.currentTimeMillis()
        am.startBluetoothSco()
        am.isBluetoothScoOn = true
    }

    @Suppress("DEPRECATION")
    private fun scoBusy(am: AudioManager): Boolean {
        val req = scoRequestedAt
        if (req > 0L && System.currentTimeMillis() - req < 3000L) return true
        return runCatching { am.isBluetoothScoOn }.getOrDefault(req > 0L)
    }

    fun refreshCommunication() {
        val am = audioManager ?: return
        val hs = AudioRoute.findHeadset(appCtx)
        val id = hs?.id ?: -1
        if (!communication && hs == null) return
        if (hs == null) {
            if (communication && commDeviceId == -1 && scoBusy(am)) return
            exitCommunication()
            return
        }
        if (communication && id == commDeviceId) return
        if (communication && commDeviceId == -1 && scoBusy(am)) {
            commDeviceId = id
            return
        }
        if (scoBusy(am)) return
        exitCommunication()
        enterCommunication(hs)
    }

    @Suppress("DEPRECATION")
    private fun exitCommunication() {
        val am = audioManager
        if (am != null) {
            runCatching {
                if (Build.VERSION.SDK_INT >= 31) am.clearCommunicationDevice()
                am.stopBluetoothSco()
                am.isBluetoothScoOn = false
                am.mode = AudioManager.MODE_NORMAL
            }
        }
        communication = false
        commDeviceId = -1
        scoRequestedAt = 0L
    }

    fun startPlayback(sampleRate: Int = SAMPLE_RATE) {
        val current = track
        if (current != null && trackSampleRate == sampleRate) {
            var wasIdle = framesWritten <= 0L || drainFired
            runCatching {
                if (current.playState != AudioTrack.PLAYSTATE_PLAYING) {
                    current.play()
                    wasIdle = true
                }
            }
            if (wasIdle) {
                framesWritten = 0L
                headBase = runCatching {
                    current.playbackHeadPosition.toLong() and 0xFFFFFFFFL
                }.getOrDefault(0L)
            }
            lastWriteMs = System.currentTimeMillis()
            drainFired = false
            return
        }
        releasePlayer()
        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        val attrs = AudioAttributes.Builder()
            .setUsage(
                if (communication) AudioAttributes.USAGE_VOICE_COMMUNICATION
                else AudioAttributes.USAGE_MEDIA
            )
            .setContentType(
                if (communication) AudioAttributes.CONTENT_TYPE_SPEECH
                else AudioAttributes.CONTENT_TYPE_MUSIC
            )
            .build()
        val fmt = AudioFormat.Builder()
            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setSampleRate(sampleRate)
            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
            .build()
        runCatching {
            val built = AudioTrack.Builder()
                .setAudioAttributes(attrs)
                .setAudioFormat(fmt)
                .setBufferSizeInBytes(max(minBuf, sampleRate))
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()
            track = built
            trackSampleRate = sampleRate
            framesWritten = 0L
            headBase = 0L
            lastWriteMs = System.currentTimeMillis()
            drainFired = false
            built.play()
        }.onFailure {
            track = null
            trackSampleRate = 0
        }
    }

    fun writePlayback(pcm: ByteArray, length: Int = pcm.size, sampleRate: Int = SAMPLE_RATE) {
        if (length <= 0) return
        if (track == null || trackSampleRate != sampleRate) {
            startPlayback(sampleRate)
        }
        val n = length.coerceAtMost(pcm.size)
        val copy = pcm.copyOf(n)
        synchronized(playLock) {
            lastWriteMs = System.currentTimeMillis()
            framesWritten += n / 2
            drainFired = false
            playQueue.addLast(copy)
            playLock.notifyAll()
        }
    }

    /** Instant AudioTrack barge-in flush: clears queue, pauses, flushes hardware buffer, stops. */
    fun flushPlayback() {
        drainFired = true
        synchronized(playLock) {
            playQueue.clear()
            playLock.notifyAll()
        }
        track?.let { t ->
            runCatching {
                t.pause()
                t.flush()
                t.stop()
            }
        }
        framesWritten = 0L
        headBase = 0L
        lastWriteMs = 0L
    }

    fun isActivelyPlaying(): Boolean {
        val t = track ?: return false
        if (drainFired) return false
        synchronized(playLock) {
            if (playQueue.isNotEmpty()) return true
        }
        val playing = runCatching { t.playState == AudioTrack.PLAYSTATE_PLAYING }.getOrDefault(false)
        if (!playing || framesWritten <= 0L) return false
        if (System.currentTimeMillis() - lastWriteMs < 250L) return true
        val head = runCatching { t.playbackHeadPosition.toLong() and 0xFFFFFFFFL }.getOrDefault(0L)
        return (head - headBase) < framesWritten
    }

    fun queuedChunksCount(): Int = synchronized(playLock) { playQueue.size }

    private fun startPlayThread() {
        if (playRunning) return
        playRunning = true
        playThread = Thread({
            while (playRunning) {
                val chunk: ByteArray? = synchronized(playLock) {
                    while (playRunning && playQueue.isEmpty()) {
                        runCatching { playLock.wait(200) }
                    }
                    if (playRunning) playQueue.pollFirst() else null
                }
                if (chunk == null) continue
                val t = track ?: continue
                if (drainFired) continue
                runCatching {
                    if (t.playState != AudioTrack.PLAYSTATE_PLAYING) t.play()
                    lastWriteMs = System.currentTimeMillis()
                    t.write(chunk, 0, chunk.size)
                }
            }
        }, "voxbox-playback").apply { start() }
    }

    private fun startDrainThread() {
        if (drainRunning) return
        drainRunning = true
        drainThread = Thread({
            var lastHead = -1L
            while (drainRunning) {
                try {
                    Thread.sleep(20)
                } catch (_: InterruptedException) {
                    break
                }
                val t = track
                val queueEmpty = synchronized(playLock) { playQueue.isEmpty() }
                if (t == null || framesWritten <= 0L || drainFired || !queueEmpty) {
                    lastHead = -1L
                    continue
                }
                val playing = runCatching {
                    t.playState == AudioTrack.PLAYSTATE_PLAYING
                }.getOrDefault(false)
                if (!playing) {
                    lastHead = -1L
                    continue
                }
                val since = System.currentTimeMillis() - lastWriteMs
                if (since < 140L) {
                    lastHead = -1L
                    continue
                }
                val head = runCatching {
                    t.playbackHeadPosition.toLong() and 0xFFFFFFFFL
                }.getOrDefault(-1L)
                if (head < 0L) continue
                val played = head - headBase
                val drained = played >= framesWritten ||
                    (since >= 320L && head == lastHead && played > 0L)
                lastHead = head
                if (!drained) continue

                flushPlayback()
                runCatching { playbackDoneListener?.invoke() }
            }
        }, "voxbox-drain").apply { start() }
    }

    fun releasePlayer() {
        flushPlayback()
        val t = track
        track = null
        trackSampleRate = 0
        if (t != null) {
            runCatching { t.stop() }
            runCatching { t.release() }
        }
    }

    fun release() {
        running = false
        playRunning = false
        drainRunning = false
        synchronized(playLock) {
            playQueue.clear()
            playLock.notifyAll()
        }
        playThread?.let { t ->
            playThread = null
            runCatching { t.join(500) }
        }
        drainThread?.let { t ->
            drainThread = null
            runCatching { t.join(500) }
        }
        stopMic()
        releasePlayer()
    }

    companion object {
        const val SAMPLE_RATE: Int = 16000
        const val FRAME_SAMPLES: Int = 320 // 20 ms at 16 kHz

        fun computeRmsAndZcr(pcm: ByteArray, length: Int = pcm.size): Pair<Double, Double> {
            val samples = length / 2
            if (samples <= 0) return 0.0 to 0.0
            var sumSq = 0.0
            var crossings = 0
            var prev = 0
            var i = 0
            while (i + 1 < length) {
                val s = ((pcm[i].toInt() and 0xFF) or (pcm[i + 1].toInt() shl 8)).toShort().toInt()
                val v = s / 32768.0
                sumSq += v * v
                if (i > 0 && (s >= 0) != (prev >= 0)) crossings += 1
                prev = s
                i += 2
            }
            return sqrt(sumSq / samples) to (crossings.toDouble() / samples)
        }
    }
}
