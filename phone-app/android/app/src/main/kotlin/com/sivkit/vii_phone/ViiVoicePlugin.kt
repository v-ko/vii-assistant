package com.sivkit.vii_phone

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.media.MediaPlayer
import android.media.VolumeProvider
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.net.ConnectivityManager
import android.net.LinkProperties
import android.net.Network
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.os.VibrationAttributes
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Base64
import android.util.Log
import android.view.KeyEvent
import androidx.core.content.ContextCompat
import com.sivkit.webview.SivkitCall
import com.sivkit.webview.SivkitHost
import com.sivkit.webview.SivkitPlugin
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Native Android voice & call ergonomics for the Vii phone control plane:
 * on-device SpeechRecognizer (STT), TextToSpeech with utterance tracking (TTS),
 * audio output routing, proximity screen-off, and foreground service for background survival.
 */
class ViiVoicePlugin : SivkitPlugin {
    override val name: String = "ViiVoice"

    private val mainHandler = Handler(Looper.getMainLooper())
    @Volatile
    private var host: SivkitHost? = null
    @Volatile
    private var destroyed = false
    private var activityStarted = false
    private var wasStopped = false

    private var proximity: PowerManager.WakeLock? = null
    private var audio: AudioManager? = null
    private var connectivity: ConnectivityManager? = null
    private var voice: TextToSpeech? = null
    @Volatile
    private var voiceReady = false

    private var inSession = false
    private var sessionTitle = ""
    private var holdCpuWakeLock = false

    private var networkInitialized = false
    private var activeNetworkHandle: Long? = null
    private var activeLinkKey: String? = null
    private val emitNetworkChangedRunnable = Runnable {
        if (!destroyed) host?.emit(name, "networkChanged", emptyMap())
    }
    private val networkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) {
            mainHandler.post {
                if (destroyed) return@post
                if (networkInitialized && activeNetworkHandle != network.networkHandle) {
                    activeNetworkHandle = network.networkHandle
                    activeLinkKey = null
                    scheduleNetworkChanged()
                }
            }
        }

        override fun onLinkPropertiesChanged(network: Network, linkProperties: LinkProperties) {
            val addrs = linkProperties.linkAddresses
                .mapNotNull { it.address?.hostAddress }
                .sorted()
                .joinToString(",")
            val key = "${network.networkHandle}:${linkProperties.interfaceName.orEmpty()}:$addrs"
            mainHandler.post {
                if (destroyed) return@post
                if (!networkInitialized) {
                    networkInitialized = true
                    activeNetworkHandle = network.networkHandle
                    activeLinkKey = key
                    return@post
                }
                if (key != activeLinkKey) {
                    activeNetworkHandle = network.networkHandle
                    activeLinkKey = key
                    scheduleNetworkChanged()
                }
            }
        }

        override fun onLost(network: Network) {
            mainHandler.post {
                if (destroyed) return@post
                if (activeNetworkHandle == network.networkHandle) {
                    activeNetworkHandle = null
                    activeLinkKey = null
                }
            }
        }
    }

    private var recognizer: SpeechRecognizer? = null
    private var wantListening = false
    private var lastPartial = ""
    private var consecutiveErrors = 0

    private val mutedStreams = BooleanArray(BEEP_STREAMS.size)
    private val unmuteBeepRunnable = Runnable { unmuteBeepNow() }
    private val restartRecognizer = Runnable { startRecognizerAttempt() }

    private var dictationFocusRequest: AudioFocusRequest? = null
    private val focusListener = AudioManager.OnAudioFocusChangeListener { }
    private var currentMusicMode = "duck"

    // Native WAV reply playback (avoids WebView HTMLAudioElement grabbing permanent AUDIOFOCUS_GAIN,
    // and pre-decodes/chains queued chunks natively so chunk boundaries stay gapless while screen-locked).
    private data class PreparedWav(
        val id: String,
        val player: MediaPlayer,
        val tempFile: File,
        val prepMs: Long,
        var chained: Boolean = false,
    )

    private val wavIoExecutor = Executors.newSingleThreadExecutor()
    private val cueExecutor = Executors.newSingleThreadExecutor()
    private var replyPlayer: MediaPlayer? = null
    private var replyPlaybackId: String? = null
    private var replyTempFile: File? = null
    private val replyPreparedQueue = ArrayDeque<PreparedWav>()
    private var replyPendingPrepCount: Int = 0
    private var replyPlaybackRate: Float = 1.0f
    private var playWavGeneration: Int = 0
    private var wavExpectingMore: Boolean = false
    private var lastWavEndedElapsedMs: Long = 0L
    private var playbackFocusRequest: AudioFocusRequest? = null
    private var playbackFocusMode: String? = null
    private val playbackFocusListener = AudioManager.OnAudioFocusChangeListener { }
    private val abandonPlaybackFocusRunnable = Runnable { abandonPlaybackFocusInternal() }

    // Hardware volume-key interception (Activity dispatchKeyEvent while screen-on,
    // MediaSession + VolumeProvider while screen-off/locked during an active voice session).
    @Volatile
    private var volumeKeysEnabled = false
    private var volumeMediaSession: MediaSession? = null
    private val reassertVolumeMediaSessionRunnable = Runnable { reassertVolumeMediaSessionNow() }
    private val volumeKeyDetector = VolumeKeyDetector(
        clockMs = { SystemClock.uptimeMillis() },
        schedule = { delayMs, action ->
            val r = Runnable { action() }
            mainHandler.postDelayed(r, delayMs)
            VolumeKeyDetector.Cancelable { mainHandler.removeCallbacks(r) }
        },
        callbacks = object : VolumeKeyDetector.Callbacks {
            override fun onShortTap(direction: Int, source: String) {
                if (!isVolumeControlActive()) return
                val key = if (direction > 0) "up" else "down"
                host?.emit(name, "volumeKey", mapOf("key" to key, "source" to source))
            }

            override fun onAdjustVolume(direction: Int) {
                if (!isVolumeControlActive()) return
                adjustMusicStreamVolume(direction)
            }
        },
    )

    private val devicesCallback = object : AudioDeviceCallback() {
        override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>) {
            audioDevicesChanged()
        }

        override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>) {
            audioDevicesChanged()
        }
    }

    private var deviceListener: AudioManager.OnCommunicationDeviceChangedListener? = null

    override fun onAttach(host: SivkitHost) {
        this.host = host
        val ctx = host.context
        sweepStaleReplyFiles(ctx)

        val power = ctx.getSystemService(Context.POWER_SERVICE) as? PowerManager
        if (power != null && power.isWakeLockLevelSupported(PowerManager.PROXIMITY_SCREEN_OFF_WAKE_LOCK)) {
            proximity = power.newWakeLock(PowerManager.PROXIMITY_SCREEN_OFF_WAKE_LOCK, "vii:session")
        }

        val am = ctx.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
        audio = am
        if (am != null) {
            am.registerAudioDeviceCallback(devicesCallback, mainHandler)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val listener = AudioManager.OnCommunicationDeviceChangedListener { audioDevicesChanged() }
                deviceListener = listener
                am.addOnCommunicationDeviceChangedListener(ctx.mainExecutor, listener)
            }
        }

        val cm = ctx.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
        if (cm != null) {
            try {
                // If launched offline, mark initialized immediately so the first network coming up emits networkChanged.
                networkInitialized = cm.activeNetwork == null
                cm.registerDefaultNetworkCallback(networkCallback)
                connectivity = cm
            } catch (e: Exception) {
                Log.w(TAG, "Failed to register network callback: ${e.message}", e)
            }
        }

        val tts = TextToSpeech(ctx) { status ->
            if (destroyed) {
                voice?.shutdown()
                voice = null
                voiceReady = false
                return@TextToSpeech
            }
            voiceReady = status == TextToSpeech.SUCCESS
        }
        tts.setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build(),
        )
        tts.setOnUtteranceProgressListener(
            object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String) {
                    emitId("ttsStart", utteranceId)
                }

                override fun onDone(utteranceId: String) {
                    emitId("ttsDone", utteranceId)
                }

                @Suppress("OVERRIDE_DEPRECATION")
                override fun onError(utteranceId: String) {
                    emitId("ttsError", utteranceId)
                }

                override fun onError(utteranceId: String, errorCode: Int) {
                    emitId("ttsError", utteranceId)
                }
            },
        )
        voice = tts
    }

    override fun handle(call: SivkitCall) {
        if (destroyed) {
            call.reject("voice plugin destroyed")
            return
        }
        when (call.method) {
            "startListening" -> startListening(call)
            "stopListening" -> stopListening(call)
            "cancelListening" -> cancelListening(call)
            "speak" -> speak(call)
            "stopSpeaking" -> stopSpeaking(call)
            "playWav" -> playWav(call)
            "enqueueWav" -> enqueueWav(call)
            "setWavStreamExpectingMore" -> setWavStreamExpectingMore(call)
            "setWavPlaybackRate" -> setWavPlaybackRate(call)
            "stopWav" -> stopWav(call)
            "playCue" -> playCue(call)
            "setVolumeKeysEnabled" -> setVolumeKeysEnabled(call)
            "adjustMediaVolume" -> adjustMediaVolume(call)
            "acquireDictationFocus" -> acquireDictationFocus(call)
            "releaseDictationFocus" -> releaseDictationFocus(call)
            "audioDevices" -> audioDevices(call)
            "setAudioDevice" -> setAudioDevice(call)
            "setInSession" -> setInSession(call)
            else -> call.reject("Unknown ViiVoice method: ${call.method}")
        }
    }

    override fun onStart() {
        activityStarted = true
        volumeKeyDetector.cancelMediaPress()
        holdProximity(inSession)
        if (inSession) {
            startSessionService(sessionTitle, holdCpuWakeLock)
        }
        if (wasStopped) {
            wasStopped = false
            if (!destroyed) host?.emit(name, "appResumed", emptyMap())
        }
    }

    override fun onStop() {
        activityStarted = false
        wasStopped = true
        holdProximity(false)
        volumeKeyDetector.cancelActivityPress()
        if (isVolumeControlActive()) {
            scheduleReassertVolumeMediaSession(REASSERT_ON_BACKGROUND_MS)
        }
    }

    override fun onDestroy() {
        destroyed = true
        activityStarted = false
        wantListening = false
        mainHandler.removeCallbacks(restartRecognizer)
        mainHandler.removeCallbacks(unmuteBeepRunnable)
        mainHandler.removeCallbacks(emitNetworkChangedRunnable)
        mainHandler.removeCallbacks(abandonPlaybackFocusRunnable)
        mainHandler.removeCallbacks(reassertVolumeMediaSessionRunnable)
        volumeKeyDetector.reset()
        releaseVolumeMediaSession()
        stopWavInternal(abandonFocusImmediately = true)
        wavIoExecutor.shutdownNow()
        cueExecutor.shutdownNow()
        host?.context?.let { sweepStaleReplyFiles(it) }
        connectivity?.let { cm ->
            try {
                cm.unregisterNetworkCallback(networkCallback)
            } catch (_: Exception) {}
        }
        connectivity = null
        destroyRecognizer()
        unmuteBeepNow()
        abandonDictationFocusInternal()
        voiceReady = false
        voice?.shutdown()
        voice = null
        holdProximity(false)
        host?.setRendererKeepAlive(false)
        host?.context?.let { ctx ->
            ctx.stopService(Intent(ctx, ViiSessionService::class.java))
        }
        audio?.let { am ->
            am.unregisterAudioDeviceCallback(devicesCallback)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                deviceListener?.let { am.removeOnCommunicationDeviceChangedListener(it) }
                deviceListener = null
            }
        }
        host = null
    }

    private fun scheduleNetworkChanged() {
        mainHandler.removeCallbacks(emitNetworkChangedRunnable)
        mainHandler.postDelayed(emitNetworkChangedRunnable, NETWORK_CHANGE_DEBOUNCE_MS)
    }

    private fun emitId(event: String, id: String) {
        if (destroyed) return
        host?.emit(name, event, mapOf("id" to id))
    }

    private fun emitSttState(listening: Boolean, error: String?) {
        if (destroyed) return
        val payload = linkedMapOf<String, Any?>("listening" to listening)
        if (error != null) payload["error"] = error
        host?.emit(name, "sttState", payload)
    }

    private fun audioDevicesChanged() {
        if (destroyed) return
        host?.emit(name, "audioDevicesChanged", emptyMap())
    }

    // --- Speech-to-text ------------------------------------------------------

    private fun startListening(call: SivkitCall) {
        val currentHost = host ?: run {
            call.reject("voice plugin not attached")
            return
        }
        if (!currentHost.hasPermission(Manifest.permission.RECORD_AUDIO)) {
            currentHost.requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO)) { grants ->
                if (destroyed) {
                    call.reject("voice plugin destroyed")
                    return@requestPermissions
                }
                if (grants[Manifest.permission.RECORD_AUDIO] == true) {
                    if (inSession) startSessionService(sessionTitle, holdCpuWakeLock)
                    beginListening(call)
                } else {
                    call.reject("microphone permission denied")
                }
            }
            return
        }
        beginListening(call)
    }

    private fun beginListening(call: SivkitCall) {
        mainHandler.post {
            val ctx = host?.context
            if (destroyed || ctx == null) {
                call.reject("voice plugin destroyed")
                return@post
            }
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S ||
                !SpeechRecognizer.isOnDeviceRecognitionAvailable(ctx)
            ) {
                call.reject(
                    "on-device speech recognition is not available (requires Android 12+ and an offline language pack)",
                )
                return@post
            }
            mainHandler.removeCallbacks(restartRecognizer)
            wantListening = true
            consecutiveErrors = 0
            startRecognizerAttempt()
            emitSttState(true, null)
            call.resolve()
        }
    }

    // Mute the streams SpeechRecognizer uses for start/stop/error earcons while dictating.
    // TTS uses USAGE_VOICE_COMMUNICATION (STREAM_VOICE_CALL), so it is unaffected.
    // Skip STREAM_MUSIC unless music is explicitly set to pause, so duck/off keeps music audible.
    private fun muteBeeps() {
        mainHandler.removeCallbacks(unmuteBeepRunnable)
        val am = audio ?: return
        val pauseMusic = currentMusicMode == "pause"
        for (i in BEEP_STREAMS.indices) {
            if (mutedStreams[i]) continue
            if (BEEP_STREAMS[i] == AudioManager.STREAM_MUSIC && !pauseMusic) continue
            try {
                if (!am.isStreamMute(BEEP_STREAMS[i])) {
                    am.adjustStreamVolume(BEEP_STREAMS[i], AudioManager.ADJUST_MUTE, 0)
                    mutedStreams[i] = true
                }
            } catch (_: Exception) {}
        }
    }

    private fun scheduleUnmuteBeeps() {
        mainHandler.removeCallbacks(unmuteBeepRunnable)
        mainHandler.postDelayed(unmuteBeepRunnable, 350L)
    }

    private fun unmuteBeepNow() {
        mainHandler.removeCallbacks(unmuteBeepRunnable)
        val am = audio ?: return
        for (i in BEEP_STREAMS.indices) {
            if (!mutedStreams[i]) continue
            mutedStreams[i] = false
            try {
                am.adjustStreamVolume(BEEP_STREAMS[i], AudioManager.ADJUST_UNMUTE, 0)
            } catch (_: Exception) {}
        }
    }

    private fun startRecognizerAttempt() {
        if (!wantListening || destroyed) return
        destroyRecognizer()
        lastPartial = ""
        val ctx = host?.context ?: return
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S ||
            !SpeechRecognizer.isOnDeviceRecognitionAvailable(ctx)
        ) {
            wantListening = false
            emitSttState(false, "on-device speech recognition is not available")
            return
        }
        val rec = SpeechRecognizer.createOnDeviceSpeechRecognizer(ctx)
        recognizer = rec
        rec.setRecognitionListener(
            object : RecognitionListener {
                override fun onReadyForSpeech(params: Bundle?) {
                    consecutiveErrors = 0
                }

                override fun onBeginningOfSpeech() {}
                override fun onRmsChanged(rmsdB: Float) {}
                override fun onBufferReceived(buffer: ByteArray?) {}
                override fun onEndOfSpeech() {}
                override fun onEvent(eventType: Int, params: Bundle?) {}

                override fun onPartialResults(partialResults: Bundle?) {
                    if (!wantListening || destroyed) return
                    val text = firstResult(partialResults)
                    if (text.isNotEmpty()) {
                        lastPartial = text
                        host?.emit(name, "sttPartial", mapOf("text" to text))
                    }
                }

                override fun onResults(results: Bundle?) {
                    if (!wantListening || destroyed) {
                        destroyRecognizer()
                        scheduleUnmuteBeeps()
                        emitSttState(false, null)
                        return
                    }
                    consecutiveErrors = 0
                    var text = firstResult(results)
                    if (text.isEmpty()) text = lastPartial
                    lastPartial = ""
                    if (text.isNotEmpty()) {
                        host?.emit(name, "sttResult", mapOf("text" to text))
                    }
                    // Keep dictating across pauses until the user presses Send or Cancel.
                    mainHandler.postDelayed(restartRecognizer, 150L)
                }

                override fun onError(error: Int) {
                    if (!wantListening || destroyed) {
                        destroyRecognizer()
                        scheduleUnmuteBeeps()
                        emitSttState(false, null)
                        return
                    }
                    // Commit any partial words heard before a disconnect so nothing is lost.
                    if (lastPartial.isNotEmpty()) {
                        host?.emit(name, "sttResult", mapOf("text" to lastPartial))
                        lastPartial = ""
                    }
                    val transientError = error == SpeechRecognizer.ERROR_NO_MATCH ||
                        error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT ||
                        error == SpeechRecognizer.ERROR_RECOGNIZER_BUSY ||
                        error == ERROR_SERVER_DISCONNECTED
                    if (transientError && ++consecutiveErrors <= 5) {
                        mainHandler.postDelayed(restartRecognizer, 250L)
                        return
                    }
                    wantListening = false
                    destroyRecognizer()
                    scheduleUnmuteBeeps()
                    emitSttState(false, "stt error $error")
                }
            },
        )

        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 10_000L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 10_000L)
        }
        muteBeeps()
        rec.startListening(intent)
    }

    private fun stopListening(call: SivkitCall) {
        mainHandler.post {
            wantListening = false
            mainHandler.removeCallbacks(restartRecognizer)
            destroyRecognizer()
            scheduleUnmuteBeeps()
            emitSttState(false, null)
            call.resolve()
        }
    }

    private fun cancelListening(call: SivkitCall) {
        mainHandler.post {
            wantListening = false
            mainHandler.removeCallbacks(restartRecognizer)
            destroyRecognizer()
            scheduleUnmuteBeeps()
            emitSttState(false, null)
            call.resolve()
        }
    }

    private fun destroyRecognizer() {
        mainHandler.removeCallbacks(restartRecognizer)
        lastPartial = ""
        val rec = recognizer ?: return
        recognizer = null
        try {
            rec.cancel()
            rec.destroy()
        } catch (_: Exception) {}
    }

    // --- Text-to-speech ------------------------------------------------------

    private fun speak(call: SivkitCall) {
        val tts = voice
        if (!voiceReady || tts == null) {
            call.reject("the system voice is not ready")
            return
        }
        val text = call.getString("text")
        val id = call.getString("id")
        val queued = tts.speak(text, TextToSpeech.QUEUE_ADD, null, id)
        if (queued == TextToSpeech.SUCCESS) call.resolve()
        else call.reject("the system voice did not take the text")
    }

    private fun stopSpeaking(call: SivkitCall) {
        voice?.stop()
        call.resolve()
    }

    // --- Native WAV reply playback (preserves background music via transient ducking) ---

    private fun sweepStaleReplyFiles(ctx: Context) {
        try {
            ctx.cacheDir.listFiles()?.forEach { f ->
                if (f.isFile && f.name.startsWith(REPLY_FILE_PREFIX) && f.name.endsWith(".wav")) {
                    f.delete()
                }
            }
        } catch (_: Exception) {}
    }

    private fun acquirePlaybackFocusInternal(mode: String) {
        mainHandler.removeCallbacks(abandonPlaybackFocusRunnable)
        val am = audio ?: return
        if (mode == "off") {
            abandonPlaybackFocusInternal()
            return
        }
        if (playbackFocusRequest != null && playbackFocusMode == mode) {
            return
        }
        abandonPlaybackFocusInternal()
        val gain = if (mode == "pause") {
            AudioManager.AUDIOFOCUS_GAIN_TRANSIENT
        } else {
            AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK
        }
        val attrs = AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_ASSISTANT)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .build()
        val req = AudioFocusRequest.Builder(gain)
            .setAudioAttributes(attrs)
            .setOnAudioFocusChangeListener(playbackFocusListener)
            .build()
        if (am.requestAudioFocus(req) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
            playbackFocusRequest = req
            playbackFocusMode = mode
        }
    }

    private fun isUnitPlaybackRate(rate: Float): Boolean = abs(rate - 1.0f) < 0.01f

    private fun scheduleAbandonPlaybackFocus() {
        mainHandler.removeCallbacks(abandonPlaybackFocusRunnable)
        val delayMs = if (wavExpectingMore) STREAMING_FOCUS_LINGER_MS else PLAYBACK_FOCUS_LINGER_MS
        mainHandler.postDelayed(abandonPlaybackFocusRunnable, delayMs)
    }

    private fun abandonPlaybackFocusInternal() {
        mainHandler.removeCallbacks(abandonPlaybackFocusRunnable)
        val am = audio
        val req = playbackFocusRequest
        playbackFocusRequest = null
        playbackFocusMode = null
        if (am != null && req != null) {
            try {
                am.abandonAudioFocusRequest(req)
            } catch (_: Exception) {}
            if (isVolumeControlActive()) {
                scheduleReassertVolumeMediaSession(REASSERT_AFTER_FOCUS_MS)
            }
        }
    }

    private fun releasePreparedWav(item: PreparedWav) {
        try {
            item.player.setOnCompletionListener(null)
            item.player.setOnErrorListener(null)
            item.player.setNextMediaPlayer(null)
        } catch (_: Exception) {}
        try {
            if (item.player.isPlaying) item.player.stop()
        } catch (_: Exception) {}
        try {
            item.player.release()
        } catch (_: Exception) {}
        try {
            item.tempFile.delete()
        } catch (_: Exception) {}
    }

    private fun stopWavInternal(abandonFocusImmediately: Boolean): Int {
        playWavGeneration++
        replyPendingPrepCount = 0
        wavExpectingMore = false
        lastWavEndedElapsedMs = 0L
        val mp = replyPlayer
        var posMs = 0
        replyPlayer = null
        replyPlaybackId = null
        if (mp != null) {
            try {
                posMs = mp.currentPosition.coerceAtLeast(0)
            } catch (_: Exception) {}
            try {
                mp.setOnCompletionListener(null)
                mp.setOnErrorListener(null)
                mp.setNextMediaPlayer(null)
                if (mp.isPlaying) mp.stop()
            } catch (_: Exception) {}
            try {
                mp.release()
            } catch (_: Exception) {}
        }
        val temp = replyTempFile
        replyTempFile = null
        try {
            temp?.delete()
        } catch (_: Exception) {}
        while (replyPreparedQueue.isNotEmpty()) {
            releasePreparedWav(replyPreparedQueue.removeFirst())
        }
        if (abandonFocusImmediately) {
            abandonPlaybackFocusInternal()
        }
        return posMs
    }

    private fun attachWavListeners(item: PreparedWav) {
        val mp = item.player
        mp.setOnCompletionListener { finished ->
            if (replyPlayer !== finished) return@setOnCompletionListener
            val finishedId = replyPlaybackId ?: item.id
            val oldFile = replyTempFile
            lastWavEndedElapsedMs = SystemClock.elapsedRealtime()
            replyPlayer = null
            replyPlaybackId = null
            replyTempFile = null
            try {
                finished.release()
            } catch (_: Exception) {}
            try {
                oldFile?.delete()
            } catch (_: Exception) {}
            if (!destroyed) {
                host?.emit(name, "wavEnded", mapOf("id" to finishedId))
            }
            if (replyPreparedQueue.isNotEmpty()) {
                val next = replyPreparedQueue.removeFirst()
                startPreparedNow(next, chainedAlready = next.chained)
            } else if (replyPendingPrepCount == 0) {
                scheduleAbandonPlaybackFocus()
            }
        }
        mp.setOnErrorListener { failed, what, extra ->
            if (replyPlayer === failed) {
                val failedId = replyPlaybackId ?: item.id
                val oldFile = replyTempFile
                lastWavEndedElapsedMs = SystemClock.elapsedRealtime()
                replyPlayer = null
                replyPlaybackId = null
                replyTempFile = null
                try {
                    failed.release()
                } catch (_: Exception) {}
                try {
                    oldFile?.delete()
                } catch (_: Exception) {}
                if (!destroyed) {
                    host?.emit(
                        name,
                        "wavError",
                        mapOf("id" to failedId, "error" to "MediaPlayer error $what/$extra"),
                    )
                }
                if (replyPreparedQueue.isNotEmpty()) {
                    val next = replyPreparedQueue.removeFirst()
                    startPreparedNow(next, chainedAlready = false)
                } else if (replyPendingPrepCount == 0) {
                    abandonPlaybackFocusInternal()
                }
                return@setOnErrorListener true
            }
            val queuedIdx = replyPreparedQueue.indexOfFirst { it.player === failed }
            if (queuedIdx >= 0) {
                val removed = replyPreparedQueue.removeAt(queuedIdx)
                if (queuedIdx == 0 && removed.chained) {
                    try {
                        replyPlayer?.setNextMediaPlayer(null)
                    } catch (_: Exception) {}
                }
                releasePreparedWav(removed)
                if (queuedIdx == 0) {
                    tryChainNextPlayer()
                }
                if (!destroyed) {
                    host?.emit(
                        name,
                        "wavError",
                        mapOf("id" to removed.id, "error" to "MediaPlayer error $what/$extra"),
                    )
                }
            }
            true
        }
    }

    private fun tryChainNextPlayer() {
        val active = replyPlayer ?: return
        val next = replyPreparedQueue.firstOrNull() ?: return
        if (next.chained || !isUnitPlaybackRate(replyPlaybackRate)) return
        try {
            active.setNextMediaPlayer(next.player)
            next.chained = true
        } catch (e: Exception) {
            next.chained = false
            Log.w(TAG, "MediaPlayer.setNextMediaPlayer failed for ${next.id}: ${e.message}")
        }
    }

    private fun startPreparedNow(item: PreparedWav, chainedAlready: Boolean) {
        val nowMs = SystemClock.elapsedRealtime()
        val gapMs = if (lastWavEndedElapsedMs > 0L) (nowMs - lastWavEndedElapsedMs).coerceAtLeast(0L) else 0L
        lastWavEndedElapsedMs = 0L
        replyPlayer = item.player
        replyPlaybackId = item.id
        replyTempFile = item.tempFile

        var startedCleanly = false
        try {
            if (!chainedAlready) {
                if (!isUnitPlaybackRate(replyPlaybackRate)) {
                    try {
                        // Setting non-zero speed on a Prepared player starts playback immediately.
                        item.player.playbackParams = item.player.playbackParams
                            .setSpeed(replyPlaybackRate)
                            .setPitch(1.0f)
                    } catch (e: Exception) {
                        Log.w(TAG, "Failed setting MediaPlayer playback speed: ${e.message}")
                    }
                }
                if (!item.player.isPlaying) {
                    item.player.start()
                }
            } else if (!item.player.isPlaying) {
                item.player.start()
            }
            startedCleanly = true
        } catch (e: Exception) {
            Log.w(TAG, "Failed starting prepared wav ${item.id}: ${e.message}")
            replyPlayer = null
            replyPlaybackId = null
            replyTempFile = null
            releasePreparedWav(item)
            if (!destroyed) {
                host?.emit(
                    name,
                    "wavError",
                    mapOf("id" to item.id, "error" to "native wav start failed: ${e.message}"),
                )
            }
            if (replyPreparedQueue.isNotEmpty()) {
                val next = replyPreparedQueue.removeFirst()
                startPreparedNow(next, chainedAlready = false)
            } else if (replyPendingPrepCount == 0) {
                abandonPlaybackFocusInternal()
            }
            return
        }

        if (startedCleanly) {
            tryChainNextPlayer()
            Log.d(
                TAG,
                "wavStarted id=${item.id} prepMs=${item.prepMs} gapMs=$gapMs chained=$chainedAlready queued=${replyPreparedQueue.size}",
            )
            if (!destroyed) {
                host?.emit(
                    name,
                    "wavStarted",
                    mapOf(
                        "id" to item.id,
                        "prepMs" to item.prepMs,
                        "gapMs" to gapMs,
                        "chained" to chainedAlready,
                    ),
                )
            }
        }
    }

    private fun prepareAndEnqueueWav(
        call: SivkitCall,
        replaceActive: Boolean,
    ) {
        val ctx = host?.context
        if (destroyed || ctx == null) {
            call.reject("voice plugin destroyed")
            return
        }
        val id = call.getString("id")
        val wavBase64 = call.getString("wavBase64")
        val rate = ((call.args["rate"] as? Number)?.toFloat() ?: 1.0f).coerceIn(0.5f, 2.0f)
        val rawMode = call.getString("musicMode", "pause")
        val mode = if (rawMode == "duck" || rawMode == "off") rawMode else "pause"
        val expectMore = call.getBoolean("expectMore", false)
        if (id.isEmpty() || wavBase64.isEmpty()) {
            call.reject("missing id or wavBase64")
            return
        }

        mainHandler.post {
            if (destroyed) {
                call.reject("voice plugin destroyed")
                return@post
            }
            if (replaceActive) {
                // Stop any active playback immediately; hold focus briefly while the next chunk decodes.
                stopWavInternal(abandonFocusImmediately = false)
            }
            val gen = if (replaceActive) ++playWavGeneration else playWavGeneration
            replyPlaybackRate = rate
            wavExpectingMore = expectMore
            replyPendingPrepCount++
            acquirePlaybackFocusInternal(mode)

            wavIoExecutor.execute {
                val prepStartMs = SystemClock.elapsedRealtime()
                val safeId = id.replace(Regex("[^a-zA-Z0-9._-]"), "_")
                val outFile = File(ctx.cacheDir, "${REPLY_FILE_PREFIX}${safeId}_${gen}.wav")
                var mp: MediaPlayer? = null
                try {
                    val bytes = Base64.decode(wavBase64, Base64.DEFAULT)
                    outFile.writeBytes(bytes)
                    val player = MediaPlayer()
                    mp = player
                    player.setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_ASSISTANT)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build(),
                    )
                    player.setDataSource(outFile.absolutePath)
                    player.prepare()
                    player.setVolume(1.0f, 1.0f)
                } catch (e: Exception) {
                    try {
                        mp?.release()
                    } catch (_: Exception) {}
                    outFile.delete()
                    mainHandler.post {
                        if (gen == playWavGeneration) {
                            replyPendingPrepCount = (replyPendingPrepCount - 1).coerceAtLeast(0)
                            if (replyPlayer == null && replyPreparedQueue.isEmpty() && replyPendingPrepCount == 0) {
                                abandonPlaybackFocusInternal()
                            }
                        }
                        call.reject("failed to prepare wav: ${e.message}")
                    }
                    return@execute
                }
                val prepMs = (SystemClock.elapsedRealtime() - prepStartMs).coerceAtLeast(0L)
                val preparedPlayer = mp!!

                mainHandler.post {
                    if (destroyed || gen != playWavGeneration) {
                        try {
                            preparedPlayer.release()
                        } catch (_: Exception) {}
                        outFile.delete()
                        call.resolve(mapOf("cancelled" to true))
                        return@post
                    }
                    replyPendingPrepCount = (replyPendingPrepCount - 1).coerceAtLeast(0)
                    val item = PreparedWav(
                        id = id,
                        player = preparedPlayer,
                        tempFile = outFile,
                        prepMs = prepMs,
                    )
                    attachWavListeners(item)
                    if (replyPlayer == null) {
                        startPreparedNow(item, chainedAlready = false)
                        call.resolve(mapOf("started" to true, "queued" to false, "prepMs" to prepMs))
                    } else {
                        replyPreparedQueue.addLast(item)
                        if (replyPreparedQueue.size == 1) {
                            tryChainNextPlayer()
                        }
                        call.resolve(
                            mapOf(
                                "started" to false,
                                "queued" to true,
                                "chained" to item.chained,
                                "prepMs" to prepMs,
                            ),
                        )
                    }
                }
            }
        }
    }

    private fun playWav(call: SivkitCall) {
        prepareAndEnqueueWav(call, replaceActive = true)
    }

    private fun enqueueWav(call: SivkitCall) {
        prepareAndEnqueueWav(call, replaceActive = false)
    }

    private fun setWavStreamExpectingMore(call: SivkitCall) {
        val expectMore = call.getBoolean("expectMore", false)
        mainHandler.post {
            wavExpectingMore = expectMore
            if (!expectMore &&
                replyPlayer == null &&
                replyPreparedQueue.isEmpty() &&
                replyPendingPrepCount == 0 &&
                playbackFocusRequest != null
            ) {
                scheduleAbandonPlaybackFocus()
            }
            call.resolve()
        }
    }

    private fun setWavPlaybackRate(call: SivkitCall) {
        val rate = ((call.args["rate"] as? Number)?.toFloat() ?: 1.0f).coerceIn(0.5f, 2.0f)
        mainHandler.post {
            replyPlaybackRate = rate
            val mp = replyPlayer
            if (mp != null) {
                val next = replyPreparedQueue.firstOrNull()
                if (next != null) {
                    if (!isUnitPlaybackRate(rate) && next.chained) {
                        try {
                            mp.setNextMediaPlayer(null)
                        } catch (_: Exception) {}
                        next.chained = false
                    } else if (isUnitPlaybackRate(rate) && !next.chained) {
                        tryChainNextPlayer()
                    }
                }
                try {
                    if (mp.isPlaying) {
                        mp.playbackParams = mp.playbackParams.setSpeed(rate).setPitch(1.0f)
                    }
                } catch (e: Exception) {
                    Log.w(TAG, "Failed updating MediaPlayer speed: ${e.message}")
                }
            }
            call.resolve()
        }
    }

    private fun stopWav(call: SivkitCall) {
        mainHandler.post {
            val posMs = stopWavInternal(abandonFocusImmediately = true)
            call.resolve(mapOf("positionMs" to posMs))
        }
    }

    // --- Synthesized non-focus-stealing earcons & haptic patterns ------------

    private data class ToneSeg(
        val startHz: Double,
        val endHz: Double,
        val durationMs: Int,
        val amp: Double,
    )

    private fun playCue(call: SivkitCall) {
        val kind = call.getString("kind", "other")
        val haptic = call.getBoolean("haptic", true)
        val sound = call.getBoolean("sound", true)
        if (haptic) {
            triggerHapticForCue(kind)
        }
        if (sound) {
            val segments = cueSegmentsFor(kind)
            if (segments.isNotEmpty() && !destroyed) {
                cueExecutor.execute {
                    if (!destroyed) playSynthesizedTone(segments)
                }
            }
        }
        call.resolve()
    }

    private fun cueSegmentsFor(kind: String): List<ToneSeg> = when (kind) {
        "record_start" -> listOf(
            ToneSeg(520.0, 520.0, 42, 0.22),
            ToneSeg(780.0, 780.0, 56, 0.24),
        )
        "record_pause" -> listOf(
            ToneSeg(620.0, 620.0, 40, 0.20),
            ToneSeg(460.0, 460.0, 52, 0.20),
        )
        "queued_offline" -> listOf(
            ToneSeg(523.0, 523.0, 45, 0.20),
            ToneSeg(0.0, 0.0, 18, 0.0),
            ToneSeg(659.0, 659.0, 60, 0.22),
        )
        "send" -> listOf(
            ToneSeg(587.0, 587.0, 45, 0.22),
            ToneSeg(880.0, 880.0, 75, 0.25),
        )
        "discard" -> listOf(
            ToneSeg(380.0, 340.0, 58, 0.26),
            ToneSeg(0.0, 0.0, 28, 0.0),
            ToneSeg(260.0, 220.0, 85, 0.26),
        )
        "interrupt" -> listOf(
            ToneSeg(440.0, 390.0, 42, 0.18),
        )
        "reply" -> listOf(
            ToneSeg(840.0, 620.0, 50, 0.16),
        )
        "other" -> listOf(
            ToneSeg(520.0, 440.0, 45, 0.12),
        )
        "working_pulse" -> listOf(
            ToneSeg(520.0, 540.0, 42, 0.09),
        )
        "connection_lost", "error" -> listOf(
            ToneSeg(520.0, 520.0, 58, 0.26),
            ToneSeg(0.0, 0.0, 22, 0.0),
            ToneSeg(415.0, 415.0, 58, 0.26),
            ToneSeg(0.0, 0.0, 22, 0.0),
            ToneSeg(310.0, 290.0, 95, 0.28),
        )
        "connection_restored" -> listOf(
            ToneSeg(440.0, 440.0, 50, 0.20),
            ToneSeg(660.0, 660.0, 75, 0.22),
        )
        else -> emptyList()
    }

    private fun triggerHapticForCue(kind: String) {
        val ctx = host?.context ?: return
        val timings: LongArray
        val amplitudes: IntArray
        when (kind) {
            "record_start" -> {
                timings = longArrayOf(0, 28)
                amplitudes = intArrayOf(0, 180)
            }
            "record_pause" -> {
                timings = longArrayOf(0, 20, 55, 20)
                amplitudes = intArrayOf(0, 150, 0, 150)
            }
            "queued_offline" -> {
                timings = longArrayOf(0, 24, 50, 32)
                amplitudes = intArrayOf(0, 160, 0, 190)
            }
            "send" -> {
                timings = longArrayOf(0, 45)
                amplitudes = intArrayOf(0, 210)
            }
            "discard" -> {
                timings = longArrayOf(0, 25, 45, 25, 45, 40)
                amplitudes = intArrayOf(0, 190, 0, 190, 0, 230)
            }
            "interrupt" -> {
                timings = longArrayOf(0, 18)
                amplitudes = intArrayOf(0, 130)
            }
            "connection_lost", "error" -> {
                timings = longArrayOf(0, 60, 80, 60)
                amplitudes = intArrayOf(0, 220, 0, 220)
            }
            "connection_restored" -> {
                timings = longArrayOf(0, 25)
                amplitudes = intArrayOf(0, 150)
            }
            else -> return
        }
        try {
            val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vm = ctx.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
                vm?.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                ctx.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
            }
            if (vibrator != null && vibrator.hasVibrator()) {
                val effect = if (vibrator.hasAmplitudeControl()) {
                    VibrationEffect.createWaveform(timings, amplitudes, -1)
                } else {
                    VibrationEffect.createWaveform(timings, -1)
                }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    val attrs = VibrationAttributes.createForUsage(VibrationAttributes.USAGE_MEDIA)
                    vibrator.vibrate(effect, attrs)
                } else {
                    vibrator.vibrate(effect)
                }
            }
        } catch (_: Exception) {}
    }

    private fun playSynthesizedTone(segments: List<ToneSeg>) {
        val sampleRate = CUE_SAMPLE_RATE
        val totalSamples = segments.sumOf { (sampleRate * it.durationMs) / 1000 }
        if (totalSamples <= 0) return
        val pcm = ShortArray(totalSamples)
        var offset = 0
        var phase = 0.0
        val fadeSamplesMax = (sampleRate * 6) / 1000
        for (seg in segments) {
            val count = (sampleRate * seg.durationMs) / 1000
            if (count <= 0) continue
            val fadeSamples = min(fadeSamplesMax, count / 3).coerceAtLeast(1)
            for (i in 0 until count) {
                val t = if (count > 1) i.toDouble() / (count - 1).toDouble() else 0.0
                val freq = seg.startHz + (seg.endHz - seg.startHz) * t
                var env = 1.0
                if (i < fadeSamples) {
                    env = 0.5 * (1.0 - cos(PI * i.toDouble() / fadeSamples.toDouble()))
                } else if (i >= count - fadeSamples) {
                    val rem = count - 1 - i
                    env = 0.5 * (1.0 - cos(PI * rem.toDouble() / fadeSamples.toDouble()))
                }
                val sample = if (seg.amp > 0.0 && freq > 0.0) {
                    phase += 2.0 * PI * freq / sampleRate.toDouble()
                    (sin(phase) * seg.amp * env * Short.MAX_VALUE.toDouble())
                        .roundToInt()
                        .coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
                        .toShort()
                } else {
                    0
                }
                pcm[offset++] = sample
            }
        }

        val byteCount = pcm.size * 2
        var track: AudioTrack? = null
        try {
            val attrs = AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANT)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build()
            val format = AudioFormat.Builder()
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .setSampleRate(sampleRate)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                .build()
            track = AudioTrack.Builder()
                .setAudioAttributes(attrs)
                .setAudioFormat(format)
                .setBufferSizeInBytes(byteCount)
                .setTransferMode(AudioTrack.MODE_STATIC)
                .build()
            track.write(pcm, 0, pcm.size)
            track.play()
            val totalDurationMs = segments.sumOf { it.durationMs }.toLong()
            Thread.sleep(totalDurationMs + 45L)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        } catch (e: Exception) {
            Log.w(TAG, "Cue AudioTrack failed: ${e.message}")
        } finally {
            try {
                track?.stop()
            } catch (_: Exception) {}
            try {
                track?.release()
            } catch (_: Exception) {}
        }
    }

    // --- Hardware volume-key controls (screen-on + screen-off MediaSession) --

    private fun isVolumeControlActive(): Boolean =
        !destroyed && inSession && holdCpuWakeLock && volumeKeysEnabled

    private fun setVolumeKeysEnabled(call: SivkitCall) {
        val enabled = call.getBoolean("enabled", false)
        volumeKeysEnabled = enabled
        mainHandler.post {
            if (!enabled) volumeKeyDetector.reset()
            updateVolumeMediaSession()
            call.resolve()
        }
    }

    private fun adjustMusicStreamVolume(direction: Int) {
        val adjust = when {
            direction > 0 -> AudioManager.ADJUST_RAISE
            direction < 0 -> AudioManager.ADJUST_LOWER
            else -> return
        }
        try {
            audio?.adjustStreamVolume(
                AudioManager.STREAM_MUSIC,
                adjust,
                AudioManager.FLAG_SHOW_UI,
            )
        } catch (_: Exception) {}
    }

    private fun adjustMediaVolume(call: SivkitCall) {
        val dir = call.getInt("direction", 0)
        mainHandler.post {
            adjustMusicStreamVolume(dir)
            call.resolve()
        }
    }

    /** Called by MainActivity.dispatchKeyEvent while Activity is foregrounded. */
    fun handleKeyEvent(event: KeyEvent): Boolean {
        if (!isVolumeControlActive()) return false
        val dir = when (event.keyCode) {
            KeyEvent.KEYCODE_VOLUME_UP -> VolumeKeyDetector.DIR_UP
            KeyEvent.KEYCODE_VOLUME_DOWN -> VolumeKeyDetector.DIR_DOWN
            else -> return false
        }
        when (event.action) {
            KeyEvent.ACTION_DOWN -> volumeKeyDetector.onActivityKeyDown(dir, event.repeatCount)
            KeyEvent.ACTION_UP -> volumeKeyDetector.onActivityKeyUp(dir)
        }
        return true
    }

    private fun buildVolumePlaybackState(): PlaybackState =
        // Deliberately advertise actions=0L (and no MediaSession.Callback) so Bluetooth/headset
        // media buttons stay routed to background music apps (Spotify, etc.) rather than being swallowed.
        PlaybackState.Builder()
            .setState(PlaybackState.STATE_PLAYING, 0L, 1.0f)
            .setActions(0L)
            .build()

    private fun primeVolumeMediaSessionRouting() {
        // Prime Android's MediaSession routing with a brief silent AudioTrack burst (no focus stolen)
        // when not actively recording or playing/preparing a reply, so screen-off volume keys route
        // to our VolumeProvider even after a background music app resumes.
        if (destroyed || volumeMediaSession == null || wantListening ||
            replyPlayer != null || replyPreparedQueue.isNotEmpty() || replyPendingPrepCount > 0
        ) return
        cueExecutor.execute {
            if (!destroyed && volumeMediaSession != null && !wantListening &&
                replyPlayer == null && replyPreparedQueue.isEmpty() && replyPendingPrepCount == 0
            ) {
                playSynthesizedTone(listOf(ToneSeg(0.0, 0.0, 35, 0.0)))
            }
        }
    }

    private fun scheduleReassertVolumeMediaSession(delayMs: Long) {
        mainHandler.removeCallbacks(reassertVolumeMediaSessionRunnable)
        mainHandler.postDelayed(reassertVolumeMediaSessionRunnable, delayMs)
    }

    private fun reassertVolumeMediaSessionNow() {
        mainHandler.removeCallbacks(reassertVolumeMediaSessionRunnable)
        if (!isVolumeControlActive()) return
        val session = volumeMediaSession ?: run {
            updateVolumeMediaSession()
            return
        }
        try {
            session.setPlaybackState(buildVolumePlaybackState())
            if (!session.isActive) session.isActive = true
            primeVolumeMediaSessionRouting()
        } catch (e: Exception) {
            Log.w(TAG, "Failed reasserting volume MediaSession: ${e.message}")
        }
    }

    private fun updateVolumeMediaSession() {
        val shouldBeActive = isVolumeControlActive()
        if (!shouldBeActive) {
            releaseVolumeMediaSession()
            return
        }
        if (volumeMediaSession != null) return
        val ctx = host?.context?.applicationContext ?: return
        try {
            val session = MediaSession(ctx, "ViiVoiceVolumeSession")
            val provider = object : VolumeProvider(VOLUME_CONTROL_RELATIVE, 100, 50) {
                override fun onAdjustVolume(direction: Int) {
                    if (!isVolumeControlActive()) return
                    // When Activity is foregrounded, MainActivity.dispatchKeyEvent owns volume keys.
                    if (activityStarted) return
                    mainHandler.post {
                        if (!isVolumeControlActive() || activityStarted) return@post
                        volumeKeyDetector.onMediaVolumeAdjust(direction)
                    }
                }
            }
            session.setPlaybackToRemote(provider)
            session.setPlaybackState(buildVolumePlaybackState())
            session.isActive = true
            volumeMediaSession = session
            primeVolumeMediaSessionRouting()
        } catch (e: Exception) {
            Log.w(TAG, "Failed activating volume MediaSession: ${e.message}")
        }
    }

    private fun releaseVolumeMediaSession() {
        mainHandler.removeCallbacks(reassertVolumeMediaSessionRunnable)
        volumeKeyDetector.cancelMediaPress()
        val session = volumeMediaSession ?: return
        volumeMediaSession = null
        try {
            session.isActive = false
            session.release()
        } catch (_: Exception) {}
    }

    // --- Audio focus during dictation ----------------------------------------

    private fun acquireDictationFocus(call: SivkitCall) {
        val raw = call.getString("mode", "duck")
        val mode = if (raw == "pause" || raw == "off") raw else "duck"
        mainHandler.post {
            if (destroyed) {
                call.reject("voice plugin destroyed")
                return@post
            }
            abandonDictationFocusInternal()
            currentMusicMode = mode
            val am = audio
            if (am != null && mode != "off") {
                val gain = if (mode == "pause") {
                    AudioManager.AUDIOFOCUS_GAIN_TRANSIENT
                } else {
                    AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK
                }
                val attrs = AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANT)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
                val req = AudioFocusRequest.Builder(gain)
                    .setAudioAttributes(attrs)
                    .setOnAudioFocusChangeListener(focusListener)
                    .build()
                if (am.requestAudioFocus(req) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
                    dictationFocusRequest = req
                }
            }
            call.resolve()
        }
    }

    private fun releaseDictationFocus(call: SivkitCall) {
        mainHandler.post {
            abandonDictationFocusInternal()
            call.resolve()
        }
    }

    private fun abandonDictationFocusInternal() {
        val am = audio
        val req = dictationFocusRequest
        dictationFocusRequest = null
        if (am != null && req != null) {
            try {
                am.abandonAudioFocusRequest(req)
            } catch (_: Exception) {}
            if (isVolumeControlActive()) {
                scheduleReassertVolumeMediaSession(REASSERT_AFTER_FOCUS_MS)
            }
        }
    }

    // --- Audio routing & session foreground service --------------------------

    private fun audioDevices(call: SivkitCall) {
        val am = audio
        if (am == null || Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
            call.reject("audio device selection requires Android 12+")
            return
        }
        val devices = am.availableCommunicationDevices.map { device ->
            mapOf(
                "id" to device.id,
                "kind" to deviceKind(device),
                "name" to device.productName.toString(),
            )
        }
        val current = am.communicationDevice
        call.resolve(
            mapOf(
                "devices" to devices,
                "current" to (current?.id ?: -1),
            ),
        )
    }

    private fun setAudioDevice(call: SivkitCall) {
        val am = audio
        if (am == null || Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
            call.reject("audio device selection requires Android 12+")
            return
        }
        val id = call.getInt("id", -1)
        for (device in am.availableCommunicationDevices) {
            if (device.id == id && am.setCommunicationDevice(device)) {
                call.resolve()
                return
            }
        }
        call.reject("could not select audio device")
    }

    private fun startSessionService(title: String, holdWakeLock: Boolean) {
        val currentHost = host ?: return
        val ctx = currentHost.context
        val serviceIntent = Intent(ctx, ViiSessionService::class.java).apply {
            putExtra(ViiSessionService.EXTRA_TITLE, title)
            putExtra(ViiSessionService.EXTRA_HOLD_WAKE_LOCK, holdWakeLock)
        }
        try {
            ContextCompat.startForegroundService(ctx, serviceIntent)
        } catch (e: Exception) {
            Log.w(TAG, "Failed to start ViiSessionService: ${e.message}", e)
        }
    }

    private fun setInSession(call: SivkitCall) {
        val active = call.getBoolean("active", false)
        val title = call.getString("title", "")
        val holdWakeLock = active && call.getBoolean("holdWakeLock", false)
        inSession = active
        sessionTitle = if (active) title else ""
        holdCpuWakeLock = holdWakeLock
        host?.setRendererKeepAlive(active)
        holdProximity(active && activityStarted)

        val ctx = host?.context
        if (active) {
            startSessionService(title, holdWakeLock)
        } else {
            if (ctx != null) {
                ctx.stopService(Intent(ctx, ViiSessionService::class.java))
            }
            mainHandler.post {
                abandonDictationFocusInternal()
                abandonPlaybackFocusInternal()
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                audio?.clearCommunicationDevice()
            }
        }
        mainHandler.post { updateVolumeMediaSession() }
        call.resolve()
    }

    @SuppressLint("WakelockTimeout")
    private fun holdProximity(on: Boolean) {
        val lock = proximity ?: return
        if (on == lock.isHeld) return
        if (on) lock.acquire()
        else lock.release()
    }

    companion object {
        private const val TAG = "ViiVoicePlugin"
        private const val NETWORK_CHANGE_DEBOUNCE_MS = 300L
        private const val PLAYBACK_FOCUS_LINGER_MS = 450L
        private const val STREAMING_FOCUS_LINGER_MS = 2500L
        private const val CUE_SAMPLE_RATE = 24_000
        private const val REASSERT_ON_BACKGROUND_MS = 150L
        private const val REASSERT_AFTER_FOCUS_MS = 700L
        private const val REPLY_FILE_PREFIX = "vii-reply-"
        private const val ERROR_SERVER_DISCONNECTED = 11 // SpeechRecognizer.ERROR_SERVER_DISCONNECTED (API 31+)

        private val BEEP_STREAMS = intArrayOf(
            AudioManager.STREAM_MUSIC,
            AudioManager.STREAM_NOTIFICATION,
            AudioManager.STREAM_SYSTEM,
        )

        private fun firstResult(bundle: Bundle?): String {
            if (bundle == null) return ""
            val list = bundle.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
            return list?.firstOrNull()?.trim().orEmpty()
        }

        private fun deviceKind(device: AudioDeviceInfo): String = when (device.type) {
            AudioDeviceInfo.TYPE_BUILTIN_EARPIECE -> "phone"
            AudioDeviceInfo.TYPE_BUILTIN_SPEAKER -> "speaker"
            else -> "headphones"
        }
    }
}
