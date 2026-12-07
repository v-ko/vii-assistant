package com.sivkit.vii_phone

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.net.ConnectivityManager
import android.net.LinkProperties
import android.net.Network
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import androidx.core.content.ContextCompat
import com.sivkit.webview.SivkitCall
import com.sivkit.webview.SivkitHost
import com.sivkit.webview.SivkitPlugin
import java.util.Locale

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
    }

    override fun onDestroy() {
        destroyed = true
        activityStarted = false
        wantListening = false
        mainHandler.removeCallbacks(restartRecognizer)
        mainHandler.removeCallbacks(unmuteBeepRunnable)
        mainHandler.removeCallbacks(emitNetworkChangedRunnable)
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
            mainHandler.post { abandonDictationFocusInternal() }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                audio?.clearCommunicationDevice()
            }
        }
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
