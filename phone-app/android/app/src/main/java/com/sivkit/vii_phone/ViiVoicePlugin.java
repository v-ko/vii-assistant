package com.sivkit.vii_phone;

import android.Manifest;
import android.content.Context;
import android.content.Intent;
import android.media.AudioAttributes;
import android.media.AudioDeviceCallback;
import android.media.AudioDeviceInfo;
import android.media.AudioFocusRequest;
import android.media.AudioManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import androidx.core.content.ContextCompat;
import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.PermissionState;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.getcapacitor.annotation.Permission;
import com.getcapacitor.annotation.PermissionCallback;
import java.util.ArrayList;
import java.util.Locale;

// Native Android voice & call ergonomics for the phone control plane:
// on-device SpeechRecognizer (STT), TextToSpeech with utterance tracking (TTS),
// audio output routing, proximity screen-off, and foreground service for background survival.
@CapacitorPlugin(
    name = "ViiVoice",
    permissions = {
        @Permission(alias = "microphone", strings = { Manifest.permission.RECORD_AUDIO })
    }
)
public class ViiVoicePlugin extends Plugin {
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private PowerManager.WakeLock proximity;
    private AudioManager audio;
    private TextToSpeech voice;
    private boolean voiceReady = false;
    private boolean inSession = false;
    private String sessionTitle = "";

    private SpeechRecognizer recognizer;
    private boolean wantListening = false;
    private String lastPartial = "";
    private int consecutiveErrors = 0;
    private static final int[] BEEP_STREAMS = {
        AudioManager.STREAM_MUSIC,
        AudioManager.STREAM_NOTIFICATION,
        AudioManager.STREAM_SYSTEM,
    };
    private final boolean[] mutedStreams = new boolean[BEEP_STREAMS.length];
    private final Runnable unmuteBeepRunnable = this::unmuteBeepNow;
    private final Runnable restartRecognizer = this::startRecognizerAttempt;
    private AudioFocusRequest dictationFocusRequest;
    private final AudioManager.OnAudioFocusChangeListener focusListener = change -> {};
    private boolean legacyFocusHeld = false;
    private String currentMusicMode = "duck";

    private final AudioDeviceCallback devicesCallback = new AudioDeviceCallback() {
        @Override
        public void onAudioDevicesAdded(AudioDeviceInfo[] added) {
            audioDevicesChanged();
        }

        @Override
        public void onAudioDevicesRemoved(AudioDeviceInfo[] removed) {
            audioDevicesChanged();
        }
    };
    private AudioManager.OnCommunicationDeviceChangedListener deviceListener;

    @Override
    public void load() {
        Context ctx = getContext();
        PowerManager power = (PowerManager) ctx.getSystemService(Context.POWER_SERVICE);
        if (power != null && power.isWakeLockLevelSupported(PowerManager.PROXIMITY_SCREEN_OFF_WAKE_LOCK)) {
            proximity = power.newWakeLock(PowerManager.PROXIMITY_SCREEN_OFF_WAKE_LOCK, "vii:session");
        }
        audio = (AudioManager) ctx.getSystemService(Context.AUDIO_SERVICE);
        if (audio != null) {
            audio.registerAudioDeviceCallback(devicesCallback, null);
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                deviceListener = (device) -> audioDevicesChanged();
                audio.addOnCommunicationDeviceChangedListener(ctx.getMainExecutor(), deviceListener);
            }
        }
        voice = new TextToSpeech(ctx, (status) -> voiceReady = status == TextToSpeech.SUCCESS);
        voice.setAudioAttributes(
            new AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()
        );
        voice.setOnUtteranceProgressListener(
            new UtteranceProgressListener() {
                @Override
                public void onStart(String id) {
                    emitId("ttsStart", id);
                }

                @Override
                public void onDone(String id) {
                    emitId("ttsDone", id);
                }

                @Override
                public void onError(String id) {
                    emitId("ttsError", id);
                }
            }
        );
    }

    private void emitId(String event, String id) {
        JSObject data = new JSObject();
        data.put("id", id);
        notifyListeners(event, data);
    }

    private void emitSttState(boolean listening, String error) {
        JSObject data = new JSObject();
        data.put("listening", listening);
        if (error != null) data.put("error", error);
        notifyListeners("sttState", data);
    }

    private void audioDevicesChanged() {
        notifyListeners("audioDevicesChanged", new JSObject());
    }

    // --- Speech-to-text ------------------------------------------------------

    @PluginMethod
    public void startListening(PluginCall call) {
        if (getPermissionState("microphone") != PermissionState.GRANTED) {
            requestPermissionForAlias("microphone", call, "micPermissionCallback");
            return;
        }
        beginListening(call);
    }

    @PermissionCallback
    private void micPermissionCallback(PluginCall call) {
        if (getPermissionState("microphone") == PermissionState.GRANTED) {
            if (inSession) startSessionService(sessionTitle);
            beginListening(call);
        } else {
            call.reject("microphone permission denied");
        }
    }

    private void beginListening(PluginCall call) {
        mainHandler.post(() -> {
            Context ctx = getContext();
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S || !SpeechRecognizer.isOnDeviceRecognitionAvailable(ctx)) {
                call.reject("on-device speech recognition is not available (requires Android 12+ and an offline language pack)");
                return;
            }
            mainHandler.removeCallbacks(restartRecognizer);
            wantListening = true;
            consecutiveErrors = 0;
            startRecognizerAttempt();
            emitSttState(true, null);
            call.resolve();
        });
    }

    // Mute the streams SpeechRecognizer uses for start/stop/error earcons while dictating.
    // TTS uses USAGE_VOICE_COMMUNICATION (STREAM_VOICE_CALL), so it is unaffected.
    // Skip STREAM_MUSIC unless music is explicitly set to pause, so duck/off keeps music audible.
    private void muteBeeps() {
        mainHandler.removeCallbacks(unmuteBeepRunnable);
        if (audio == null) return;
        boolean pauseMusic = "pause".equals(currentMusicMode);
        for (int i = 0; i < BEEP_STREAMS.length; i++) {
            if (mutedStreams[i]) continue;
            if (BEEP_STREAMS[i] == AudioManager.STREAM_MUSIC && !pauseMusic) continue;
            try {
                if (!audio.isStreamMute(BEEP_STREAMS[i])) {
                    audio.adjustStreamVolume(BEEP_STREAMS[i], AudioManager.ADJUST_MUTE, 0);
                    mutedStreams[i] = true;
                }
            } catch (Exception ignored) {}
        }
    }

    private void scheduleUnmuteBeeps() {
        mainHandler.removeCallbacks(unmuteBeepRunnable);
        mainHandler.postDelayed(unmuteBeepRunnable, 350);
    }

    private void unmuteBeepNow() {
        mainHandler.removeCallbacks(unmuteBeepRunnable);
        if (audio == null) return;
        for (int i = 0; i < BEEP_STREAMS.length; i++) {
            if (!mutedStreams[i]) continue;
            mutedStreams[i] = false;
            try {
                audio.adjustStreamVolume(BEEP_STREAMS[i], AudioManager.ADJUST_UNMUTE, 0);
            } catch (Exception ignored) {}
        }
    }

    private void startRecognizerAttempt() {
        if (!wantListening) return;
        destroyRecognizer();
        lastPartial = "";
        Context ctx = getContext();
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S || !SpeechRecognizer.isOnDeviceRecognitionAvailable(ctx)) {
            wantListening = false;
            emitSttState(false, "on-device speech recognition is not available");
            return;
        }
        recognizer = SpeechRecognizer.createOnDeviceSpeechRecognizer(ctx);
        recognizer.setRecognitionListener(new RecognitionListener() {
            @Override
            public void onReadyForSpeech(Bundle params) {
                consecutiveErrors = 0;
            }

            @Override public void onBeginningOfSpeech() {}
            @Override public void onRmsChanged(float rmsdB) {}
            @Override public void onBufferReceived(byte[] buffer) {}
            @Override public void onEndOfSpeech() {}
            @Override public void onEvent(int eventType, Bundle params) {}

            @Override
            public void onPartialResults(Bundle partialResults) {
                if (!wantListening) return;
                String text = firstResult(partialResults);
                if (!text.isEmpty()) {
                    lastPartial = text;
                    JSObject data = new JSObject();
                    data.put("text", text);
                    notifyListeners("sttPartial", data);
                }
            }

            @Override
            public void onResults(Bundle results) {
                if (!wantListening) {
                    destroyRecognizer();
                    scheduleUnmuteBeeps();
                    emitSttState(false, null);
                    return;
                }
                consecutiveErrors = 0;
                String text = firstResult(results);
                if (text.isEmpty()) text = lastPartial;
                lastPartial = "";
                if (!text.isEmpty()) {
                    JSObject data = new JSObject();
                    data.put("text", text);
                    notifyListeners("sttResult", data);
                }
                // Keep dictating across pauses until the user presses Send or Cancel.
                mainHandler.postDelayed(restartRecognizer, 150);
            }

            @Override
            public void onError(int error) {
                if (!wantListening) {
                    destroyRecognizer();
                    scheduleUnmuteBeeps();
                    emitSttState(false, null);
                    return;
                }
                // Commit any partial words heard before a disconnect so nothing is lost.
                if (!lastPartial.isEmpty()) {
                    JSObject data = new JSObject();
                    data.put("text", lastPartial);
                    notifyListeners("sttResult", data);
                    lastPartial = "";
                }
                boolean transientError =
                    error == SpeechRecognizer.ERROR_NO_MATCH ||
                    error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT ||
                    error == SpeechRecognizer.ERROR_RECOGNIZER_BUSY ||
                    error == 11; // SpeechRecognizer.ERROR_SERVER_DISCONNECTED (API 31+)
                if (transientError && ++consecutiveErrors <= 5) {
                    mainHandler.postDelayed(restartRecognizer, 250);
                    return;
                }
                wantListening = false;
                destroyRecognizer();
                scheduleUnmuteBeeps();
                emitSttState(false, "stt error " + error);
            }
        });

        Intent intent = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
        intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
        intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag());
        intent.putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true);
        intent.putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1);
        intent.putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true);
        intent.putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 10000L);
        intent.putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 10000L);
        muteBeeps();
        recognizer.startListening(intent);
    }

    private static String firstResult(Bundle bundle) {
        if (bundle == null) return "";
        ArrayList<String> list = bundle.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
        return (list != null && !list.isEmpty() && list.get(0) != null) ? list.get(0).trim() : "";
    }

    @PluginMethod
    public void stopListening(PluginCall call) {
        mainHandler.post(() -> {
            wantListening = false;
            mainHandler.removeCallbacks(restartRecognizer);
            destroyRecognizer();
            scheduleUnmuteBeeps();
            emitSttState(false, null);
            call.resolve();
        });
    }

    @PluginMethod
    public void cancelListening(PluginCall call) {
        mainHandler.post(() -> {
            wantListening = false;
            mainHandler.removeCallbacks(restartRecognizer);
            destroyRecognizer();
            scheduleUnmuteBeeps();
            emitSttState(false, null);
            call.resolve();
        });
    }

    private void destroyRecognizer() {
        mainHandler.removeCallbacks(restartRecognizer);
        lastPartial = "";
        if (recognizer != null) {
            try {
                recognizer.cancel();
                recognizer.destroy();
            } catch (Exception ignored) {}
            recognizer = null;
        }
    }

    // --- Text-to-speech ------------------------------------------------------

    @PluginMethod
    public void speak(PluginCall call) {
        if (!voiceReady) {
            call.reject("the system voice is not ready");
            return;
        }
        String text = call.getString("text", "");
        String id = call.getString("id", "");
        int queued = voice.speak(text, TextToSpeech.QUEUE_ADD, null, id);
        if (queued == TextToSpeech.SUCCESS) call.resolve();
        else call.reject("the system voice did not take the text");
    }

    @PluginMethod
    public void stopSpeaking(PluginCall call) {
        if (voice != null) voice.stop();
        call.resolve();
    }

    // --- Audio focus during dictation ---------------------------------------

    @PluginMethod
    public void acquireDictationFocus(PluginCall call) {
        String raw = call.getString("mode", "duck");
        String mode = ("pause".equals(raw) || "off".equals(raw)) ? raw : "duck";
        mainHandler.post(() -> {
            abandonDictationFocusInternal();
            currentMusicMode = mode;
            if (audio != null && !"off".equals(mode)) {
                int gain = "pause".equals(mode)
                    ? AudioManager.AUDIOFOCUS_GAIN_TRANSIENT
                    : AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK;
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    AudioAttributes attrs = new AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_ASSISTANT)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build();
                    AudioFocusRequest req = new AudioFocusRequest.Builder(gain)
                        .setAudioAttributes(attrs)
                        .setOnAudioFocusChangeListener(focusListener)
                        .build();
                    if (audio.requestAudioFocus(req) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
                        dictationFocusRequest = req;
                    }
                } else {
                    @SuppressWarnings("deprecation")
                    int res = audio.requestAudioFocus(focusListener, AudioManager.STREAM_MUSIC, gain);
                    legacyFocusHeld = (res == AudioManager.AUDIOFOCUS_REQUEST_GRANTED);
                }
            }
            call.resolve();
        });
    }

    @PluginMethod
    public void releaseDictationFocus(PluginCall call) {
        mainHandler.post(() -> {
            abandonDictationFocusInternal();
            call.resolve();
        });
    }

    private void abandonDictationFocusInternal() {
        if (audio == null) {
            dictationFocusRequest = null;
            legacyFocusHeld = false;
            return;
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            if (dictationFocusRequest != null) {
                try {
                    audio.abandonAudioFocusRequest(dictationFocusRequest);
                } catch (Exception ignored) {}
                dictationFocusRequest = null;
            }
        } else if (legacyFocusHeld) {
            try {
                @SuppressWarnings("deprecation")
                int ignoredRes = audio.abandonAudioFocus(focusListener);
            } catch (Exception ignored) {}
            legacyFocusHeld = false;
        }
    }

    // --- Audio routing & session foreground service --------------------------

    @PluginMethod
    public void audioDevices(PluginCall call) {
        if (audio == null || Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
            call.reject("audio device selection requires Android 12+");
            return;
        }
        JSArray devices = new JSArray();
        for (AudioDeviceInfo device : audio.getAvailableCommunicationDevices()) {
            JSObject entry = new JSObject();
            entry.put("id", device.getId());
            entry.put("kind", deviceKind(device));
            entry.put("name", device.getProductName().toString());
            devices.put(entry);
        }
        AudioDeviceInfo current = audio.getCommunicationDevice();
        JSObject result = new JSObject();
        result.put("devices", devices);
        result.put("current", current == null ? -1 : current.getId());
        call.resolve(result);
    }

    @PluginMethod
    public void setAudioDevice(PluginCall call) {
        if (audio == null || Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
            call.reject("audio device selection requires Android 12+");
            return;
        }
        int id = call.getInt("id", -1);
        for (AudioDeviceInfo device : audio.getAvailableCommunicationDevices()) {
            if (device.getId() == id && audio.setCommunicationDevice(device)) {
                call.resolve();
                return;
            }
        }
        call.reject("could not select audio device");
    }

    private static String deviceKind(AudioDeviceInfo device) {
        switch (device.getType()) {
            case AudioDeviceInfo.TYPE_BUILTIN_EARPIECE:
                return "phone";
            case AudioDeviceInfo.TYPE_BUILTIN_SPEAKER:
                return "speaker";
            default:
                return "headphones";
        }
    }

    private void startSessionService(String title) {
        if (getPermissionState("microphone") != PermissionState.GRANTED) return;
        Context ctx = getContext();
        Intent serviceIntent = new Intent(ctx, ViiSessionService.class);
        serviceIntent.putExtra(ViiSessionService.EXTRA_TITLE, title);
        try {
            ContextCompat.startForegroundService(ctx, serviceIntent);
        } catch (Exception ignored) {}
    }

    @PluginMethod
    public void setInSession(PluginCall call) {
        boolean active = Boolean.TRUE.equals(call.getBoolean("active", false));
        String title = call.getString("title", "");
        inSession = active;
        sessionTitle = active ? title : "";
        holdProximity(active);

        Context ctx = getContext();
        if (active) {
            startSessionService(title);
        } else {
            ctx.stopService(new Intent(ctx, ViiSessionService.class));
            mainHandler.post(this::abandonDictationFocusInternal);
            if (audio != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                audio.clearCommunicationDevice();
            }
        }
        call.resolve();
    }

    @Override
    protected void handleOnStart() {
        holdProximity(inSession);
    }

    @Override
    protected void handleOnStop() {
        holdProximity(false);
    }

    private void holdProximity(boolean on) {
        if (proximity == null || on == proximity.isHeld()) return;
        if (on) proximity.acquire();
        else proximity.release();
    }

    @Override
    protected void handleOnDestroy() {
        wantListening = false;
        mainHandler.post(() -> {
            destroyRecognizer();
            unmuteBeepNow();
            abandonDictationFocusInternal();
        });
        if (voice != null) voice.shutdown();
        holdProximity(false);
        getContext().stopService(new Intent(getContext(), ViiSessionService.class));
        if (audio != null) {
            audio.unregisterAudioDeviceCallback(devicesCallback);
            if (deviceListener != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                audio.removeOnCommunicationDeviceChangedListener(deviceListener);
            }
        }
    }
}
