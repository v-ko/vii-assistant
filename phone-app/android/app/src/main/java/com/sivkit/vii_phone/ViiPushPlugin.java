package com.sivkit.vii_phone;

import android.Manifest;
import android.content.Context;
import android.content.Intent;
import android.os.Build;
import com.getcapacitor.JSObject;
import com.getcapacitor.PermissionState;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.getcapacitor.annotation.Permission;
import com.getcapacitor.annotation.PermissionCallback;
import com.google.firebase.FirebaseApp;
import com.google.firebase.messaging.FirebaseMessaging;
import java.lang.ref.WeakReference;

// Capacitor bridge for FCM token registration, notification permission, and push/call launch intents.
@CapacitorPlugin(
    name = "ViiPush",
    permissions = {
        @Permission(alias = "notifications", strings = { Manifest.permission.POST_NOTIFICATIONS })
    }
)
public class ViiPushPlugin extends Plugin {
    private static volatile WeakReference<ViiPushPlugin> activeInstance = new WeakReference<>(null);
    private JSObject pendingLaunch = null;

    @Override
    public void load() {
        activeInstance = new WeakReference<>(this);
        ViiMessagingService.ensureChannels(getContext());
        if (getActivity() != null) {
            captureLaunchIntent(getActivity().getIntent(), false);
        }
    }

    @Override
    protected void handleOnNewIntent(Intent intent) {
        captureLaunchIntent(intent, true);
    }

    @Override
    protected void handleOnDestroy() {
        if (activeInstance.get() == this) {
            activeInstance = new WeakReference<>(null);
        }
    }

    static void notifyTokenUpdated(String token) {
        ViiPushPlugin instance = activeInstance.get();
        if (instance == null) return;
        JSObject data = new JSObject();
        data.put("token", token);
        instance.notifyListeners("pushToken", data);
    }

    static void notifyPushReceived(String type, String sessionId, String callId, String title, String body) {
        ViiPushPlugin instance = activeInstance.get();
        if (instance == null) return;
        JSObject data = new JSObject();
        data.put("type", type);
        data.put("sessionId", sessionId);
        data.put("callId", callId);
        data.put("title", title);
        data.put("body", body);
        instance.notifyListeners("pushReceived", data);
    }

    private void captureLaunchIntent(Intent intent, boolean emitNow) {
        if (intent == null) return;
        String type = intent.getStringExtra(ViiMessagingService.EXTRA_PUSH_TYPE);
        if (type == null || type.isEmpty()) return;

        String action = intent.getStringExtra(ViiMessagingService.EXTRA_PUSH_ACTION);
        String sessionId = intent.getStringExtra(ViiMessagingService.EXTRA_SESSION_ID);
        String callId = intent.getStringExtra(ViiMessagingService.EXTRA_CALL_ID);
        String title = intent.getStringExtra(ViiMessagingService.EXTRA_TITLE);
        String body = intent.getStringExtra(ViiMessagingService.EXTRA_BODY);

        // Clear extras so a subsequent configuration change does not re-trigger the launch.
        intent.removeExtra(ViiMessagingService.EXTRA_PUSH_TYPE);
        intent.removeExtra(ViiMessagingService.EXTRA_PUSH_ACTION);
        intent.removeExtra(ViiMessagingService.EXTRA_SESSION_ID);
        intent.removeExtra(ViiMessagingService.EXTRA_CALL_ID);
        intent.removeExtra(ViiMessagingService.EXTRA_TITLE);
        intent.removeExtra(ViiMessagingService.EXTRA_BODY);

        if ("call".equals(type)) {
            ViiMessagingService.cancelCallNotification(getContext());
        }

        JSObject payload = new JSObject();
        payload.put("type", type);
        payload.put("action", action != null ? action : "open");
        payload.put("sessionId", sessionId != null ? sessionId : "");
        payload.put("callId", callId != null ? callId : "");
        payload.put("title", title != null ? title : "");
        payload.put("body", body != null ? body : "");

        pendingLaunch = payload;
        if (emitNow) {
            notifyListeners("pushOpened", payload);
        }
    }

    private boolean isFirebaseConfigured() {
        Context ctx = getContext();
        try {
            if (!FirebaseApp.getApps(ctx).isEmpty()) return true;
            return FirebaseApp.initializeApp(ctx) != null;
        } catch (Exception ignored) {
            return false;
        }
    }

    private String notificationPermissionString() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
            return "granted";
        }
        PermissionState state = getPermissionState("notifications");
        if (state == PermissionState.GRANTED) return "granted";
        if (state == PermissionState.DENIED) return "denied";
        return "prompt";
    }

    @PluginMethod
    public void getStatus(PluginCall call) {
        JSObject res = new JSObject();
        res.put("configured", isFirebaseConfigured());
        res.put("permission", notificationPermissionString());
        String token = ViiMessagingService.loadToken(getContext());
        if (token != null) res.put("token", token);
        else res.put("token", JSObject.NULL);
        call.resolve(res);
    }

    @PluginMethod
    public void register(PluginCall call) {
        if (
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            getPermissionState("notifications") != PermissionState.GRANTED
        ) {
            requestPermissionForAlias("notifications", call, "notificationsPermissionCallback");
            return;
        }
        fetchFcmToken(call);
    }

    @PermissionCallback
    private void notificationsPermissionCallback(PluginCall call) {
        fetchFcmToken(call);
    }

    private void fetchFcmToken(PluginCall call) {
        String permission = notificationPermissionString();
        if (!isFirebaseConfigured()) {
            JSObject res = new JSObject();
            res.put("configured", false);
            res.put("permission", permission);
            res.put("token", JSObject.NULL);
            call.resolve(res);
            return;
        }

        FirebaseMessaging.getInstance()
            .getToken()
            .addOnCompleteListener((task) -> {
                if (!task.isSuccessful()) {
                    Exception err = task.getException();
                    call.reject(err != null ? err.getMessage() : "failed to fetch FCM token");
                    return;
                }
                String token = task.getResult();
                if (token != null && !token.isEmpty()) {
                    ViiMessagingService.saveToken(getContext(), token);
                }
                JSObject res = new JSObject();
                res.put("configured", true);
                res.put("permission", permission);
                res.put("token", token != null ? token : JSObject.NULL);
                call.resolve(res);
            });
    }

    @PluginMethod
    public void getPendingLaunch(PluginCall call) {
        JSObject res = new JSObject();
        if (pendingLaunch != null) {
            res.put("pending", pendingLaunch);
            pendingLaunch = null;
        } else {
            res.put("pending", JSObject.NULL);
        }
        call.resolve(res);
    }

    @PluginMethod
    public void dismissCall(PluginCall call) {
        ViiMessagingService.cancelCallNotification(getContext());
        call.resolve();
    }
}
