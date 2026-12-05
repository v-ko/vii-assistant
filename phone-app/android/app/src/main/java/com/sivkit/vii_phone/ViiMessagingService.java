package com.sivkit.vii_phone;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.media.AudioAttributes;
import android.media.RingtoneManager;
import android.net.Uri;
import android.os.Build;
import androidx.annotation.NonNull;
import androidx.core.app.NotificationCompat;
import androidx.core.app.Person;
import com.google.firebase.messaging.FirebaseMessagingService;
import com.google.firebase.messaging.RemoteMessage;
import java.util.Map;

// Receives high-priority FCM wakeups from desktop vii even when the WebView is closed.
// Supports ringing incoming calls ("call"), call cancellation ("cancel_call"), and regular alerts.
public class ViiMessagingService extends FirebaseMessagingService {
    public static final String PREFS_NAME = "vii_push";
    public static final String KEY_FCM_TOKEN = "fcm_token";

    public static final String CHANNEL_INCOMING_CALL = "vii_incoming_call";
    public static final String CHANNEL_ALERT = "vii_push_alert";

    public static final int NOTIFICATION_ID_CALL = 2001;
    public static final int NOTIFICATION_ID_ALERT = 2002;
    private static final long CALL_RING_TIMEOUT_MS = 45_000L;

    public static final String EXTRA_PUSH_TYPE = "vii_push_type";
    public static final String EXTRA_PUSH_ACTION = "vii_push_action";
    public static final String EXTRA_SESSION_ID = "vii_session_id";
    public static final String EXTRA_CALL_ID = "vii_call_id";
    public static final String EXTRA_TITLE = "vii_push_title";
    public static final String EXTRA_BODY = "vii_push_body";

    public static void ensureChannels(Context ctx) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return;
        NotificationManager manager = ctx.getSystemService(NotificationManager.class);
        if (manager == null) return;

        if (manager.getNotificationChannel(CHANNEL_INCOMING_CALL) == null) {
            NotificationChannel callChannel = new NotificationChannel(
                CHANNEL_INCOMING_CALL,
                "Incoming Vii calls",
                NotificationManager.IMPORTANCE_HIGH
            );
            callChannel.setDescription("Ringing incoming calls from desktop Vii");
            callChannel.setLockscreenVisibility(Notification.VISIBILITY_PRIVATE);
            callChannel.enableVibration(true);
            callChannel.setVibrationPattern(new long[] { 0, 800, 600, 800 });
            Uri ringtone = RingtoneManager.getDefaultUri(RingtoneManager.TYPE_RINGTONE);
            AudioAttributes attrs = new AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_NOTIFICATION_RINGTONE)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build();
            callChannel.setSound(ringtone, attrs);
            manager.createNotificationChannel(callChannel);
        }

        if (manager.getNotificationChannel(CHANNEL_ALERT) == null) {
            NotificationChannel alertChannel = new NotificationChannel(
                CHANNEL_ALERT,
                "Vii alerts",
                NotificationManager.IMPORTANCE_HIGH
            );
            alertChannel.setDescription("Push alerts and permission requests from desktop Vii");
            alertChannel.setLockscreenVisibility(Notification.VISIBILITY_PRIVATE);
            manager.createNotificationChannel(alertChannel);
        }
    }

    public static void saveToken(Context ctx, String token) {
        SharedPreferences prefs = ctx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        prefs.edit().putString(KEY_FCM_TOKEN, token).apply();
    }

    public static String loadToken(Context ctx) {
        SharedPreferences prefs = ctx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        return prefs.getString(KEY_FCM_TOKEN, null);
    }

    public static void cancelCallNotification(Context ctx) {
        NotificationManager manager = ctx.getSystemService(NotificationManager.class);
        if (manager != null) {
            manager.cancel(NOTIFICATION_ID_CALL);
        }
    }

    @Override
    public void onNewToken(@NonNull String token) {
        saveToken(this, token);
        ViiPushPlugin.notifyTokenUpdated(token);
    }

    @Override
    public void onMessageReceived(@NonNull RemoteMessage remoteMessage) {
        ensureChannels(this);
        Map<String, String> data = remoteMessage.getData();

        String type = valueOr(data.get("type"), "alert");
        String sessionId = valueOr(data.get("sessionId"), "");
        String callId = valueOr(data.get("callId"), "");
        String title = data.get("title");
        String body = data.get("body");
        if (remoteMessage.getNotification() != null) {
            if (title == null || title.isEmpty()) title = remoteMessage.getNotification().getTitle();
            if (body == null || body.isEmpty()) body = remoteMessage.getNotification().getBody();
        }
        title = valueOr(title, "Vii");
        body = valueOr(body, "");

        if ("cancel_call".equals(type)) {
            cancelCallNotification(this);
            return;
        }

        if ("call".equals(type)) {
            showIncomingCallNotification(title, body, sessionId, callId);
        } else {
            showAlertNotification(type, title, body, sessionId, callId);
        }

        ViiPushPlugin.notifyPushReceived(type, sessionId, callId, title, body);
    }

    private void showIncomingCallNotification(String title, String body, String sessionId, String callId) {
        NotificationManager manager = getSystemService(NotificationManager.class);
        if (manager == null) return;

        Intent answerIntent = buildLaunchIntent("call", "answer", sessionId, callId, title, body);
        PendingIntent answerPending = PendingIntent.getActivity(
            this,
            2101,
            answerIntent,
            PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE
        );

        Intent fullScreenIntent = buildLaunchIntent("call", "ring", sessionId, callId, title, body);
        PendingIntent fullScreenPending = PendingIntent.getActivity(
            this,
            2102,
            fullScreenIntent,
            PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE
        );

        Intent declineIntent = new Intent(this, ViiCallActionReceiver.class);
        declineIntent.setAction(ViiCallActionReceiver.ACTION_DECLINE_CALL);
        PendingIntent declinePending = PendingIntent.getBroadcast(
            this,
            2103,
            declineIntent,
            PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE
        );

        Person caller = new Person.Builder().setName(title).setImportant(true).build();

        NotificationCompat.Builder builder = new NotificationCompat.Builder(this, CHANNEL_INCOMING_CALL)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle(title)
            .setContentText(body.isEmpty() ? "Incoming call from Vii" : body)
            .setPriority(NotificationCompat.PRIORITY_MAX)
            .setCategory(NotificationCompat.CATEGORY_CALL)
            .setVisibility(NotificationCompat.VISIBILITY_PRIVATE)
            .setOngoing(true)
            .setAutoCancel(true)
            .setTimeoutAfter(CALL_RING_TIMEOUT_MS)
            .setContentIntent(answerPending)
            .setFullScreenIntent(fullScreenPending, true)
            .setStyle(NotificationCompat.CallStyle.forIncomingCall(caller, declinePending, answerPending));

        Notification notification = builder.build();
        notification.flags |= Notification.FLAG_INSISTENT;
        manager.notify(NOTIFICATION_ID_CALL, notification);
    }

    private void showAlertNotification(String type, String title, String body, String sessionId, String callId) {
        NotificationManager manager = getSystemService(NotificationManager.class);
        if (manager == null) return;

        Intent openIntent = buildLaunchIntent(type, "open", sessionId, callId, title, body);
        PendingIntent openPending = PendingIntent.getActivity(
            this,
            2201,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE
        );

        Notification notification = new NotificationCompat.Builder(this, CHANNEL_ALERT)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle(title)
            .setContentText(body.isEmpty() ? "Vii needs your attention" : body)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setCategory(NotificationCompat.CATEGORY_MESSAGE)
            .setVisibility(NotificationCompat.VISIBILITY_PRIVATE)
            .setAutoCancel(true)
            .setContentIntent(openPending)
            .build();

        manager.notify(NOTIFICATION_ID_ALERT, notification);
    }

    private Intent buildLaunchIntent(
        String type,
        String action,
        String sessionId,
        String callId,
        String title,
        String body
    ) {
        Intent intent = new Intent(this, MainActivity.class);
        intent.setFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        intent.putExtra(EXTRA_PUSH_TYPE, type);
        intent.putExtra(EXTRA_PUSH_ACTION, action);
        intent.putExtra(EXTRA_SESSION_ID, sessionId);
        intent.putExtra(EXTRA_CALL_ID, callId);
        intent.putExtra(EXTRA_TITLE, title);
        intent.putExtra(EXTRA_BODY, body);
        return intent;
    }

    private static String valueOr(String value, String fallback) {
        return (value != null && !value.isEmpty()) ? value : fallback;
    }
}
