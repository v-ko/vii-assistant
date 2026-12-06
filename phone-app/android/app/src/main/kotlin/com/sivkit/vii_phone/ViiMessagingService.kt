package com.sivkit.vii_phone

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.RingtoneManager
import android.net.Uri
import androidx.core.app.NotificationCompat
import androidx.core.app.Person
import com.google.firebase.messaging.FirebaseMessagingService
import com.google.firebase.messaging.RemoteMessage
import java.security.SecureRandom

/**
 * Receives high-priority FCM wakeups from desktop Vii even when the WebView is closed.
 * Supports ringing incoming calls ("call"), call cancellation ("cancel_call"), and regular alerts.
 */
class ViiMessagingService : FirebaseMessagingService() {

    override fun onNewToken(token: String) {
        saveToken(this, token)
        ViiPushPlugin.notifyTokenUpdated(token)
    }

    override fun onMessageReceived(remoteMessage: RemoteMessage) {
        ensureChannels(this)
        val data = remoteMessage.data

        val type = valueOr(data["type"], "alert")
        val sessionId = valueOr(data["sessionId"], "")
        val callId = valueOr(data["callId"], "")
        val replyId = valueOr(data["replyId"], "")
        var title = data["title"]
        var body = data["body"]
        remoteMessage.notification?.let { notif ->
            if (title.isNullOrEmpty()) title = notif.title
            if (body.isNullOrEmpty()) body = notif.body
        }
        val safeTitle = valueOr(title, "Vii")
        val safeBody = valueOr(body, "")

        if (type == "cancel_call") {
            cancelCallNotification(this)
            return
        }

        if (type == "call") {
            showIncomingCallNotification(safeTitle, safeBody, sessionId, callId, replyId)
        } else {
            showAlertNotification(type, safeTitle, safeBody, sessionId, callId, replyId)
        }

        ViiPushPlugin.notifyPushReceived(type, sessionId, callId, replyId, safeTitle, safeBody)
    }

    private fun showIncomingCallNotification(
        title: String,
        body: String,
        sessionId: String,
        callId: String,
        replyId: String,
    ) {
        val manager = getSystemService(NotificationManager::class.java) ?: return

        val answerIntent = buildLaunchIntent("call", "answer", sessionId, callId, replyId, title, body)
        val answerPending = PendingIntent.getActivity(
            this,
            2101,
            answerIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val fullScreenIntent = buildLaunchIntent("call", "ring", sessionId, callId, replyId, title, body)
        val fullScreenPending = PendingIntent.getActivity(
            this,
            2102,
            fullScreenIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val declineIntent = Intent(this, ViiCallActionReceiver::class.java).apply {
            action = ViiCallActionReceiver.ACTION_DECLINE_CALL
        }
        val declinePending = PendingIntent.getBroadcast(
            this,
            2103,
            declineIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val caller = Person.Builder().setName(title).setImportant(true).build()

        val notification = NotificationCompat.Builder(this, CHANNEL_INCOMING_CALL)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle(title)
            .setContentText(body.ifEmpty { "Incoming call from Vii" })
            .setPriority(NotificationCompat.PRIORITY_MAX)
            .setCategory(NotificationCompat.CATEGORY_CALL)
            .setVisibility(NotificationCompat.VISIBILITY_PRIVATE)
            .setOngoing(true)
            .setAutoCancel(true)
            .setTimeoutAfter(CALL_RING_TIMEOUT_MS)
            .setContentIntent(answerPending)
            .setFullScreenIntent(fullScreenPending, true)
            .setStyle(NotificationCompat.CallStyle.forIncomingCall(caller, declinePending, answerPending))
            .build()

        notification.flags = notification.flags or Notification.FLAG_INSISTENT
        manager.notify(NOTIFICATION_ID_CALL, notification)
    }

    private fun showAlertNotification(
        type: String,
        title: String,
        body: String,
        sessionId: String,
        callId: String,
        replyId: String,
    ) {
        val manager = getSystemService(NotificationManager::class.java) ?: return

        // Use the full sessionId as the Android notification tag AND a session-specific data URI
        // on the Intent so concurrent chats never collide on notification slot or PendingIntent identity.
        val openIntent = buildLaunchIntent(type, "open", sessionId, callId, replyId, title, body)
        val openPending = PendingIntent.getActivity(
            this,
            NOTIFICATION_ID_ALERT,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val displayBody = body.ifEmpty { "Vii needs your attention" }
        val builder = NotificationCompat.Builder(this, CHANNEL_ALERT)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle(title)
            .setContentText(displayBody)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setCategory(NotificationCompat.CATEGORY_MESSAGE)
            .setVisibility(NotificationCompat.VISIBILITY_PRIVATE)
            .setAutoCancel(true)
            .setContentIntent(openPending)
        if (body.isNotEmpty()) {
            builder.setStyle(NotificationCompat.BigTextStyle().bigText(displayBody))
        }

        val tag = sessionId.ifEmpty { null }
        manager.notify(tag, NOTIFICATION_ID_ALERT, builder.build())
    }

    private fun buildLaunchIntent(
        type: String,
        action: String,
        sessionId: String,
        callId: String,
        replyId: String,
        title: String,
        body: String,
    ): Intent = Intent(this, MainActivity::class.java).apply {
        flags = Intent.FLAG_ACTIVITY_NEW_TASK or
            Intent.FLAG_ACTIVITY_SINGLE_TOP or
            Intent.FLAG_ACTIVITY_CLEAR_TOP
        // Distinct data URI guarantees Intent.filterEquals() differentiates sessions without hash collisions.
        data = Uri.Builder()
            .scheme("vii")
            .authority("push")
            .appendPath(type)
            .appendPath(action)
            .appendPath(sessionId.ifEmpty { "default" })
            .build()
        putExtra(EXTRA_LAUNCH_SECRET, getOrCreateLaunchSecret(this@ViiMessagingService))
        putExtra(EXTRA_PUSH_TYPE, type)
        putExtra(EXTRA_PUSH_ACTION, action)
        putExtra(EXTRA_SESSION_ID, sessionId)
        putExtra(EXTRA_CALL_ID, callId)
        putExtra(EXTRA_REPLY_ID, replyId)
        putExtra(EXTRA_TITLE, title)
        putExtra(EXTRA_BODY, body)
    }

    companion object {
        const val PREFS_NAME = "vii_push"
        const val KEY_FCM_TOKEN = "fcm_token"
        private const val KEY_NOTIFICATIONS_REQUESTED = "notifications_requested"
        private const val KEY_LAUNCH_SECRET = "launch_secret"

        const val CHANNEL_INCOMING_CALL = "vii_incoming_call"
        const val CHANNEL_ALERT = "vii_push_alert"

        const val NOTIFICATION_ID_CALL = 2001
        const val NOTIFICATION_ID_ALERT = 2002
        private const val CALL_RING_TIMEOUT_MS = 45_000L

        const val EXTRA_LAUNCH_SECRET = "vii_launch_secret"
        const val EXTRA_PUSH_TYPE = "vii_push_type"
        const val EXTRA_PUSH_ACTION = "vii_push_action"
        const val EXTRA_SESSION_ID = "vii_session_id"
        const val EXTRA_CALL_ID = "vii_call_id"
        const val EXTRA_REPLY_ID = "vii_reply_id"
        const val EXTRA_TITLE = "vii_push_title"
        const val EXTRA_BODY = "vii_push_body"

        fun getOrCreateLaunchSecret(ctx: Context): String {
            val prefs = ctx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            val existing = prefs.getString(KEY_LAUNCH_SECRET, null)
            if (!existing.isNullOrEmpty()) return existing
            val bytes = ByteArray(24)
            SecureRandom().nextBytes(bytes)
            val created = bytes.joinToString("") { "%02x".format(it) }
            prefs.edit().putString(KEY_LAUNCH_SECRET, created).apply()
            return created
        }

        fun ensureChannels(ctx: Context) {
            val manager = ctx.getSystemService(NotificationManager::class.java) ?: return

            if (manager.getNotificationChannel(CHANNEL_INCOMING_CALL) == null) {
                val callChannel = NotificationChannel(
                    CHANNEL_INCOMING_CALL,
                    "Incoming Vii calls",
                    NotificationManager.IMPORTANCE_HIGH,
                ).apply {
                    description = "Ringing incoming calls from desktop Vii"
                    lockscreenVisibility = Notification.VISIBILITY_PRIVATE
                    enableVibration(true)
                    vibrationPattern = longArrayOf(0, 800, 600, 800)
                    val ringtone = RingtoneManager.getDefaultUri(RingtoneManager.TYPE_RINGTONE)
                    val attrs = AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_NOTIFICATION_RINGTONE)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                        .build()
                    setSound(ringtone, attrs)
                }
                manager.createNotificationChannel(callChannel)
            }

            if (manager.getNotificationChannel(CHANNEL_ALERT) == null) {
                val alertChannel = NotificationChannel(
                    CHANNEL_ALERT,
                    "Vii alerts",
                    NotificationManager.IMPORTANCE_HIGH,
                ).apply {
                    description = "Push alerts and permission requests from desktop Vii"
                    lockscreenVisibility = Notification.VISIBILITY_PRIVATE
                }
                manager.createNotificationChannel(alertChannel)
            }
        }

        fun saveToken(ctx: Context, token: String) {
            ctx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_FCM_TOKEN, token)
                .apply()
        }

        fun loadToken(ctx: Context): String? =
            ctx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .getString(KEY_FCM_TOKEN, null)

        fun markNotificationPermissionRequested(ctx: Context) {
            ctx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_NOTIFICATIONS_REQUESTED, true)
                .apply()
        }

        fun wasNotificationPermissionRequested(ctx: Context): Boolean =
            ctx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .getBoolean(KEY_NOTIFICATIONS_REQUESTED, false)

        fun cancelCallNotification(ctx: Context) {
            ctx.getSystemService(NotificationManager::class.java)?.cancel(NOTIFICATION_ID_CALL)
        }

        private fun valueOr(value: String?, fallback: String): String =
            if (!value.isNullOrEmpty()) value else fallback
    }
}
