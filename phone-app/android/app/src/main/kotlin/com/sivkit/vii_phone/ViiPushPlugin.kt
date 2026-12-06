package com.sivkit.vii_phone

import android.Manifest
import android.content.Intent
import android.os.Build
import androidx.core.app.ActivityCompat
import com.google.firebase.FirebaseApp
import com.google.firebase.messaging.FirebaseMessaging
import com.sivkit.webview.SivkitCall
import com.sivkit.webview.SivkitHost
import com.sivkit.webview.SivkitPlugin
import java.lang.ref.WeakReference
import java.security.MessageDigest

/**
 * Native bridge for FCM token registration, notification permission, and push/call launch intents.
 */
class ViiPushPlugin : SivkitPlugin {
    override val name: String = "ViiPush"

    @Volatile
    private var host: SivkitHost? = null
    @Volatile
    private var destroyed = false
    private var pendingLaunch: Map<String, Any?>? = null

    override fun onAttach(host: SivkitHost) {
        this.host = host
        activeInstance = WeakReference(this)
        ViiMessagingService.ensureChannels(host.context)
        captureLaunchIntent(host.activity.intent, emitNow = false)
    }

    override fun onNewIntent(intent: Intent) {
        captureLaunchIntent(intent, emitNow = true)
    }

    override fun onDestroy() {
        destroyed = true
        if (activeInstance.get() === this) {
            activeInstance = WeakReference(null)
        }
        host = null
    }

    override fun handle(call: SivkitCall) {
        if (destroyed) {
            call.reject("push plugin destroyed")
            return
        }
        when (call.method) {
            "getStatus" -> getStatus(call)
            "register" -> register(call)
            "getPendingLaunch" -> getPendingLaunch(call)
            "dismissCall" -> dismissCall(call)
            else -> call.reject("Unknown ViiPush method: ${call.method}")
        }
    }

    private fun captureLaunchIntent(intent: Intent?, emitNow: Boolean) {
        if (intent == null) return
        val type = intent.getStringExtra(ViiMessagingService.EXTRA_PUSH_TYPE)
        if (type.isNullOrEmpty()) return

        // Reject spoofed notification extras sent to the exported MainActivity by external apps.
        val providedSecret = intent.getStringExtra(ViiMessagingService.EXTRA_LAUNCH_SECRET).orEmpty()
        val ctx = host?.context
        val expectedSecret = ctx?.let { ViiMessagingService.getOrCreateLaunchSecret(it) }.orEmpty()
        val secretValid = expectedSecret.isNotEmpty() && MessageDigest.isEqual(
            providedSecret.toByteArray(Charsets.UTF_8),
            expectedSecret.toByteArray(Charsets.UTF_8),
        )

        val action = intent.getStringExtra(ViiMessagingService.EXTRA_PUSH_ACTION) ?: "open"
        val sessionId = intent.getStringExtra(ViiMessagingService.EXTRA_SESSION_ID).orEmpty()
        val callId = intent.getStringExtra(ViiMessagingService.EXTRA_CALL_ID).orEmpty()
        val replyId = intent.getStringExtra(ViiMessagingService.EXTRA_REPLY_ID).orEmpty()
        val title = intent.getStringExtra(ViiMessagingService.EXTRA_TITLE).orEmpty()
        val body = intent.getStringExtra(ViiMessagingService.EXTRA_BODY).orEmpty()

        // Clear extras so a subsequent configuration change does not re-trigger the launch.
        intent.removeExtra(ViiMessagingService.EXTRA_LAUNCH_SECRET)
        intent.removeExtra(ViiMessagingService.EXTRA_PUSH_TYPE)
        intent.removeExtra(ViiMessagingService.EXTRA_PUSH_ACTION)
        intent.removeExtra(ViiMessagingService.EXTRA_SESSION_ID)
        intent.removeExtra(ViiMessagingService.EXTRA_CALL_ID)
        intent.removeExtra(ViiMessagingService.EXTRA_REPLY_ID)
        intent.removeExtra(ViiMessagingService.EXTRA_TITLE)
        intent.removeExtra(ViiMessagingService.EXTRA_BODY)

        if (!secretValid) return

        if (type == "call") {
            host?.context?.let { ViiMessagingService.cancelCallNotification(it) }
        }

        val payload = mapOf<String, Any?>(
            "type" to type,
            "action" to action,
            "sessionId" to sessionId,
            "callId" to callId,
            "replyId" to replyId,
            "title" to title,
            "body" to body,
        )

        // Always retain as pendingLaunch until JS explicitly consumes it via getPendingLaunch(),
        // so a transient bridge postMessage drop never loses a notification tap.
        synchronized(this) {
            pendingLaunch = payload
        }
        val currentHost = host
        if (emitNow && !destroyed && currentHost != null && currentHost.isBridgeReady) {
            currentHost.emit(name, "pushOpened", payload)
        }
    }

    private fun isFirebaseConfigured(currentHost: SivkitHost): Boolean {
        val ctx = currentHost.context
        return try {
            if (FirebaseApp.getApps(ctx).isNotEmpty()) true
            else FirebaseApp.initializeApp(ctx) != null
        } catch (_: Exception) {
            false
        }
    }

    private fun notificationPermissionString(currentHost: SivkitHost): String {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
            return "granted"
        }
        if (currentHost.hasPermission(Manifest.permission.POST_NOTIFICATIONS)) {
            return "granted"
        }
        if (!ViiMessagingService.wasNotificationPermissionRequested(currentHost.context)) {
            return "prompt"
        }
        return if (ActivityCompat.shouldShowRequestPermissionRationale(
                currentHost.activity,
                Manifest.permission.POST_NOTIFICATIONS,
            )
        ) {
            "prompt"
        } else {
            "denied"
        }
    }

    private fun getStatus(call: SivkitCall) {
        val currentHost = host ?: run {
            call.reject("push plugin not attached")
            return
        }
        val token = ViiMessagingService.loadToken(currentHost.context)
        call.resolve(
            mapOf(
                "configured" to isFirebaseConfigured(currentHost),
                "permission" to notificationPermissionString(currentHost),
                "token" to token,
            ),
        )
    }

    private fun register(call: SivkitCall) {
        val currentHost = host ?: run {
            call.reject("push plugin not attached")
            return
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            !currentHost.hasPermission(Manifest.permission.POST_NOTIFICATIONS)
        ) {
            ViiMessagingService.markNotificationPermissionRequested(currentHost.context)
            currentHost.requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS)) { _ ->
                if (destroyed) {
                    call.reject("push plugin destroyed")
                    return@requestPermissions
                }
                fetchFcmToken(currentHost, call)
            }
            return
        }
        fetchFcmToken(currentHost, call)
    }

    private fun fetchFcmToken(currentHost: SivkitHost, call: SivkitCall) {
        val permission = notificationPermissionString(currentHost)
        if (!isFirebaseConfigured(currentHost)) {
            call.resolve(
                mapOf(
                    "configured" to false,
                    "permission" to permission,
                    "token" to null,
                ),
            )
            return
        }

        val appContext = currentHost.context
        FirebaseMessaging.getInstance()
            .token
            .addOnCompleteListener { task ->
                if (!task.isSuccessful) {
                    val err = task.exception
                    call.reject(err?.message ?: "failed to fetch FCM token")
                    return@addOnCompleteListener
                }
                val token = task.result
                if (!token.isNullOrEmpty()) {
                    ViiMessagingService.saveToken(appContext, token)
                }
                call.resolve(
                    mapOf(
                        "configured" to true,
                        "permission" to permission,
                        "token" to token,
                    ),
                )
            }
    }

    private fun getPendingLaunch(call: SivkitCall) {
        val pending = synchronized(this) {
            val current = pendingLaunch
            pendingLaunch = null
            current
        }
        call.resolve(mapOf("pending" to pending))
    }

    private fun dismissCall(call: SivkitCall) {
        host?.context?.let { ViiMessagingService.cancelCallNotification(it) }
        call.resolve()
    }

    companion object {
        @Volatile
        private var activeInstance = WeakReference<ViiPushPlugin>(null)

        fun notifyTokenUpdated(token: String) {
            val instance = activeInstance.get() ?: return
            if (instance.destroyed) return
            instance.host?.emit(instance.name, "pushToken", mapOf("token" to token))
        }

        fun notifyPushReceived(
            type: String,
            sessionId: String,
            callId: String,
            replyId: String,
            title: String,
            body: String,
        ) {
            val instance = activeInstance.get() ?: return
            if (instance.destroyed) return
            instance.host?.emit(
                instance.name,
                "pushReceived",
                mapOf(
                    "type" to type,
                    "sessionId" to sessionId,
                    "callId" to callId,
                    "replyId" to replyId,
                    "title" to title,
                    "body" to body,
                ),
            )
        }
    }
}
