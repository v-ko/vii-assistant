package com.sivkit.vii_phone

import android.Manifest
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat

/**
 * Keeps the WebView and WebRTC data channel alive while an agent session is active,
 * optionally holding a partial CPU wake lock during active voice/walking sessions.
 */
class ViiSessionService : Service() {

    private var cpuWakeLock: PowerManager.WakeLock? = null
    private var wifiWakeLock: WifiManager.WifiLock? = null

    override fun onCreate() {
        super.onCreate()
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Active Vii session",
            NotificationManager.IMPORTANCE_LOW,
        )
        getSystemService(NotificationManager::class.java)?.createNotificationChannel(channel)

        val power = getSystemService(Context.POWER_SERVICE) as? PowerManager
        cpuWakeLock = power?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "vii:session-cpu")?.apply {
            setReferenceCounted(false)
        }
        val wifi = applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
        if (wifi != null) {
            val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                WifiManager.WIFI_MODE_FULL_LOW_LATENCY
            } else {
                @Suppress("DEPRECATION")
                WifiManager.WIFI_MODE_FULL_HIGH_PERF
            }
            wifiWakeLock = try {
                wifi.createWifiLock(mode, "vii:session-wifi").apply {
                    setReferenceCounted(false)
                }
            } catch (e: Exception) {
                Log.w(TAG, "Failed to create WifiLock: ${e.message}")
                null
            }
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val title = intent?.getStringExtra(EXTRA_TITLE)
        val text = if (!title.isNullOrEmpty()) title else "Connected to desktop"
        val holdWakeLock = intent?.getBooleanExtra(EXTRA_HOLD_WAKE_LOCK, false) ?: false

        val openIntent = Intent(this, MainActivity::class.java).apply {
            this.flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val contentIntent = PendingIntent.getActivity(
            this,
            0,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val notification = NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Vii session active")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .setContentIntent(contentIntent)
            .build()

        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                var types = ServiceInfo.FOREGROUND_SERVICE_TYPE_REMOTE_MESSAGING or
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK
                if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
                    PackageManager.PERMISSION_GRANTED
                ) {
                    types = types or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
                }
                startForeground(NOTIFICATION_ID, notification, types)
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            updateWakeLock(holdWakeLock)
        } catch (e: RuntimeException) {
            Log.w(TAG, "Failed to start foreground session service: ${e.message}", e)
            releaseWakeLock()
            stopSelf()
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        releaseWakeLock()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun updateWakeLock(hold: Boolean) {
        if (hold) {
            // Bounded safety timeout refreshed whenever session state updates; released on stop/destroy.
            cpuWakeLock?.acquire(WAKE_LOCK_TIMEOUT_MS)
            val wifiLock = wifiWakeLock
            if (wifiLock != null && !wifiLock.isHeld) {
                try {
                    wifiLock.acquire()
                } catch (e: RuntimeException) {
                    Log.w(TAG, "Failed to acquire WifiLock: ${e.message}")
                }
            }
        } else {
            releaseWakeLock()
        }
    }

    private fun releaseWakeLock() {
        val lock = cpuWakeLock
        if (lock != null && lock.isHeld) {
            try {
                lock.release()
            } catch (_: RuntimeException) {}
        }
        val wifiLock = wifiWakeLock
        if (wifiLock != null && wifiLock.isHeld) {
            try {
                wifiLock.release()
            } catch (_: RuntimeException) {}
        }
    }

    companion object {
        private const val TAG = "ViiSessionService"
        const val EXTRA_TITLE = "title"
        const val EXTRA_HOLD_WAKE_LOCK = "hold_wake_lock"
        private const val CHANNEL_ID = "vii_active_session"
        private const val NOTIFICATION_ID = 1001
        private const val WAKE_LOCK_TIMEOUT_MS = 4L * 60L * 60L * 1000L
    }
}
