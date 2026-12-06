package com.sivkit.vii_phone

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent

/**
 * Handles non-UI notification actions (such as declining an incoming Vii call from the shade).
 */
class ViiCallActionReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent?) {
        if (intent?.action == ACTION_DECLINE_CALL) {
            ViiMessagingService.cancelCallNotification(context)
        }
    }

    companion object {
        const val ACTION_DECLINE_CALL = "com.sivkit.vii_phone.ACTION_DECLINE_CALL"
    }
}
