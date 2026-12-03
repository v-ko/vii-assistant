package com.sivkit.vii_phone;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;

// Handles non-UI notification actions (such as declining an incoming Vii call from the shade).
public class ViiCallActionReceiver extends BroadcastReceiver {
    public static final String ACTION_DECLINE_CALL = "com.sivkit.vii_phone.ACTION_DECLINE_CALL";

    @Override
    public void onReceive(Context context, Intent intent) {
        if (intent == null) return;
        if (ACTION_DECLINE_CALL.equals(intent.getAction())) {
            ViiMessagingService.cancelCallNotification(context);
        }
    }
}
