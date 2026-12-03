package com.sivkit.vii_phone;

import android.content.Intent;
import android.os.Build;
import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(ViiVoicePlugin.class);
        registerPlugin(ViiPushPlugin.class);
        super.onCreate(savedInstanceState);
        applyCallWakeFlags(getIntent());
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        applyCallWakeFlags(intent);
    }

    private void applyCallWakeFlags(Intent intent) {
        if (intent == null) return;
        if ("call".equals(intent.getStringExtra(ViiMessagingService.EXTRA_PUSH_TYPE))) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                setShowWhenLocked(true);
                setTurnScreenOn(true);
            }
        }
    }
}
