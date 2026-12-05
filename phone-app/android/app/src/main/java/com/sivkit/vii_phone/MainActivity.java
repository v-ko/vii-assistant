package com.sivkit.vii_phone;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(ViiVoicePlugin.class);
        registerPlugin(ViiPushPlugin.class);
        registerPlugin(ViiNavPlugin.class);
        super.onCreate(savedInstanceState);
    }
}
