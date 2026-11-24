package org.misli.vii_phone_capacitor;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(ViiVoicePlugin.class);
        super.onCreate(savedInstanceState);
    }
}
