package com.sivkit.vii_phone;

import androidx.activity.OnBackPressedCallback;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

// Routes Android system back button/gesture into the WebView when an in-app screen is open,
// and falls back to normal Android back behavior at the root screen (preserving predictive back).
@CapacitorPlugin(name = "ViiNav")
public class ViiNavPlugin extends Plugin {
    private OnBackPressedCallback backCallback;

    @Override
    public void load() {
        if (getActivity() == null) return;
        getActivity().runOnUiThread(() -> {
            backCallback = new OnBackPressedCallback(false) {
                @Override
                public void handleOnBackPressed() {
                    notifyListeners("backButton", new JSObject());
                }
            };
            getActivity().getOnBackPressedDispatcher().addCallback(getActivity(), backCallback);
        });
    }

    @PluginMethod
    public void setCanGoBack(PluginCall call) {
        boolean enabled = Boolean.TRUE.equals(call.getBoolean("enabled", false));
        if (getActivity() != null) {
            getActivity().runOnUiThread(() -> {
                if (backCallback != null) backCallback.setEnabled(enabled);
            });
        }
        call.resolve();
    }

    @Override
    protected void handleOnDestroy() {
        if (getActivity() != null) {
            getActivity().runOnUiThread(() -> {
                if (backCallback != null) {
                    backCallback.remove();
                    backCallback = null;
                }
            });
        }
    }
}
