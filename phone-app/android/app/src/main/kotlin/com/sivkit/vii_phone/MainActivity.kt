package com.sivkit.vii_phone

import android.view.KeyEvent
import com.sivkit.webview.SivkitPlugin
import com.sivkit.webview.SivkitWebActivity

/**
 * Android WebView host for Vii Phone built on [SivkitWebActivity].
 *
 * Serves bundled web assets on `https://localhost/` (preserving existing pairing
 * credentials in localStorage across upgrades) and attaches Vii's voice and push plugins.
 */
class MainActivity : SivkitWebActivity() {
    private val voicePlugin = ViiVoicePlugin()

    override fun createPlugins(): List<SivkitPlugin> = listOf(
        voicePlugin,
        ViiPushPlugin(),
    )

    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        if (voicePlugin.handleKeyEvent(event)) {
            return true
        }
        return super.dispatchKeyEvent(event)
    }
}
