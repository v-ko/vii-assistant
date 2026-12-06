package com.sivkit.vii_phone

import com.sivkit.webview.SivkitPlugin
import com.sivkit.webview.SivkitWebActivity

/**
 * Android WebView host for Vii Phone built on [SivkitWebActivity].
 *
 * Serves bundled web assets on `https://localhost/` (preserving existing pairing
 * credentials in localStorage across upgrades) and attaches Vii's voice and push plugins.
 */
class MainActivity : SivkitWebActivity() {
    override fun createPlugins(): List<SivkitPlugin> = listOf(
        ViiVoicePlugin(),
        ViiPushPlugin(),
    )
}
