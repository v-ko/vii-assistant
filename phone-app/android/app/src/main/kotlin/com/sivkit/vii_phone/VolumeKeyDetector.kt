package com.sivkit.vii_phone

/**
 * Pure, testable hardware volume-key gesture detector for both foreground Activity
 * [android.view.KeyEvent] streams and background/lock-screen [android.media.VolumeProvider]
 * relative volume adjustments.
 *
 * Separates short taps (voice controls) from holds (normal media volume escape hatch)
 * across both standard AOSP builds (which send `direction == 0` on key-up) and OEM builds
 * that omit the trailing `0`.
 */
class VolumeKeyDetector(
    private val clockMs: () -> Long,
    private val schedule: (delayMs: Long, action: () -> Unit) -> Cancelable,
    private val callbacks: Callbacks,
) {
    fun interface Cancelable {
        fun cancel()
    }

    interface Callbacks {
        fun onShortTap(direction: Int, source: String)
        fun onAdjustVolume(direction: Int)
    }

    private var activityActiveDir = 0
    private var activityLongPressFired = false
    private var activityLongPressTask: Cancelable? = null

    private var mediaActiveDir = 0
    private var mediaPressDownAtMs = 0L
    private var mediaHoldFired = false
    private var mediaTapFallbackTask: Cancelable? = null
    private var mediaHoldReleaseTask: Cancelable? = null

    fun onActivityKeyDown(direction: Int, repeatCount: Int) {
        val normDir = normalizeDir(direction) ?: return
        if (repeatCount == 0) {
            cancelActivityPress()
            activityActiveDir = normDir
            activityLongPressFired = false
            activityLongPressTask = schedule(ACTIVITY_LONG_PRESS_MS) {
                activityLongPressTask = null
                if (activityActiveDir == normDir) {
                    activityLongPressFired = true
                    callbacks.onAdjustVolume(normDir)
                }
            }
        } else if (activityLongPressFired && activityActiveDir == normDir) {
            callbacks.onAdjustVolume(normDir)
        }
    }

    fun onActivityKeyUp(direction: Int) {
        val normDir = normalizeDir(direction) ?: return
        if (activityActiveDir != normDir) return
        val shouldEmit = !activityLongPressFired
        cancelActivityPress()
        if (shouldEmit) {
            callbacks.onShortTap(normDir, SOURCE_ACTIVITY)
        }
    }

    fun cancelActivityPress() {
        activityLongPressTask?.cancel()
        activityLongPressTask = null
        activityActiveDir = 0
        activityLongPressFired = false
    }

    fun onMediaVolumeAdjust(direction: Int) {
        if (direction == 0) {
            mediaTapFallbackTask?.cancel()
            mediaTapFallbackTask = null
            mediaHoldReleaseTask?.cancel()
            mediaHoldReleaseTask = null
            val activeDir = mediaActiveDir
            val held = mediaHoldFired
            mediaActiveDir = 0
            mediaHoldFired = false
            mediaPressDownAtMs = 0L
            if (!held && activeDir != 0) {
                callbacks.onShortTap(activeDir, SOURCE_MEDIA_SESSION)
            }
            return
        }

        val normDir = normalizeDir(direction) ?: return
        val now = clockMs()

        if (mediaActiveDir == 0) {
            startMediaPress(normDir, now)
            return
        }

        if (mediaActiveDir == normDir) {
            if (mediaHoldFired) {
                callbacks.onAdjustVolume(normDir)
                scheduleMediaHoldReleaseWatchdog()
                return
            }
            val elapsed = now - mediaPressDownAtMs
            if (elapsed < MEDIA_REPEAT_MIN_MS) {
                // Rapid second press before OS key-repeat delay (~400ms):
                // OEM omitted direction=0 on key-up, so this is a double-tap, not a hold.
                cancelMediaPress()
                callbacks.onShortTap(normDir, SOURCE_MEDIA_SESSION)
                callbacks.onShortTap(normDir, SOURCE_MEDIA_SESSION)
            } else {
                // OS key repeat after initial delay -> transition into volume-adjust hold mode.
                mediaTapFallbackTask?.cancel()
                mediaTapFallbackTask = null
                mediaHoldFired = true
                callbacks.onAdjustVolume(normDir)
                scheduleMediaHoldReleaseWatchdog()
            }
            return
        }

        // Direction switched without an intervening direction=0.
        val prevDir = mediaActiveDir
        val prevHeld = mediaHoldFired
        val prevElapsed = now - mediaPressDownAtMs
        cancelMediaPress()
        if (!prevHeld && prevElapsed < MEDIA_REPEAT_MIN_MS) {
            callbacks.onShortTap(prevDir, SOURCE_MEDIA_SESSION)
        }
        startMediaPress(normDir, now)
    }

    fun cancelMediaPress() {
        mediaTapFallbackTask?.cancel()
        mediaTapFallbackTask = null
        mediaHoldReleaseTask?.cancel()
        mediaHoldReleaseTask = null
        mediaActiveDir = 0
        mediaHoldFired = false
        mediaPressDownAtMs = 0L
    }

    fun reset() {
        cancelActivityPress()
        cancelMediaPress()
    }

    private fun startMediaPress(normDir: Int, nowMs: Long) {
        mediaActiveDir = normDir
        mediaPressDownAtMs = nowMs
        mediaHoldFired = false
        mediaTapFallbackTask?.cancel()
        mediaTapFallbackTask = schedule(MEDIA_TAP_FALLBACK_MS) {
            mediaTapFallbackTask = null
            if (mediaActiveDir == normDir && !mediaHoldFired) {
                mediaActiveDir = 0
                mediaPressDownAtMs = 0L
                callbacks.onShortTap(normDir, SOURCE_MEDIA_SESSION)
            }
        }
    }

    private fun scheduleMediaHoldReleaseWatchdog() {
        mediaHoldReleaseTask?.cancel()
        mediaHoldReleaseTask = schedule(MEDIA_HOLD_RELEASE_TIMEOUT_MS) {
            mediaHoldReleaseTask = null
            mediaActiveDir = 0
            mediaHoldFired = false
            mediaPressDownAtMs = 0L
        }
    }

    private fun normalizeDir(direction: Int): Int? = when {
        direction > 0 -> DIR_UP
        direction < 0 -> DIR_DOWN
        else -> null
    }

    companion object {
        const val DIR_UP = 1
        const val DIR_DOWN = -1
        const val SOURCE_ACTIVITY = "activity"
        const val SOURCE_MEDIA_SESSION = "mediaSession"

        const val ACTIVITY_LONG_PRESS_MS = 500L
        const val MEDIA_REPEAT_MIN_MS = 350L
        const val MEDIA_TAP_FALLBACK_MS = 560L
        const val MEDIA_HOLD_RELEASE_TIMEOUT_MS = 260L
    }
}
