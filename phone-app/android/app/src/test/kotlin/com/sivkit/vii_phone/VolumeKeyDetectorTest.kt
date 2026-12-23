package com.sivkit.vii_phone

import org.junit.Assert.assertEquals
import org.junit.Test

class VolumeKeyDetectorTest {

    private class Harness {
        var nowMs = 0L
        val events = mutableListOf<String>()

        private data class Task(val runAt: Long, var cancelled: Boolean = false, val action: () -> Unit)
        private val tasks = mutableListOf<Task>()

        val detector = VolumeKeyDetector(
            clockMs = { nowMs },
            schedule = { delayMs, action ->
                val task = Task(nowMs + delayMs, false, action)
                tasks.add(task)
                VolumeKeyDetector.Cancelable { task.cancelled = true }
            },
            callbacks = object : VolumeKeyDetector.Callbacks {
                override fun onShortTap(direction: Int, source: String) {
                    events.add("tap:${if (direction > 0) "up" else "down"}:$source")
                }

                override fun onAdjustVolume(direction: Int) {
                    events.add("vol:${if (direction > 0) "up" else "down"}")
                }
            },
        )

        fun advanceTo(targetMs: Long) {
            while (true) {
                val next = tasks
                    .filter { !it.cancelled && it.runAt <= targetMs }
                    .minByOrNull { it.runAt }
                    ?: break
                tasks.remove(next)
                nowMs = next.runAt
                next.action()
            }
            nowMs = targetMs
        }
    }

    @Test
    fun activityShortTapAndLongPressEscapeHatch() {
        val h = Harness()

        // Short tap Vol Up -> emits tap immediately on key up
        h.detector.onActivityKeyDown(VolumeKeyDetector.DIR_UP, repeatCount = 0)
        h.advanceTo(120)
        h.detector.onActivityKeyUp(VolumeKeyDetector.DIR_UP)
        assertEquals(listOf("tap:up:activity"), h.events)

        // Hold Vol Down past ACTIVITY_LONG_PRESS_MS -> adjusts media volume and suppresses tap on release
        h.events.clear()
        h.detector.onActivityKeyDown(VolumeKeyDetector.DIR_DOWN, repeatCount = 0)
        h.advanceTo(520)
        h.detector.onActivityKeyDown(VolumeKeyDetector.DIR_DOWN, repeatCount = 1)
        h.advanceTo(620)
        assertEquals(listOf("vol:down"), h.events)
        h.detector.onActivityKeyDown(VolumeKeyDetector.DIR_DOWN, repeatCount = 2)
        h.detector.onActivityKeyUp(VolumeKeyDetector.DIR_DOWN)
        assertEquals(listOf("vol:down", "vol:down"), h.events)
    }

    @Test
    fun activityCrossKeyCancelsPreviousPressCleanly() {
        val h = Harness()
        h.detector.onActivityKeyDown(VolumeKeyDetector.DIR_UP, repeatCount = 0)
        h.advanceTo(100)
        h.detector.onActivityKeyDown(VolumeKeyDetector.DIR_DOWN, repeatCount = 0)
        h.advanceTo(150)
        // Releasing the earlier Vol Up key must not emit a tap
        h.detector.onActivityKeyUp(VolumeKeyDetector.DIR_UP)
        assertEquals(emptyList<String>(), h.events)
        // Releasing Vol Down emits its tap
        h.detector.onActivityKeyUp(VolumeKeyDetector.DIR_DOWN)
        assertEquals(listOf("tap:down:activity"), h.events)
    }

    @Test
    fun mediaSessionAospTapDoubleTapAndHold() {
        val h = Harness()

        // 1. Short tap with trailing direction=0 emits immediately on release
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_UP)
        h.advanceTo(80)
        h.detector.onMediaVolumeAdjust(0)
        assertEquals(listOf("tap:up:mediaSession"), h.events)

        // 2. Rapid double-tap Vol Down emits two taps with zero delay
        h.events.clear()
        h.advanceTo(200)
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_DOWN)
        h.advanceTo(260)
        h.detector.onMediaVolumeAdjust(0)
        h.advanceTo(380)
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_DOWN)
        h.advanceTo(440)
        h.detector.onMediaVolumeAdjust(0)
        assertEquals(listOf("tap:down:mediaSession", "tap:down:mediaSession"), h.events)

        // 3. Hold Vol Up: OS repeat at 400ms (> MEDIA_REPEAT_MIN_MS, < MEDIA_TAP_FALLBACK_MS)
        //    must enter volume hold mode without false-firing a tap!
        h.events.clear()
        h.advanceTo(1000)
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_UP)
        h.advanceTo(1400)
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_UP)
        h.advanceTo(1450)
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_UP)
        h.advanceTo(1600)
        h.detector.onMediaVolumeAdjust(0)
        assertEquals(listOf("vol:up", "vol:up"), h.events)
    }

    @Test
    fun mediaSessionNoZeroDirectionHandlesSingleTapDoubleTapHoldAndRecovery() {
        val h = Harness()

        // 1. Single tap without direction=0 fires via fallback
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_UP)
        h.advanceTo(600)
        assertEquals(listOf("tap:up:mediaSession"), h.events)

        // 2. Rapid double-tap Vol Down (< MEDIA_REPEAT_MIN_MS) without direction=0 emits both taps immediately
        h.events.clear()
        h.advanceTo(1000)
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_DOWN)
        h.advanceTo(1200)
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_DOWN)
        assertEquals(listOf("tap:down:mediaSession", "tap:down:mediaSession"), h.events)

        // 3. Hold without direction=0 adjusts volume and auto-resets via watchdog so next tap works
        h.events.clear()
        h.advanceTo(2000)
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_DOWN)
        h.advanceTo(2410)
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_DOWN)
        h.advanceTo(2460)
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_DOWN)
        assertEquals(listOf("vol:down", "vol:down"), h.events)

        // Wait past hold-release watchdog (260ms) -> state must reset cleanly
        h.advanceTo(2800)
        h.events.clear()
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_UP)
        h.advanceTo(3400)
        assertEquals(listOf("tap:up:mediaSession"), h.events)
    }

    @Test
    fun mediaSessionDirectionSwitchWithoutZeroFlushesShortTap() {
        val h = Harness()
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_DOWN)
        h.advanceTo(180)
        h.detector.onMediaVolumeAdjust(VolumeKeyDetector.DIR_UP)
        assertEquals(listOf("tap:down:mediaSession"), h.events)
        h.advanceTo(800)
        assertEquals(listOf("tap:down:mediaSession", "tap:up:mediaSession"), h.events)
    }
}
