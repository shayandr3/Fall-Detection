"""
Alert manager — audible alarm with cooldown.

When the detector confirms a fall, this fires an audio alert. Two jobs:

* **Make a sound** without blocking the video loop — playback runs on a daemon
  thread so the camera never stutters.
* **Avoid spam** — once an alert plays, a cooldown suppresses repeats while the
  same person stays on the ground (the detector latches per-event, and this adds
  a wall-clock cooldown on top so even repeated events can't machine-gun).

Audio backend is best-effort: it tries ``pygame`` (plays an mp3/wav if present),
then ``sounddevice`` (synthesises a beep), and finally falls back to a console
bell. Missing audio hardware must never crash the monitor.
"""

from __future__ import annotations

import threading
import time

from core import constants as C


class AlertManager:
    def __init__(
        self,
        cooldown_seconds: int = C.DEFAULT_ALERT_COOLDOWN,
        audio_enabled: bool = True,
        sound_path: str | None = None,
    ):
        self.cooldown_seconds = cooldown_seconds
        self.audio_enabled = audio_enabled
        self.sound_path = sound_path
        self._last_alert_time: float = 0.0
        self._lock = threading.Lock()
        self._backend = self._init_backend()

    # ------------------------------------------------------------------ #
    def _init_backend(self) -> str:
        """Pick an audio backend once, up front."""
        if not self.audio_enabled:
            return "none"
        try:
            import pygame  # noqa: F401
            return "pygame"
        except Exception:
            pass
        try:
            import sounddevice  # noqa: F401
            import numpy  # noqa: F401
            return "sounddevice"
        except Exception:
            return "bell"

    # ------------------------------------------------------------------ #
    def update_config(self, cooldown_seconds: int | None = None,
                      audio_enabled: bool | None = None) -> None:
        if cooldown_seconds is not None:
            self.cooldown_seconds = cooldown_seconds
        if audio_enabled is not None:
            self.audio_enabled = audio_enabled

    def _in_cooldown(self, now: float) -> bool:
        return (now - self._last_alert_time) < self.cooldown_seconds

    # ------------------------------------------------------------------ #
    def trigger(self, confidence: float = 0.0) -> bool:
        """Fire an alert if not in cooldown. Returns True if it actually fired.

        Non-blocking: the sound plays on a background thread.
        """
        now = time.monotonic()
        with self._lock:
            if self._in_cooldown(now):
                return False
            self._last_alert_time = now

        print(f"\a[ALERT] Fall detected! (confidence {confidence:.1f}%)")
        if self.audio_enabled and self._backend != "none":
            threading.Thread(target=self._play_sound, daemon=True).start()
        return True

    # ------------------------------------------------------------------ #
    def _play_sound(self) -> None:
        """Play the alarm using whichever backend was selected."""
        try:
            if self._backend == "pygame" and self.sound_path:
                import pygame
                pygame.mixer.init()
                pygame.mixer.music.load(self.sound_path)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
            elif self._backend == "sounddevice" or (
                self._backend == "pygame" and not self.sound_path
            ):
                self._beep()
            else:
                # Console bell fallback.
                print("\a", end="", flush=True)
        except Exception as exc:  # never let audio crash the monitor
            print(f"[AlertManager] audio failed ({exc}); using console bell.")
            print("\a", end="", flush=True)

    def _beep(self, freq: float = 880.0, duration: float = 0.6) -> None:
        """Synthesize a simple sine-wave beep via sounddevice."""
        import numpy as np
        import sounddevice as sd

        sr = 44100
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        wave = 0.4 * np.sin(2 * np.pi * freq * t).astype(np.float32)
        # Three short pulses to sound like an alarm.
        gap = np.zeros(int(sr * 0.12), dtype=np.float32)
        signal = np.concatenate([wave, gap, wave, gap, wave])
        sd.play(signal, sr)
        sd.wait()
