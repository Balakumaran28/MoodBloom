"""90-second observation window controller for emotion-based audio feedback."""

import threading
import time
from collections import Counter
from typing import Any

from core.fusion_engine import FusedSignal, normalize_emotion_label
from services.audio_service import AudioService


EMOTION_AUDIO_MAP: dict[str, tuple[str | None, int]] = {
    "joy": (AudioService.SOUND_POSITIVE, 1),
    "love": (AudioService.SOUND_POSITIVE, 2),
    "sadness": (AudioService.SOUND_NEGATIVE, 1),
    "anger": (AudioService.SOUND_NEGATIVE, 2),
    "fear": (AudioService.SOUND_NEGATIVE, 3),
    "disgust": (AudioService.SOUND_NEGATIVE, 4),
    "surprise": (None, 0),
    "neutral": (None, 0),
}


class AudioFeedbackController:
    """Collects final fused emotions over 90-second windows and triggers mapped audio."""

    def __init__(
        self,
        audio_service: AudioService | None = None,
        window_seconds: float = 90.0,
        min_readings: int = 1,
        enabled: bool = True,
        volume: int = 50,
    ) -> None:
        self.audio_service = audio_service or AudioService()
        self.window_seconds = max(0.05, float(window_seconds))
        self.min_readings = max(1, int(min_readings))
        self._enabled = bool(enabled)
        self._volume = max(0, min(100, int(volume)))

        self._lock = threading.Lock()
        self._readings: list[str] = []
        self._active = False
        self._paused = False
        self._stop_event = threading.Event()
        self._timer_thread: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def volume(self) -> int:
        with self._lock:
            return self._volume

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._active

    @property
    def pending_readings_count(self) -> int:
        with self._lock:
            return len(self._readings)

    def set_preferences(self, *, enabled: bool | None = None, volume: int | None = None) -> None:
        with self._lock:
            if enabled is not None:
                self._enabled = bool(enabled)
            if volume is not None:
                self._volume = max(0, min(100, int(volume)))

    def start(self) -> None:
        """Reset the observation window and start a single 90-second timer thread."""
        self.stop()
        with self._lock:
            self._readings.clear()
            self._active = True
            self._paused = False
            self._stop_event.clear()
            self._timer_thread = threading.Thread(
                target=self._window_loop,
                name="MoodBloom-AudioWindow",
                daemon=True,
            )
            self._timer_thread.start()

    def pause(self) -> None:
        with self._lock:
            if self._active:
                self._paused = True

    def resume(self) -> None:
        with self._lock:
            if self._active:
                self._paused = False

    def stop(self) -> None:
        """Stop the observation timer, discard incomplete window readings, and stop audio."""
        with self._lock:
            self._active = False
            self._paused = False
            self._readings.clear()
            self._stop_event.set()
            thread = self._timer_thread
            self._timer_thread = None

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self.audio_service.stop()

    def on_user_logout(self) -> None:
        """Stop active session audio and clear pending readings when user signs out."""
        self.stop()

    def record_fused_signal(self, signal: FusedSignal | None) -> bool:
        """Record a valid final fused emotion reading into the active 90s window."""
        if signal is None or signal.status != "ok":
            return False
        emotion = normalize_emotion_label(signal.emotion)
        if emotion not in EMOTION_AUDIO_MAP:
            return False

        with self._lock:
            if not self._active or self._paused:
                return False
            self._readings.append(emotion)
            return True

    def evaluate_window(self) -> tuple[str | None, int]:
        """Snapshot and reset current window readings, compute dominant emotion, and play audio."""
        with self._lock:
            snapshot = list(self._readings)
            self._readings.clear()
            enabled = self._enabled
            volume = self._volume
            active = self._active

        if not active or len(snapshot) < self.min_readings:
            return None, 0

        counts = Counter(snapshot)
        top_count = max(counts.values())
        winners = [emo for emo, cnt in counts.items() if cnt == top_count]
        if len(winners) != 1:
            # Tie for highest occurrence -> do not play audio
            return None, 0

        dominant = winners[0]
        sound_type, repetitions = EMOTION_AUDIO_MAP.get(dominant, (None, 0))
        if sound_type is None or repetitions <= 0:
            return dominant, 0

        if enabled and volume > 0:
            self.audio_service.play_sequence(sound_type, repetitions=repetitions, volume=volume)
        return dominant, repetitions

    def test_positive_chime(self) -> None:
        """Play one positive chime immediately without altering the observation window."""
        vol = self.volume
        self.audio_service.play_sequence(
            AudioService.SOUND_POSITIVE,
            repetitions=1,
            volume=vol if vol > 0 else 50,
        )

    def test_negative_alert(self) -> None:
        """Play one negative alert immediately without altering the observation window."""
        vol = self.volume
        self.audio_service.play_sequence(
            AudioService.SOUND_NEGATIVE,
            repetitions=1,
            volume=vol if vol > 0 else 50,
        )

    def _window_loop(self) -> None:
        elapsed = 0.0
        step = min(0.25, self.window_seconds / 4.0)
        while not self._stop_event.is_set():
            time.sleep(step)
            if self._stop_event.is_set():
                return
            with self._lock:
                if not self._active:
                    return
                if self._paused:
                    continue
            elapsed += step
            if elapsed >= self.window_seconds:
                elapsed = 0.0
                self.evaluate_window()
