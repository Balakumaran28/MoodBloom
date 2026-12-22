"""Programmatic audio generation and non-blocking playback service for MoodBloom."""

import io
import threading
import wave
from typing import Callable

import numpy as np


SAMPLE_RATE = 44100
REPETITION_GAP_SECONDS = 0.300


def _envelope(length: int, sample_rate: int, attack_ms: float = 12.0, decay_ms: float = 35.0) -> np.ndarray:
    """Create a smooth cosine attack and release envelope to prevent clicks."""
    env = np.ones(length, dtype=np.float32)
    attack_n = min(length // 2, max(1, int(sample_rate * attack_ms / 1000.0)))
    decay_n = min(length // 2, max(1, int(sample_rate * decay_ms / 1000.0)))
    env[:attack_n] = 0.5 * (1.0 - np.cos(np.pi * np.arange(attack_n) / attack_n))
    env[-decay_n:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(decay_n) / decay_n))
    return env


def _tone(
    freq_hz: float,
    duration_ms: float,
    sample_rate: int = SAMPLE_RATE,
    harmonic_gain: float = 0.12,
    attack_ms: float = 12.0,
    decay_ms: float = 35.0,
) -> np.ndarray:
    n = max(1, int(sample_rate * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float32) / sample_rate
    wave_sig = np.sin(2.0 * np.pi * freq_hz * t)
    if harmonic_gain > 0:
        wave_sig = wave_sig + harmonic_gain * np.sin(2.0 * np.pi * (freq_hz * 2.0) * t)
        wave_sig = wave_sig / (1.0 + harmonic_gain)
    return (wave_sig * _envelope(n, sample_rate, attack_ms=attack_ms, decay_ms=decay_ms)).astype(np.float32)


def _silence(duration_ms: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    return np.zeros(max(1, int(sample_rate * duration_ms / 1000.0)), dtype=np.float32)


def build_positive_chime_samples(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Generate a pleasant ascending two-note chime (~660 Hz -> ~880 Hz, ~300 ms)."""
    note1 = _tone(660.0, 120.0, sample_rate=sample_rate, harmonic_gain=0.14, attack_ms=10.0, decay_ms=25.0)
    gap = _silence(25.0, sample_rate=sample_rate)
    note2 = _tone(880.0, 155.0, sample_rate=sample_rate, harmonic_gain=0.14, attack_ms=10.0, decay_ms=45.0)
    return np.concatenate([note1, gap, note2])


def build_negative_alert_samples(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Generate a firm, non-harsh descending two-note alert (~440 Hz -> ~330 Hz, ~350 ms)."""
    note1 = _tone(440.0, 130.0, sample_rate=sample_rate, harmonic_gain=0.08, attack_ms=10.0, decay_ms=25.0)
    gap = _silence(30.0, sample_rate=sample_rate)
    note2 = _tone(330.0, 190.0, sample_rate=sample_rate, harmonic_gain=0.08, attack_ms=10.0, decay_ms=45.0)
    return np.concatenate([note1, gap, note2])


def samples_to_wav_bytes(samples: np.ndarray, volume: int = 50, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Scale float32 [-1, 1] samples by volume (0..100) and encode as 16-bit mono WAV bytes."""
    clamped_vol = max(0, min(100, int(volume)))
    gain = (clamped_vol / 100.0) * 0.45  # Moderate max level for comfortable listening
    pcm = np.clip(samples * gain, -1.0, 1.0)
    pcm_int16 = (pcm * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())
    return buf.getvalue()


def _default_play_wav(wav_bytes: bytes) -> None:
    import winsound

    winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)


def _default_purge_wav() -> None:
    try:
        import winsound

        winsound.PlaySound(None, winsound.SND_PURGE)
    except Exception:
        pass


class AudioService:
    """Synthesizes and plays MoodBloom positive chimes and negative alerts asynchronously."""

    SOUND_POSITIVE = "positive_chime"
    SOUND_NEGATIVE = "negative_alert"

    def __init__(
        self,
        play_wav_fn: Callable[[bytes], None] | None = None,
        purge_fn: Callable[[], None] | None = None,
        gap_seconds: float = REPETITION_GAP_SECONDS,
    ) -> None:
        self._play_wav_fn = play_wav_fn or _default_play_wav
        self._purge_fn = purge_fn or _default_purge_wav
        self.gap_seconds = max(0.0, float(gap_seconds))

        self._positive_samples = build_positive_chime_samples()
        self._negative_samples = build_negative_alert_samples()

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._play_thread: threading.Thread | None = None

    def get_samples(self, sound_type: str) -> np.ndarray:
        if sound_type == self.SOUND_POSITIVE:
            return self._positive_samples
        if sound_type == self.SOUND_NEGATIVE:
            return self._negative_samples
        raise ValueError(f"Unsupported sound_type: {sound_type}")

    def play_sequence(
        self,
        sound_type: str,
        repetitions: int = 1,
        volume: int = 50,
    ) -> None:
        """Play a sound sequence non-blockingly, cancelling any prior active playback."""
        reps = int(repetitions)
        if reps <= 0 or int(volume) <= 0:
            return

        samples = self.get_samples(sound_type)
        wav_bytes = samples_to_wav_bytes(samples, volume=volume)

        with self._lock:
            self._cancel_locked()
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            thread = threading.Thread(
                target=self._run_sequence,
                args=(wav_bytes, reps, cancel_event),
                name="MoodBloom-AudioPlayback",
                daemon=True,
            )
            self._play_thread = thread
            thread.start()

    def _run_sequence(self, wav_bytes: bytes, repetitions: int, cancel_event: threading.Event) -> None:
        for idx in range(repetitions):
            if cancel_event.is_set():
                return
            try:
                self._play_wav_fn(wav_bytes)
            except Exception:
                return
            if idx < repetitions - 1 and self.gap_seconds > 0:
                if cancel_event.wait(self.gap_seconds):
                    return

    def _cancel_locked(self) -> None:
        self._cancel_event.set()
        self._purge_fn()
        if self._play_thread is not None and self._play_thread.is_alive():
            self._play_thread.join(timeout=0.5)
        self._play_thread = None

    def stop(self) -> None:
        """Safely stop any ongoing or pending audio playback."""
        with self._lock:
            self._cancel_locked()
