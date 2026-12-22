"""Automated tests for MoodBloom AudioService and AudioFeedbackController."""

import io
import threading
import time
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.interface import MoodBloomController
from config.settings import AppSettings
from core.audio_feedback_controller import AudioFeedbackController
from core.fusion_engine import FusedSignal
from core.prediction import EmotionPrediction
from services.audio_service import (
    AudioService,
    build_negative_alert_samples,
    build_positive_chime_samples,
    samples_to_wav_bytes,
)


def _sig(emotion: str, status: str = "ok") -> FusedSignal:
    return FusedSignal(
        signal_id="sig_test",
        status=status,
        emotion=emotion,
        confidence=0.85,
        valence="neutral",
        available_sources=("text",),
        source_contributions={},
        contradiction_detected=False,
    )


class _SpyAudioService(AudioService):
    def __init__(self, play_delay: float = 0.0) -> None:
        self.calls: list[tuple[str, int, int]] = []
        self.stopped_count = 0
        self._play_delay = play_delay
        super().__init__(
            play_wav_fn=self._mock_play,
            purge_fn=self._mock_purge,
            gap_seconds=0.0,
        )

    def _mock_play(self, wav_bytes: bytes) -> None:
        if self._play_delay > 0:
            time.sleep(self._play_delay)

    def _mock_purge(self) -> None:
        pass

    def play_sequence(self, sound_type: str, repetitions: int = 1, volume: int = 50) -> None:
        self.calls.append((sound_type, repetitions, volume))
        super().play_sequence(sound_type, repetitions=repetitions, volume=volume)

    def stop(self) -> None:
        self.stopped_count += 1
        super().stop()


@pytest.mark.parametrize(
    ("emotion", "expected_sound", "expected_reps"),
    [
        ("joy", AudioService.SOUND_POSITIVE, 1),
        ("love", AudioService.SOUND_POSITIVE, 2),
        ("sadness", AudioService.SOUND_NEGATIVE, 1),
        ("anger", AudioService.SOUND_NEGATIVE, 2),
        ("fear", AudioService.SOUND_NEGATIVE, 3),
        ("disgust", AudioService.SOUND_NEGATIVE, 4),
        ("surprise", None, 0),
        ("neutral", None, 0),
    ],
)
def test_emotion_to_audio_mapping(emotion: str, expected_sound: str | None, expected_reps: int) -> None:
    svc = _SpyAudioService()
    ctrl = AudioFeedbackController(audio_service=svc, window_seconds=90.0, enabled=True, volume=60)
    ctrl.start()
    try:
        assert ctrl.record_fused_signal(_sig(emotion)) is True
        dom, reps = ctrl.evaluate_window()
        assert dom == emotion
        assert reps == expected_reps
        if expected_sound is None:
            assert svc.calls == []
        else:
            assert svc.calls == [(expected_sound, expected_reps, 60)]
    finally:
        ctrl.stop()


def test_evaluates_only_after_window_expires() -> None:
    svc = _SpyAudioService()
    ctrl = AudioFeedbackController(audio_service=svc, window_seconds=0.25, enabled=True, volume=50)
    ctrl.start()
    try:
        ctrl.record_fused_signal(_sig("joy"))
        # Immediately before 0.25s window completes -> no audio yet
        assert svc.calls == []
        time.sleep(0.4)
        assert len(svc.calls) == 1
        assert svc.calls[0] == (AudioService.SOUND_POSITIVE, 1, 50)
    finally:
        ctrl.stop()


def test_incomplete_window_discarded_on_stop() -> None:
    svc = _SpyAudioService()
    ctrl = AudioFeedbackController(audio_service=svc, window_seconds=90.0)
    ctrl.start()
    ctrl.record_fused_signal(_sig("anger"))
    assert ctrl.pending_readings_count == 1
    ctrl.stop()
    assert ctrl.pending_readings_count == 0
    assert svc.calls == []
    assert svc.stopped_count >= 1


def test_invalid_and_missing_readings_ignored() -> None:
    svc = _SpyAudioService()
    ctrl = AudioFeedbackController(audio_service=svc, window_seconds=90.0)
    ctrl.start()
    try:
        assert ctrl.record_fused_signal(None) is False
        assert ctrl.record_fused_signal(_sig("unavailable", status="no_signal")) is False
        assert ctrl.record_fused_signal(_sig("no_face", status="ok")) is False
        assert ctrl.pending_readings_count == 0
        dom, reps = ctrl.evaluate_window()
        assert dom is None and reps == 0
        assert svc.calls == []
    finally:
        ctrl.stop()


def test_tied_dominant_emotions_produce_no_audio() -> None:
    svc = _SpyAudioService()
    ctrl = AudioFeedbackController(audio_service=svc, window_seconds=90.0)
    ctrl.start()
    try:
        ctrl.record_fused_signal(_sig("joy"))
        ctrl.record_fused_signal(_sig("sadness"))
        dom, reps = ctrl.evaluate_window()
        assert dom is None and reps == 0
        assert svc.calls == []
    finally:
        ctrl.stop()


def test_insufficient_readings_produce_no_audio() -> None:
    svc = _SpyAudioService()
    ctrl = AudioFeedbackController(audio_service=svc, window_seconds=90.0, min_readings=3)
    ctrl.start()
    try:
        ctrl.record_fused_signal(_sig("joy"))
        ctrl.record_fused_signal(_sig("joy"))
        dom, reps = ctrl.evaluate_window()
        assert dom is None and reps == 0
        assert svc.calls == []
    finally:
        ctrl.stop()


def test_audio_off_prevents_playback() -> None:
    svc = _SpyAudioService()
    ctrl = AudioFeedbackController(audio_service=svc, window_seconds=90.0, enabled=False, volume=70)
    ctrl.start()
    try:
        ctrl.record_fused_signal(_sig("joy"))
        dom, reps = ctrl.evaluate_window()
        assert dom == "joy" and reps == 1
        assert svc.calls == []
    finally:
        ctrl.stop()


def test_audio_volume_is_respected() -> None:
    samples = build_positive_chime_samples()
    wav_low = samples_to_wav_bytes(samples, volume=20)
    wav_high = samples_to_wav_bytes(samples, volume=80)
    wav_zero = samples_to_wav_bytes(samples, volume=0)

    def _rms(wav_bytes: bytes) -> float:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
        return float(np.sqrt(np.mean(frames**2)))

    assert _rms(wav_zero) == 0.0
    assert _rms(wav_high) > _rms(wav_low) > 0.0

    # Negative alert samples also build cleanly within ~300-350ms
    neg = build_negative_alert_samples()
    assert 0.30 <= len(neg) / 44100.0 <= 0.40


def test_test_buttons_do_not_alter_observation_window() -> None:
    svc = _SpyAudioService()
    ctrl = AudioFeedbackController(audio_service=svc, window_seconds=90.0, enabled=True, volume=50)
    ctrl.start()
    try:
        ctrl.record_fused_signal(_sig("joy"))
        ctrl.test_positive_chime()
        ctrl.test_negative_alert()
        assert ctrl.pending_readings_count == 1
        assert len(svc.calls) == 2
        assert svc.calls[0][0] == AudioService.SOUND_POSITIVE
        assert svc.calls[1][0] == AudioService.SOUND_NEGATIVE
    finally:
        ctrl.stop()


def test_multiple_starts_do_not_create_duplicate_timers() -> None:
    svc = _SpyAudioService()
    ctrl = AudioFeedbackController(audio_service=svc, window_seconds=90.0)
    try:
        ctrl.start()
        t1 = ctrl._timer_thread
        ctrl.start()
        t2 = ctrl._timer_thread
        assert t1 is not t2
        assert not t1.is_alive()
        assert t2 is not None and t2.is_alive()
        active_audio_threads = [t for t in threading.enumerate() if t.name == "MoodBloom-AudioWindow"]
        assert len(active_audio_threads) == 1
    finally:
        ctrl.stop()


def test_audio_playback_does_not_block_pipeline() -> None:
    svc = _SpyAudioService(play_delay=0.5)
    t0 = time.monotonic()
    svc.play_sequence(AudioService.SOUND_POSITIVE, repetitions=3, volume=50)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.1
    svc.stop()


def test_user_sign_out_stops_pending_audio() -> None:
    svc = _SpyAudioService()
    ctrl = AudioFeedbackController(audio_service=svc, window_seconds=90.0)
    ctrl.start()
    ctrl.record_fused_signal(_sig("love"))
    ctrl.on_user_logout()
    assert ctrl.is_running is False
    assert ctrl.pending_readings_count == 0
    assert svc.stopped_count >= 1


def test_controller_mode_switching_and_preference_persistence(tmp_path: Path) -> None:
    settings = AppSettings(db_path=tmp_path / "audio_ctrl.db", audio_window_seconds=90.0)
    ctrl = MoodBloomController(settings=settings)
    ctrl.audio_service._play_wav_fn = lambda _b: None
    ctrl.audio_service._purge_fn = lambda: None

    try:
        ctrl.update_audio_preferences(enabled=False, volume=75)
        assert ctrl.audio_controller.enabled is False
        assert ctrl.audio_controller.volume == 75

        # Re-open controller to verify SQLite persistence
        ctrl2 = MoodBloomController(settings=settings)
        assert ctrl2.audio_controller.enabled is False
        assert ctrl2.audio_controller.volume == 75
        ctrl2.shutdown()

        # Verify mode switching keeps audio controller running and accepts fused readings
        ctrl.set_consent(True)
        ctrl.switch_monitoring_mode(start_text=True, start_camera=False)
        assert ctrl.audio_controller.is_running is True

        pred = EmotionPrediction(
            emotion="joy",
            confidence=0.9,
            model="milestone01_tfidf_logreg",
            session_id=ctrl.session_manager.session_id or "s1",
            source="background_keyboard",
        )
        ctrl.process_prediction_through_pipeline(pred)
        assert ctrl.audio_controller.pending_readings_count == 1
    finally:
        ctrl.shutdown()
