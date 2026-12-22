"""Tests for monitoring, consent management, sensitive-input filtering, and sessions."""

import pytest

from monitoring.input_permissions import ConsentManager, InputValidator
from monitoring.input_source import SourceStatus
from monitoring.keyboard_monitor import ApprovedTextInputSource
from monitoring.session_manager import SessionManager


def test_consent_required_before_start() -> None:
    consent = ConsentManager()
    source = ApprovedTextInputSource()
    manager = SessionManager(input_source=source, consent_manager=consent)

    with pytest.raises(PermissionError):
        manager.start_session()

    consent.grant_consent()
    session_id = manager.start_session()
    assert session_id.startswith("sess_")
    assert manager.status == SourceStatus.ACTIVE
    manager.stop_session()
    assert manager.status == SourceStatus.STOPPED


def test_session_pause_resume_stop_lifecycle() -> None:
    consent = ConsentManager()
    consent.grant_consent()
    source = ApprovedTextInputSource()
    manager = SessionManager(input_source=source, consent_manager=consent)

    manager.start_session()
    ok, _, obs = source.submit_text("I feel great about finishing this module today!")
    assert ok and obs is not None

    manager.pause_session()
    assert manager.status == SourceStatus.PAUSED
    ok_paused, msg_paused, _ = source.submit_text("Should not be accepted while paused")
    assert not ok_paused
    assert "paused" in msg_paused.lower()

    manager.resume_session()
    assert manager.status == SourceStatus.ACTIVE
    ok_resumed, _, obs2 = source.submit_text("Back to work and feeling focused.")
    assert ok_resumed and obs2 is not None

    manager.stop_session()
    assert manager.status == SourceStatus.STOPPED


def test_sensitive_input_exclusion() -> None:
    validator = InputValidator(min_length=3, max_length=500)

    assert not validator.validate("hi").is_valid
    assert not validator.validate("password=MySecretPass123").is_valid
    assert not validator.validate("Authorization: Bearer abcdef1234567890").is_valid
    assert not validator.validate("My key is sk-1234567890abcdef123456").is_valid
    assert not validator.validate("Card 4111 2222 3333 4444").is_valid
    assert validator.validate("Today was a calm and productive afternoon.").is_valid


def test_background_keyboard_monitor_captures_and_flushes() -> None:
    import queue
    from types import SimpleNamespace
    from pynput import keyboard
    from monitoring.keyboard_monitor import BackgroundKeyboardMonitor

    obs_q: queue.Queue = queue.Queue()
    monitor = BackgroundKeyboardMonitor(
        observation_queue=obs_q,
        validator=InputValidator(min_length=3, max_length=500),
        session_id_provider=lambda: "sess_kb_1",
        is_active_provider=lambda: True,
        flush_interval_seconds=60.0,
    )

    for ch in "helllo":
        k = SimpleNamespace(char=ch)
        monitor._on_press(k)
        monitor._on_release(k)
    monitor._on_press(keyboard.Key.backspace)
    monitor._on_press(keyboard.Key.backspace)
    monitor._on_press(SimpleNamespace(char="o"))
    monitor._on_press(keyboard.Key.space)
    for ch in "world":
        monitor._on_press(SimpleNamespace(char=ch))

    assert monitor.flush() is True
    obs = obs_q.get_nowait()
    assert obs.text == "hello world"
    assert obs.source == "background_keyboard"
    assert obs.session_id == "sess_kb_1"
