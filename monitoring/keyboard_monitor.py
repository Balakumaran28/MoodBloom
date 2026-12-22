"""Text-input and background keyboard monitoring adapters for MoodBloom."""

import queue
import threading
import time
from typing import Any

from core.observation import TextObservation
from monitoring.input_permissions import InputValidator, ValidationResult
from monitoring.input_source import InputSource, SourceStatus


class ApprovedTextInputSource(InputSource):
    """Permitted, user-controlled text input source.

    Collects text explicitly submitted through MoodBloom's input surface
    and places validated TextObservation objects onto a thread-safe queue.
    """

    def __init__(
        self,
        observation_queue: queue.Queue[TextObservation] | None = None,
        validator: InputValidator | None = None,
    ) -> None:
        self._queue: queue.Queue[TextObservation] = observation_queue or queue.Queue()
        self._validator = validator or InputValidator()
        self._status = SourceStatus.IDLE
        self._session_id: str | None = None
        self._lock = threading.Lock()

    @property
    def source_name(self) -> str:
        return "approved_text_input"

    @property
    def observation_queue(self) -> queue.Queue[TextObservation]:
        return self._queue

    def start(self, session_id: str) -> None:
        with self._lock:
            if not session_id or not session_id.strip():
                raise ValueError("A valid session_id is required to start monitoring.")
            self._session_id = session_id
            self._status = SourceStatus.ACTIVE

    def stop(self) -> None:
        with self._lock:
            self._status = SourceStatus.STOPPED
            self._session_id = None

    def pause(self) -> None:
        with self._lock:
            if self._status != SourceStatus.ACTIVE:
                raise RuntimeError("Cannot pause: input source is not active.")
            self._status = SourceStatus.PAUSED

    def resume(self) -> None:
        with self._lock:
            if self._status != SourceStatus.PAUSED:
                raise RuntimeError("Cannot resume: input source is not paused.")
            self._status = SourceStatus.ACTIVE

    def get_status(self) -> SourceStatus:
        with self._lock:
            return self._status

    def submit_text(self, text: str) -> tuple[bool, str, TextObservation | None]:
        """Validate and enqueue a text observation if monitoring is active.

        Returns:
            (accepted, message, observation_or_none)
        """
        with self._lock:
            if self._status != SourceStatus.ACTIVE or not self._session_id:
                return False, f"Monitoring is currently {self._status.value}.", None
            session_id = self._session_id

        validation: ValidationResult = self._validator.validate(text)
        if not validation.is_valid:
            return False, validation.reason, None

        observation = TextObservation(
            text=text.strip(),
            source=self.source_name,
            session_id=session_id,
        )
        self._queue.put(observation)
        return True, "Observation queued for analysis.", observation


class BackgroundKeyboardMonitor:
    """Captures background keystrokes over a fixed interval (e.g., 60s) and enqueues text for NLP."""

    def __init__(
        self,
        observation_queue: queue.Queue[TextObservation],
        validator: InputValidator | None = None,
        session_id_provider: Any = None,
        is_active_provider: Any = None,
        on_observation_callback: Any = None,
        flush_interval_seconds: float = 60.0,
    ) -> None:
        self._queue = observation_queue
        self._validator = validator or InputValidator()
        self._session_id_provider = session_id_provider or (lambda: "standalone")
        self._is_active_provider = is_active_provider or (lambda: True)
        self._on_observation_callback = on_observation_callback
        self._flush_interval_seconds = max(1.0, float(flush_interval_seconds))

        self._buffer: list[str] = []
        self._buf_lock = threading.Lock()
        self._listener: Any = None
        self._flush_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._is_key_held = False

    @property
    def is_running(self) -> bool:
        return self._listener is not None and not self._stop_event.is_set()

    def start(self) -> None:
        """Start the pynput keyboard listener and interval flusher."""
        if self._listener is not None:
            return
        from pynput import keyboard

        self._stop_event.clear()
        with self._buf_lock:
            self._buffer.clear()
        self._is_key_held = False

        listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        listener.daemon = True
        listener.start()
        self._listener = listener

        self._flush_thread = threading.Thread(
            target=self._interval_flush_loop,
            name="MoodBloom-KeyloggerFlusher",
            daemon=True,
        )
        self._flush_thread.start()

    def _on_press(self, key: Any) -> None:
        if self._stop_event.is_set() or not self._is_active_provider():
            return

        from pynput import keyboard

        with self._buf_lock:
            if not self._is_key_held:
                self._is_key_held = True

            if key == keyboard.Key.space:
                self._buffer.append(" ")
            elif key == keyboard.Key.enter or key == keyboard.Key.tab:
                self._buffer.append(" ")
            elif key == keyboard.Key.backspace:
                if self._buffer:
                    self._buffer.pop()
            else:
                char = getattr(key, "char", None)
                if isinstance(char, str) and char.isprintable():
                    self._buffer.append(char)

    def _on_release(self, key: Any) -> None:
        with self._buf_lock:
            self._is_key_held = False

    def _interval_flush_loop(self) -> None:
        while not self._stop_event.is_set():
            slept = 0.0
            while slept < self._flush_interval_seconds and not self._stop_event.is_set():
                time.sleep(0.5)
                slept += 0.5

            if self._stop_event.is_set() or not self._is_active_provider():
                continue

            self.flush()

    def flush(self) -> bool:
        """Validate collected interval keystrokes and enqueue a TextObservation."""
        with self._buf_lock:
            raw = "".join(self._buffer).strip()
            self._buffer.clear()

        if not raw:
            return False

        validation = self._validator.validate(raw)
        if not validation.is_valid:
            return False

        session_id = self._session_id_provider() or "standalone"
        obs = TextObservation(
            text=raw,
            source="background_keyboard",
            session_id=session_id,
        )
        self._queue.put(obs)
        if self._on_observation_callback is not None:
            self._on_observation_callback()
        return True

    def stop(self) -> None:
        """Flush any remaining collected text and stop the background keyboard listener."""
        self._stop_event.set()
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        if self._flush_thread is not None and self._flush_thread.is_alive():
            self._flush_thread.join(timeout=1.5)
        self._flush_thread = None
        self.flush()
