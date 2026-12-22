"""Session lifecycle manager coordinating consent, input sources, and history storage."""

import uuid
from datetime import datetime, timezone

from core.observation import utc_now_iso
from monitoring.input_permissions import ConsentManager
from monitoring.input_source import InputSource, SourceStatus
from storage.history import HistoryStore


class SessionManager:
    """Manages MoodBloom monitoring sessions and their lifecycle transitions."""

    def __init__(
        self,
        input_source: InputSource,
        consent_manager: ConsentManager,
        history_store: HistoryStore | None = None,
    ) -> None:
        self.input_source = input_source
        self.consent_manager = consent_manager
        self.history_store = history_store
        self._session_id: str | None = None
        self._started_at: datetime | None = None
        self._total_observations: int = 0
        self._total_predictions: int = 0

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def started_at(self) -> datetime | None:
        return self._started_at

    @property
    def status(self) -> SourceStatus:
        return self.input_source.get_status()

    @property
    def total_observations(self) -> int:
        return self._total_observations

    @property
    def total_predictions(self) -> int:
        return self._total_predictions

    def start_session(self) -> str:
        """Start a new monitoring session after verifying explicit consent."""
        if not self.consent_manager.is_granted:
            raise PermissionError("Explicit user consent is required before starting monitoring.")
        if self.status in (SourceStatus.ACTIVE, SourceStatus.PAUSED):
            raise RuntimeError("A monitoring session is already active or paused.")

        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        started_dt = datetime.now(timezone.utc)
        self._session_id = session_id
        self._started_at = started_dt
        self._total_observations = 0
        self._total_predictions = 0

        self.input_source.start(session_id)
        if self.history_store:
            self.history_store.create_session(
                session_id=session_id,
                started_at=started_dt.isoformat(),
                status=SourceStatus.ACTIVE.value,
                consent_given=True,
            )
        return session_id

    def pause_session(self) -> None:
        """Pause the active monitoring session."""
        if not self._session_id:
            raise RuntimeError("No active session to pause.")
        self.input_source.pause()
        if self.history_store:
            self.history_store.update_session_status(self._session_id, SourceStatus.PAUSED.value)

    def resume_session(self) -> None:
        """Resume a paused monitoring session."""
        if not self._session_id:
            raise RuntimeError("No paused session to resume.")
        self.input_source.resume()
        if self.history_store:
            self.history_store.update_session_status(self._session_id, SourceStatus.ACTIVE.value)

    def stop_session(self) -> None:
        """Stop the current monitoring session and finalize its record."""
        if self.status not in (SourceStatus.ACTIVE, SourceStatus.PAUSED):
            return
        self.input_source.stop()
        if self.history_store and self._session_id:
            self.history_store.update_session_status(
                self._session_id,
                SourceStatus.STOPPED.value,
                ended_at=utc_now_iso(),
            )

    def record_observation(self) -> None:
        self._total_observations += 1

    def record_prediction(self) -> None:
        self._total_predictions += 1

    def get_session_duration_seconds(self) -> int:
        if not self._started_at or self.status == SourceStatus.IDLE:
            return 0
        return max(0, int((datetime.now(timezone.utc) - self._started_at).total_seconds()))
