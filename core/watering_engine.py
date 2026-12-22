"""Watering calculation engine translating negative score into safe watering instructions."""

import math
from dataclasses import dataclass, field

from core.observation import utc_now_iso


@dataclass(frozen=True)
class WateringConfig:
    """Plant-specific watering plan and physical safety constraints."""

    plant_name: str = "Indoor Potted Flower"
    planned_quantity_ml: float = 100.0
    score_threshold: float = 20.0
    base_reduction_percent: float = 25.0
    max_reduction_percent: float = 40.0
    min_safe_quantity_ml: float = 40.0
    max_safe_quantity_ml: float = 250.0
    pump_flow_rate_ml_per_sec: float | None = 5.0  # Example simulated flow rate
    max_pump_duration_seconds: float = 60.0
    simulation: bool = True

    def validate(self) -> None:
        if self.planned_quantity_ml <= 0:
            raise ValueError("planned_quantity_ml must be greater than 0.")
        if self.min_safe_quantity_ml < 0:
            raise ValueError("min_safe_quantity_ml cannot be negative.")
        if self.min_safe_quantity_ml > self.max_safe_quantity_ml:
            raise ValueError("min_safe_quantity_ml cannot exceed max_safe_quantity_ml.")
        if not (0.0 <= self.max_reduction_percent <= 90.0):
            raise ValueError("max_reduction_percent must be between 0 and 90.")
        if self.base_reduction_percent < 0:
            raise ValueError("base_reduction_percent cannot be negative.")
        if self.max_pump_duration_seconds <= 0:
            raise ValueError("max_pump_duration_seconds must be positive.")


@dataclass(frozen=True)
class WateringInstruction:
    """Structured watering calculation output produced by WateringEngine."""

    planned_quantity_ml: float
    adjusted_quantity_ml: float
    reduction_percent: float
    negative_score: float | None
    pump_duration_seconds: float | None
    simulation: bool
    status: str  # "calculated", "manual_override", "safe_fallback"
    session_id: str = "standalone"
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict:
        return {
            "planned_quantity_ml": self.planned_quantity_ml,
            "adjusted_quantity_ml": self.adjusted_quantity_ml,
            "reduction_percent": self.reduction_percent,
            "negative_score": self.negative_score,
            "pump_duration_seconds": self.pump_duration_seconds,
            "simulation": self.simulation,
            "status": self.status,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
        }


class WateringEngine:
    """Computes safe, deterministic watering quantities from the cumulative negative score."""

    def __init__(self, config: WateringConfig | None = None) -> None:
        self.config = config or WateringConfig()
        self.config.validate()

    def update_config(self, config: WateringConfig) -> None:
        config.validate()
        self.config = config

    def _clamp_quantity(self, quantity_ml: float) -> float:
        return max(self.config.min_safe_quantity_ml, min(self.config.max_safe_quantity_ml, quantity_ml))

    def _compute_duration(self, quantity_ml: float) -> float | None:
        rate = self.config.pump_flow_rate_ml_per_sec
        if rate is None or rate <= 0.0:
            return None
        raw_duration = quantity_ml / rate
        return round(min(self.config.max_pump_duration_seconds, raw_duration), 2)

    def calculate(
        self,
        negative_score: float | None,
        session_id: str = "standalone",
        manual_override_ml: float | None = None,
    ) -> WateringInstruction:
        """Calculate the adjusted watering instruction while enforcing plant safety limits."""
        planned = round(float(self.config.planned_quantity_ml), 2)

        if manual_override_ml is not None:
            if math.isnan(manual_override_ml) or manual_override_ml < 0:
                raise ValueError("manual_override_ml must be a non-negative number.")
            adjusted = round(self._clamp_quantity(float(manual_override_ml)), 2)
            reduction_pct = round(max(0.0, (1.0 - adjusted / planned) * 100.0), 2)
            return WateringInstruction(
                planned_quantity_ml=planned,
                adjusted_quantity_ml=adjusted,
                reduction_percent=reduction_pct,
                negative_score=negative_score,
                pump_duration_seconds=self._compute_duration(adjusted),
                simulation=self.config.simulation,
                status="manual_override",
                session_id=session_id,
            )

        if negative_score is None or math.isnan(float(negative_score)):
            adjusted = round(self._clamp_quantity(planned), 2)
            return WateringInstruction(
                planned_quantity_ml=planned,
                adjusted_quantity_ml=adjusted,
                reduction_percent=0.0,
                negative_score=None,
                pump_duration_seconds=self._compute_duration(adjusted),
                simulation=self.config.simulation,
                status="safe_fallback",
                session_id=session_id,
            )

        score = max(0.0, min(100.0, float(negative_score)))
        if score <= self.config.score_threshold:
            reduction_pct = 0.0
        else:
            span = max(1.0, 100.0 - self.config.score_threshold)
            normalized_excess = min(1.0, (score - self.config.score_threshold) / span)
            raw_reduction = normalized_excess * self.config.base_reduction_percent
            reduction_pct = min(self.config.max_reduction_percent, raw_reduction)

        reduction_pct = round(reduction_pct, 2)
        raw_adjusted = planned * (1.0 - reduction_pct / 100.0)
        adjusted = round(self._clamp_quantity(raw_adjusted), 2)

        return WateringInstruction(
            planned_quantity_ml=planned,
            adjusted_quantity_ml=adjusted,
            reduction_percent=reduction_pct,
            negative_score=round(score, 4),
            pump_duration_seconds=self._compute_duration(adjusted),
            simulation=self.config.simulation,
            status="calculated",
            session_id=session_id,
        )
