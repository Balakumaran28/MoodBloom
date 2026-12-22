"""Tests for WateringEngine."""

import pytest

from core.watering_engine import WateringConfig, WateringEngine


def test_watering_relationship_and_safety_limits() -> None:
    engine = WateringEngine(
        WateringConfig(
            planned_quantity_ml=100.0,
            score_threshold=20.0,
            base_reduction_percent=25.0,
            max_reduction_percent=40.0,
            min_safe_quantity_ml=50.0,
            max_safe_quantity_ml=200.0,
            pump_flow_rate_ml_per_sec=5.0,
        )
    )

    # Below threshold -> full planned quantity
    low = engine.calculate(10.0)
    assert low.adjusted_quantity_ml == 100.0
    assert low.reduction_percent == 0.0
    assert low.pump_duration_seconds == 20.0

    # Moderate negative score -> reduced quantity
    mid = engine.calculate(60.0)
    assert 50.0 <= mid.adjusted_quantity_ml < 100.0

    # Higher negative score -> greater reduction
    high = engine.calculate(100.0)
    assert high.adjusted_quantity_ml < mid.adjusted_quantity_ml
    assert high.adjusted_quantity_ml >= 50.0


def test_watering_manual_override_uncalibrated_and_fallback() -> None:
    engine = WateringEngine(WateringConfig(pump_flow_rate_ml_per_sec=None, min_safe_quantity_ml=40.0, max_safe_quantity_ml=150.0))

    fb = engine.calculate(None)
    assert fb.status == "safe_fallback"
    assert fb.adjusted_quantity_ml == 100.0
    assert fb.pump_duration_seconds is None

    ov = engine.calculate(80.0, manual_override_ml=20.0)
    assert ov.status == "manual_override"
    assert ov.adjusted_quantity_ml == 40.0  # clamped to min_safe_quantity_ml

    with pytest.raises(ValueError):
        WateringEngine(WateringConfig(min_safe_quantity_ml=200.0, max_safe_quantity_ml=100.0))
