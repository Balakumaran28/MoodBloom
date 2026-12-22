"""Comprehensive tests for EmotionalGrowthEngine, SQLite plant persistence, and Plant API."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core.emotional_growth_engine import (
    EmotionalGrowthEngine,
    GrowthConfig,
    WaterConfig,
    compute_level_and_stage,
)
from storage.database import DatabaseManager
from storage.repositories import MoodBloomRepository


def _make_engine(tmp_path: Path, **kwargs) -> tuple[EmotionalGrowthEngine, MoodBloomRepository]:
    db = DatabaseManager(tmp_path / "plant_test.db")
    repo = MoodBloomRepository(db)
    engine = EmotionalGrowthEngine(repo, **kwargs)
    return engine, repo


def test_new_plant_initialization_and_initial_water(tmp_path: Path) -> None:
    engine, _ = _make_engine(tmp_path)
    snap = engine.get_plant_snapshot(username="alice")
    assert snap["level"] == 1
    assert snap["stage_key"] == "seed"
    assert snap["stage_index"] == 1
    assert snap["total_growth_points"] == 0
    assert snap["water_level"] == 75.0
    assert snap["max_water_capacity"] == 100.0


def test_growth_points_levels_and_stage_transitions(tmp_path: Path) -> None:
    info1 = compute_level_and_stage(0)
    assert info1["level"] == 1 and info1["stage_key"] == "seed"
    info2 = compute_level_and_stage(50)
    assert info2["level"] == 2 and info2["stage_key"] == "sprout"
    info3 = compute_level_and_stage(120)
    assert info3["level"] == 3 and info3["stage_key"] == "young_plant"
    info5 = compute_level_and_stage(350)
    assert info5["level"] == 5 and info5["stage_key"] == "growing_plant"
    info7 = compute_level_and_stage(700)
    assert info7["level"] == 7 and info7["stage_key"] == "mature_plant"
    info9 = compute_level_and_stage(1250)
    assert info9["level"] == 9 and info9["stage_key"] == "flourishing_plant"
    info10 = compute_level_and_stage(1600)
    assert info10["level"] == 10 and info10["level_progress_pct"] == 100.0


def test_duplicate_event_prevention_and_daily_cap(tmp_path: Path) -> None:
    engine, _ = _make_engine(tmp_path, growth_config=GrowthConfig(daily_point_cap=15))
    now = "2026-12-22T01:00:00+00:00"

    ok1, pts1 = engine.record_meaningful_event(
        username="bob",
        event_type="ftba_reflection",
        description="Completed weekly FTBA",
        event_key="ftba_w1",
        now_iso=now,
    )
    assert ok1 is True and pts1 == 10

    # Duplicate event_key must be rejected
    ok_dup, pts_dup = engine.record_meaningful_event(
        username="bob",
        event_type="ftba_reflection",
        description="Completed weekly FTBA",
        event_key="ftba_w1",
        now_iso=now,
    )
    assert ok_dup is False and pts_dup == 0

    # Next event capped by remaining daily cap (15 - 10 = 5)
    ok2, pts2 = engine.record_meaningful_event(
        username="bob",
        event_type="ftba_reflection",
        description="Second reflection",
        event_key="ftba_w2",
        now_iso=now,
    )
    assert ok2 is True and pts2 == 5

    # Cap exhausted -> 0 points awarded
    ok3, pts3 = engine.record_meaningful_event(
        username="bob",
        event_type="valid_reflection",
        description="Third reflection",
        event_key="refl_w3",
        now_iso=now,
    )
    assert ok3 is True and pts3 == 0


def test_water_consumption_auto_watering_and_manual_safeguards(tmp_path: Path) -> None:
    engine, repo = _make_engine(
        tmp_path,
        water_config=WaterConfig(
            initial_level=30.0,
            consumption_per_hour=5.0,
            max_offline_consumption=25.0,
            auto_water_threshold=20.0,
            auto_water_amount=35.0,
            manual_water_amount=20.0,
            manual_cooldown_seconds=30.0,
        ),
    )
    t0 = datetime(2026, 12, 22, 1, 0, 0, tzinfo=timezone.utc)
    snap0 = engine.get_plant_snapshot(username="carol", now_iso=t0.isoformat())
    assert snap0["water_level"] == 30.0

    # 3 hours later -> 15 units consumed -> 15.0 (< 20%) -> triggers auto watering (+35 -> 50.0)
    t1 = t0 + timedelta(hours=3)
    snap1 = engine.get_plant_snapshot(username="carol", now_iso=t1.isoformat())
    assert snap1["auto_watered_now"] is True
    assert snap1["water_level"] == 50.0

    # Manual watering increases water level without granting growth points
    snap2 = engine.water_manually(username="carol", now_iso=(t1 + timedelta(seconds=5)).isoformat())
    assert snap2["manual_watered_now"] is True
    assert snap2["water_level"] == 70.0
    assert snap2["total_growth_points"] == 0

    # Cooldown prevents rapid repeated manual watering
    with pytest.raises(ValueError, match="cooldown"):
        engine.water_manually(username="carol", now_iso=(t1 + timedelta(seconds=10)).isoformat())

    # After cooldown, manual watering caps at max_water_capacity (100.0)
    snap3 = engine.water_manually(username="carol", amount=50.0, now_iso=(t1 + timedelta(seconds=45)).isoformat())
    assert snap3["water_level"] == 100.0

    # Already full -> raises ValueError
    with pytest.raises(ValueError, match="already full"):
        engine.water_manually(username="carol", now_iso=(t1 + timedelta(seconds=90)).isoformat())


def test_insufficient_data_missed_days_and_difficult_emotions(tmp_path: Path) -> None:
    engine, repo = _make_engine(tmp_path)
    repo.create_user("dave", "pass1234")

    base = datetime(2026, 12, 20, 10, 0, 0, tzinfo=timezone.utc)
    # Insufficient data -> dimensions marked insufficiently_observed
    snap_empty = engine.sync_growth_from_data(username="dave", now_iso=base.isoformat())
    assert len(snap_empty["insufficiently_observed"]) == 5
    assert snap_empty["current_growth_score"] == 0.0

    # Difficult emotional episodes followed by recovery
    emotions = [
        ("sadness", "negative"),
        ("anger", "negative"),
        ("fear", "negative"),
        ("neutral", "neutral"),
        ("joy", "positive"),
    ]
    for i, (emo, val) in enumerate(emotions):
        repo.save_user_reading(
            username="dave",
            text_result=emo,
            vision_result=None,
            aggregated_result=emo,
            aggregated_confidence=0.85,
            aggregated_valence=val,
            mode="text_only",
            timestamp=(base + timedelta(hours=i)).isoformat(),
        )

    snap = engine.sync_growth_from_data(username="dave", now_iso=(base + timedelta(days=3)).isoformat())
    snap_water = engine.get_plant_snapshot(username="dave", now_iso=(base + timedelta(days=3)).isoformat())
    assert snap["dimensions"]["awareness"] is not None
    assert snap["dimensions"]["regulation"] is not None
    assert snap["dimensions"]["resilience"] is not None
    assert snap["total_growth_points"] > 0
    assert snap["level"] >= 1

    # Persistence after creating a fresh engine instance on same DB
    engine2 = EmotionalGrowthEngine(repo)
    snap_reloaded = engine2.get_plant_snapshot(username="dave", now_iso=(base + timedelta(days=3)).isoformat())
    assert snap_reloaded["total_growth_points"] == snap["total_growth_points"]
    assert snap_reloaded["water_level"] == snap_water["water_level"]


def test_plant_api_endpoints_integration(tmp_path: Path) -> None:
    import app.server as srv
    from app.interface import MoodBloomController
    from config.settings import AppSettings

    test_ctrl = MoodBloomController(settings=AppSettings(db_path=tmp_path / "api_plant.db"))
    test_ctrl.audio_service._play_wav_fn = lambda _b: None
    test_ctrl.audio_service._purge_fn = lambda: None

    orig_ctrl = srv.controller
    orig_bridge_ctrl = srv.bridge.controller
    srv.controller = test_ctrl
    srv.bridge.controller = test_ctrl
    srv.bridge.current_user = None

    try:
        client = TestClient(srv.app)
        # Unauthenticated -> 401
        assert client.get("/api/plant/state").status_code == 401

        # Register & sign in
        r_reg = client.post("/api/auth/register", json={"username": "emma", "password": "secret"})
        assert r_reg.status_code == 200

        r_state = client.get("/api/plant/state")
        assert r_state.status_code == 200
        assert r_state.json()["stage_key"] == "seed"

        r_sync = client.post(
            "/api/plant/sync-growth",
            json={"event_type": "ftba_reflection", "description": "Completed FTBA", "event_key": "ftba_emma_1"},
        )
        assert r_sync.status_code == 200
        assert r_sync.json()["total_growth_points"] == 10

        r_water = client.post("/api/plant/water", json={"amount": 15.0})
        assert r_water.status_code == 200
        assert r_water.json()["water_level"] == 90.0

        r_hist = client.get("/api/plant/history")
        assert r_hist.status_code == 200
        assert len(r_hist.json()["events"]) >= 2
    finally:
        srv.controller = orig_ctrl
        srv.bridge.controller = orig_bridge_ctrl
        srv.bridge.current_user = None
        test_ctrl.shutdown()
