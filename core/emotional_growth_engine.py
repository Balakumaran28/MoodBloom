"""Deterministic emotional-growth and digital-plant state engine for MoodBloom."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from core.observation import utc_now_iso
from storage.repositories import MoodBloomRepository


LEVEL_THRESHOLDS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (2, 50),
    (3, 120),
    (4, 220),
    (5, 350),
    (6, 500),
    (7, 700),
    (8, 950),
    (9, 1250),
    (10, 1600),
)

GROWTH_STAGES: tuple[tuple[str, str, int, int, str], ...] = (
    ("seed", "Seed", 1, 1, "The beginning of emotional self-awareness."),
    ("sprout", "Sprout", 2, 2, "You have started recognising emotions and tracking experiences."),
    ("young_plant", "Young Plant", 3, 4, "Developing emotional awareness and reflection habits."),
    ("growing_plant", "Growing Plant", 5, 6, "Improving emotional regulation and understanding patterns."),
    ("mature_plant", "Mature Plant", 7, 8, "Demonstrating sustained emotional growth."),
    ("flourishing_plant", "Flourishing Plant", 9, 10, "Sustained self-awareness, resilience, and emotional development."),
)

EVENT_POINT_RULES: dict[str, int] = {
    "valid_reflection": 5,
    "trigger_identified": 3,
    "automatic_thought_identified": 3,
    "constructive_response": 4,
    "ftba_reflection": 10,
    "improved_recovery": 5,
    "consistent_habit": 2,
}

DIMENSION_WEIGHTS: dict[str, float] = {
    "awareness": 0.25,
    "regulation": 0.25,
    "reflection": 0.20,
    "resilience": 0.20,
    "consistency": 0.10,
}


@dataclass(frozen=True)
class GrowthConfig:
    """Configurable rules for deterministic emotional growth calculations."""

    daily_point_cap: int = 30
    weights: dict[str, float] = field(default_factory=lambda: dict(DIMENSION_WEIGHTS))
    point_rules: dict[str, int] = field(default_factory=lambda: dict(EVENT_POINT_RULES))
    level_thresholds: tuple[tuple[int, int], ...] = LEVEL_THRESHOLDS


@dataclass(frozen=True)
class WaterConfig:
    """Configurable rules for digital plant water consumption and watering."""

    max_capacity: float = 100.0
    initial_level: float = 75.0
    consumption_per_hour: float = 1.2
    max_offline_consumption: float = 30.0
    auto_water_threshold: float = 20.0
    auto_water_amount: float = 35.0
    manual_water_amount: float = 20.0
    manual_cooldown_seconds: float = 30.0


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def compute_level_and_stage(total_points: int, thresholds: tuple[tuple[int, int], ...] = LEVEL_THRESHOLDS) -> dict[str, Any]:
    """Map cumulative growth points deterministically to plant level (1..10) and stage (1..6)."""
    pts = max(0, int(total_points))
    current_level = 1
    current_floor = 0
    next_level: int | None = None
    next_threshold: int | None = None

    for idx, (lvl, req) in enumerate(thresholds):
        if pts >= req:
            current_level = lvl
            current_floor = req
            if idx + 1 < len(thresholds):
                next_level, next_threshold = thresholds[idx + 1]
            else:
                next_level, next_threshold = None, None
        else:
            break

    if next_threshold is not None and next_threshold > current_floor:
        progress_pct = round(min(100.0, max(0.0, ((pts - current_floor) / (next_threshold - current_floor)) * 100.0)), 1)
        points_to_next = next_threshold - pts
    else:
        progress_pct = 100.0
        points_to_next = 0

    stage_key, stage_label, _, _, stage_desc = GROWTH_STAGES[0]
    stage_index = 1
    for idx, (s_key, s_lbl, min_lvl, max_lvl, s_desc) in enumerate(GROWTH_STAGES, start=1):
        if min_lvl <= current_level <= max_lvl:
            stage_key, stage_label, stage_desc = s_key, s_lbl, s_desc
            stage_index = idx
            break

    return {
        "level": current_level,
        "stage_key": stage_key,
        "stage_label": stage_label,
        "stage_index": stage_index,
        "stage_description": stage_desc,
        "total_growth_points": pts,
        "next_level": next_level,
        "next_level_points": next_threshold,
        "points_to_next": points_to_next,
        "level_progress_pct": progress_pct,
    }


def classify_water_status(water_level: float) -> str:
    if water_level > 70.0:
        return "optimal"
    if water_level >= 40.0:
        return "normal"
    if water_level >= 20.0:
        return "preparing"
    return "low"


class EmotionalGrowthEngine:
    """Computes emotional-growth dimensions, plant progression, and persistent watering state."""

    def __init__(
        self,
        repository: MoodBloomRepository,
        growth_config: GrowthConfig | None = None,
        water_config: WaterConfig | None = None,
    ) -> None:
        self.repo = repository
        self.growth_config = growth_config or GrowthConfig()
        self.water_config = water_config or WaterConfig()

    def get_plant_snapshot(self, username: str = "default", now_iso: str | None = None) -> dict[str, Any]:
        """Advance natural water consumption over elapsed time, trigger auto-watering if <20%, and return full state."""
        now_ts = now_iso or utc_now_iso()
        state = self.repo.get_or_create_plant_state(
            username=username,
            initial_water=self.water_config.initial_level,
            max_water=self.water_config.max_capacity,
            now_iso=now_ts,
        )

        # Natural water consumption based on elapsed time since last check
        last_dt = _parse_iso(state["last_water_consumption_at"])
        now_dt = _parse_iso(now_ts)
        elapsed_hours = max(0.0, (now_dt - last_dt).total_seconds() / 3600.0)

        level_info = compute_level_and_stage(state["total_growth_points"], self.growth_config.level_thresholds)
        stage_factor = 1.0 + 0.08 * (level_info["stage_index"] - 1)
        consumed = min(
            self.water_config.max_offline_consumption,
            elapsed_hours * self.water_config.consumption_per_hour * stage_factor,
        )

        water = max(0.0, float(state["current_water_level"]) - consumed)
        auto_watered = False
        auto_water_amount = 0.0
        last_auto = state.get("last_automatic_watering_at")

        if water < self.water_config.auto_water_threshold:
            before = water
            water = min(self.water_config.max_capacity, water + self.water_config.auto_water_amount)
            auto_water_amount = round(water - before, 2)
            auto_watered = auto_water_amount > 0.0
            if auto_watered:
                last_auto = now_ts
                self.repo.record_plant_event(
                    username=username,
                    event_type="automatic_watering",
                    event_description=f"Automatic watering restored +{auto_water_amount:.1f}% water (below {self.water_config.auto_water_threshold:.0f}%).",
                    growth_points=0,
                    water_change=auto_water_amount,
                    created_at=now_ts,
                )

        if elapsed_hours > 0.001 or auto_watered:
            state = self.repo.update_plant_state(
                username,
                current_water_level=round(water, 2),
                last_water_consumption_at=now_ts,
                last_automatic_watering_at=last_auto,
                updated_at=now_ts,
            )

        return self._format_snapshot(username, state, now_ts, auto_watered=auto_watered)

    def water_manually(self, username: str = "default", amount: float | None = None, now_iso: str | None = None) -> dict[str, Any]:
        """Manually water the plant with cooldown and overwatering safeguards (0 growth points)."""
        now_ts = now_iso or utc_now_iso()
        snap = self.get_plant_snapshot(username=username, now_iso=now_ts)
        state = self.repo.get_or_create_plant_state(username=username, now_iso=now_ts)

        last_manual = state.get("last_manual_watering_at")
        if last_manual:
            elapsed = (_parse_iso(now_ts) - _parse_iso(last_manual)).total_seconds()
            if elapsed < self.water_config.manual_cooldown_seconds:
                remaining = int(self.water_config.manual_cooldown_seconds - elapsed) + 1
                raise ValueError(f"Manual watering cooldown active ({remaining}s remaining).")

        curr_water = float(state["current_water_level"])
        max_cap = float(state["max_water_capacity"])
        if curr_water >= max_cap - 1.0:
            raise ValueError("Plant water level is already full.")

        add_amt = self.water_config.manual_water_amount if amount is None else max(1.0, float(amount))
        new_water = min(max_cap, curr_water + add_amt)
        delta = round(new_water - curr_water, 2)

        self.repo.record_plant_event(
            username=username,
            event_type="manual_watering",
            event_description=f"Manual watering added +{delta:.1f}% water.",
            growth_points=0,
            water_change=delta,
            created_at=now_ts,
        )
        updated = self.repo.update_plant_state(
            username,
            current_water_level=round(new_water, 2),
            last_manual_watering_at=now_ts,
            updated_at=now_ts,
        )
        return self._format_snapshot(username, updated, now_ts, manual_watered=True)

    def record_meaningful_event(
        self,
        *,
        username: str = "default",
        event_type: str,
        description: str,
        event_key: str | None = None,
        now_iso: str | None = None,
    ) -> tuple[bool, int]:
        """Award growth points for a verified reflection/growth event, enforcing daily caps & dedup."""
        if event_type not in self.growth_config.point_rules:
            raise ValueError(f"Unsupported growth event_type: {event_type}")

        now_ts = now_iso or utc_now_iso()
        date_str = now_ts[:10]
        state = self.repo.get_or_create_plant_state(username=username, now_iso=now_ts)

        raw_pts = self.growth_config.point_rules[event_type]
        earned_today = self.repo.get_daily_growth_points(username, date_str)
        remaining_cap = max(0, self.growth_config.daily_point_cap - earned_today)
        awarded = min(raw_pts, remaining_cap)

        inserted, _ = self.repo.record_plant_event(
            username=username,
            event_type=event_type,
            event_description=description,
            growth_points=awarded,
            water_change=0.0,
            event_key=event_key,
            created_at=now_ts,
        )
        if not inserted:
            return False, 0

        if awarded > 0:
            new_total = int(state["total_growth_points"]) + awarded
            lvl_info = compute_level_and_stage(new_total, self.growth_config.level_thresholds)
            self.repo.update_plant_state(
                username,
                total_growth_points=new_total,
                current_level=lvl_info["level"],
                growth_stage=lvl_info["stage_key"],
                updated_at=now_ts,
            )

        return True, awarded

    def sync_growth_from_data(self, username: str = "default", now_iso: str | None = None) -> dict[str, Any]:
        """Evaluate the 5 emotional-growth dimensions from real user readings & events, and persist history."""
        now_ts = now_iso or utc_now_iso()
        date_str = now_ts[:10]
        state = self.repo.get_or_create_plant_state(username=username, now_iso=now_ts)
        readings = self.repo.get_user_readings(username, limit=500)
        history = self.repo.get_plant_history(username, limit=200)
        events = history["events"]

        # 1. Emotional Awareness (text/multimodal observations; never facial-only alone)
        non_face_only_readings = [r for r in readings if r.get("mode") != "face_only" or r.get("text_result")]
        distinct_emotions = {str(r["aggregated_result"]).lower() for r in readings}
        awareness: float | None = None
        if len(readings) >= 3:
            obs_score = min(65.0, len(readings) * 3.5)
            div_score = min(35.0, len(distinct_emotions) * 7.0)
            awareness = round(min(100.0, obs_score + div_score), 1)

        # 2. Emotional Regulation (recovery transitions after negative spikes)
        regulation: float | None = None
        if len(readings) >= 4:
            neg_indices = [i for i, r in enumerate(readings) if r.get("aggregated_valence") == "negative"]
            if neg_indices:
                recoveries = 0
                for idx in neg_indices:
                    window = readings[idx + 1 : idx + 5]
                    if any(w.get("aggregated_valence") in ("neutral", "positive") for w in window):
                        recoveries += 1
                ratio = recoveries / len(neg_indices)
                regulation = round(min(100.0, 40.0 + ratio * 60.0), 1)
                if recoveries >= 1:
                    self.record_meaningful_event(
                        username=username,
                        event_type="improved_recovery",
                        description="Improved emotional recovery observed after a difficult episode.",
                        event_key=f"recovery_{date_str}",
                        now_iso=now_ts,
                    )
            else:
                regulation = round(min(100.0, 55.0 + min(45.0, len(readings) * 2.0)), 1)

        # 3. Self-Reflection (recorded reflection/trigger/FTBA events)
        reflection_events = [
            e
            for e in events
            if e["event_type"]
            in ("valid_reflection", "trigger_identified", "automatic_thought_identified", "constructive_response", "ftba_reflection")
        ]
        reflection: float | None = None
        if reflection_events or len(non_face_only_readings) >= 3:
            refl_pts = len(reflection_events) * 16.0 + min(30.0, len(non_face_only_readings) * 2.5)
            reflection = round(min(100.0, refl_pts), 1)

        # 4. Resilience (continuing tracking/reflection during or after difficult emotions)
        resilience: float | None = None
        if len(readings) >= 4:
            has_negative = any(r.get("aggregated_valence") == "negative" for r in readings)
            if has_negative:
                resilience = round(min(100.0, 45.0 + len(reflection_events) * 10.0 + min(30.0, len(readings) * 1.5)), 1)
            else:
                resilience = round(min(100.0, 50.0 + len(reflection_events) * 10.0), 1)

        # 5. Consistency (distinct active days without punishing missed days)
        active_days = {str(r["timestamp"])[:10] for r in readings} | {
            str(e["created_at"])[:10] for e in reflection_events
        }
        consistency: float | None = None
        if active_days:
            consistency = round(min(100.0, len(active_days) * 15.0 + min(25.0, len(readings) * 1.0)), 1)

        # Award daily tracking habit once per day when >= 3 non-face-only readings exist
        if len(non_face_only_readings) >= 3:
            self.record_meaningful_event(
                username=username,
                event_type="consistent_habit",
                description="Consistent daily emotional tracking recorded.",
                event_key=f"habit_{date_str}",
                now_iso=now_ts,
            )

        dim_map = {
            "awareness": awareness,
            "regulation": regulation,
            "reflection": reflection,
            "resilience": resilience,
            "consistency": consistency,
        }
        observed = {k: v for k, v in dim_map.items() if v is not None}
        if observed:
            weight_sum = sum(self.growth_config.weights[k] for k in observed)
            overall = sum(observed[k] * self.growth_config.weights[k] for k in observed) / weight_sum
            overall_score = round(min(100.0, max(0.0, overall)), 1)
        else:
            overall_score = 0.0

        # Refresh state after potential point awards
        state = self.repo.get_or_create_plant_state(username=username, now_iso=now_ts)
        lvl_info = compute_level_and_stage(state["total_growth_points"], self.growth_config.level_thresholds)
        earned_today = self.repo.get_daily_growth_points(username, date_str)

        self.repo.upsert_emotional_growth_history(
            username=username,
            date_str=date_str,
            awareness_score=awareness,
            regulation_score=regulation,
            reflection_score=reflection,
            resilience_score=resilience,
            consistency_score=consistency,
            overall_growth_score=overall_score,
            growth_points_earned=earned_today,
            created_at=now_ts,
        )

        updated = self.repo.update_plant_state(
            username,
            current_level=lvl_info["level"],
            growth_stage=lvl_info["stage_key"],
            current_growth_score=overall_score,
            awareness_score=awareness,
            regulation_score=regulation,
            reflection_score=reflection,
            resilience_score=resilience,
            consistency_score=consistency,
            updated_at=now_ts,
        )
        return self._format_snapshot(username, updated, now_ts)

    def _format_snapshot(
        self,
        username: str,
        state: dict[str, Any],
        now_ts: str,
        *,
        auto_watered: bool = False,
        manual_watered: bool = False,
    ) -> dict[str, Any]:
        lvl_info = compute_level_and_stage(state["total_growth_points"], self.growth_config.level_thresholds)
        created_dt = _parse_iso(state["created_at"])
        now_dt = _parse_iso(now_ts)
        days_active = max(0, (now_dt.date() - created_dt.date()).days)

        dims = {
            "awareness": state.get("awareness_score"),
            "regulation": state.get("regulation_score"),
            "reflection": state.get("reflection_score"),
            "resilience": state.get("resilience_score"),
            "consistency": state.get("consistency_score"),
        }
        insufficient = [k for k, v in dims.items() if v is None]

        history = self.repo.get_plant_history(username, limit=15)
        insights = self._derive_insights(dims, history["events"], float(state["current_water_level"]))

        water_lvl = float(state["current_water_level"])
        return {
            "username": username,
            **lvl_info,
            "current_growth_score": round(float(state["current_growth_score"]), 1),
            "dimensions": dims,
            "insufficiently_observed": insufficient,
            "water_level": round(water_lvl, 1),
            "max_water_capacity": round(float(state["max_water_capacity"]), 1),
            "water_status": classify_water_status(water_lvl),
            "water_consumption_per_hour": round(
                self.water_config.consumption_per_hour * (1.0 + 0.08 * (lvl_info["stage_index"] - 1)), 2
            ),
            "auto_water_threshold": self.water_config.auto_water_threshold,
            "auto_watered_now": auto_watered,
            "manual_watered_now": manual_watered,
            "days_since_created": days_active,
            "created_at": state["created_at"],
            "updated_at": state["updated_at"],
            "last_automatic_watering_at": state.get("last_automatic_watering_at"),
            "last_manual_watering_at": state.get("last_manual_watering_at"),
            "insights": insights,
        }

    @staticmethod
    def _derive_insights(
        dims: dict[str, float | None],
        recent_events: list[dict[str, Any]],
        water_level: float,
    ) -> list[str]:
        """Derive factual insights strictly from observed metrics and events."""
        insights: list[str] = []
        if dims.get("awareness") is not None and dims["awareness"] >= 50.0:
            insights.append("Consistent emotional tracking contributed to stronger emotional awareness.")
        if dims.get("regulation") is not None and dims["regulation"] >= 60.0:
            insights.append("Your recovery after stressful emotional spikes has improved.")
        if any(e["event_type"] == "ftba_reflection" for e in recent_events):
            insights.append("You completed an FTBA reflection, supporting deeper self-understanding.")
        if any(e["event_type"] == "trigger_identified" for e in recent_events):
            insights.append("You recognised an emotional trigger in your reflections.")
        if dims.get("consistency") is not None and dims["consistency"] >= 30.0:
            insights.append("You maintained consistency in your emotional reflections.")
        if water_level < 35.0:
            insights.append("Water level is getting low; automatic watering triggers below 20%.")
        if not insights:
            insights.append("Continue tracking emotions and reflections to unlock verified growth insights.")
        return insights
