# MoodBloom — Digital Plant & Emotional Growth Architecture

MoodBloom visualizes long-term emotional development through a procedural, holographic **Digital Plant** in the React dashboard, replacing the earlier ESP32 hardware simulation.

---

## 1. Emotional Growth Engine (`core/emotional_growth_engine.py`)

Plant development is driven by five deterministic dimensions (0–100 each) rather than raw positive/negative emotion counts:

| Dimension | Weight | Basis |
|---|---:|---|
| Emotional Awareness | 25% | Valid observations & emotion diversity |
| Emotional Regulation | 25% | Recovery transitions after negative spikes |
| Self-Reflection | 20% | Verified reflection, trigger, thought & FTBA events |
| Resilience | 20% | Continued engagement through difficult periods |
| Consistency | 10% | Distinct active tracking days (missed days do not penalize) |

Dimensions lacking sufficient observations are marked **Insufficiently observed** rather than invented.

### Growth Points & Daily Cap
- `valid_reflection`: `+5` | `trigger_identified`: `+3` | `automatic_thought_identified`: `+3` | `constructive_response`: `+4` | `ftba_reflection`: `+10` | `improved_recovery`: `+5` | `consistent_habit`: `+2`
- Daily cap: `30` points/day, with `UNIQUE(username, event_key)` deduplication in SQLite.

### Levels (1–10) & Plant Stages (1–6)
- **Levels**: `L1: 0`, `L2: 50`, `L3: 120`, `L4: 220`, `L5: 350`, `L6: 500`, `L7: 700`, `L8: 950`, `L9: 1250`, `L10: 1600`.
- **Stages**: `Seed` (L1) → `Sprout` (L2) → `Young Plant` (L3–4) → `Growing Plant` (L5–6) → `Mature Plant` (L7–8) → `Flourishing Plant` (L9–10).

---

## 2. Watering Simulation
- Capacity: `100` units (`75%` initial).
- Natural consumption: `1.2` units/hour × stage multiplier (`1.0 + 0.08 * (stage_index - 1)`), computed from persisted `last_water_consumption_at` timestamps (capped at `30` units per offline gap).
- Automatic watering: triggers below `20%`, adding `+35` units (capped at `100%`).
- Manual watering: adds `+20` units (with `30s` cooldown and full-capacity guard; awards `0` growth points).

---

## 3. SQLite Tables (`storage/database.py`)
- `plant_state`: per-user level, stage, cumulative points, water level, dimension scores, and timestamps.
- `emotional_growth_history`: daily snapshots of dimension scores and overall growth score.
- `plant_events`: deduplicated growth and watering event timeline.

---

## 4. Backend APIs (`app/server.py`)
- `GET /api/plant/state` — advances consumption/auto-watering and returns full plant state.
- `GET /api/plant/history` — returns historical growth scores and plant events.
- `POST /api/plant/water` — triggers manual watering with safeguards.
- `POST /api/plant/sync-growth` — records optional verified reflection events and recalculates dimensions.

---

## 5. Frontend Rendering (`frontend/src/components/Plant/`)
- `DigitalPlant.jsx`: procedural SVG holographic plant with neon-green/cyan translucent leaves, internal veins, branches, illuminated soil/roots, water-level posture response, and gentle sway.
- `PlantEnvironment.jsx`: lightweight HTML5 `<canvas>` particle field and falling water-droplet + soil-splash animations (pauses when tab is hidden or `prefers-reduced-motion` is enabled).
- `PlantPage.jsx`: integrates the plant stage, water/growth cards, 5-dimension breakdown, insights, reflection input, historical chart, and event timeline.

---

## 6. Testing & Running
```powershell
pytest -q
cd frontend && npm run build
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```
