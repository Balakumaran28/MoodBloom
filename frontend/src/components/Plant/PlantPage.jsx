import { memo, useEffect, useState } from "react";
import DigitalPlant from "./DigitalPlant.jsx";
import PlantEnvironment from "./PlantEnvironment.jsx";

const DIMENSION_LABELS = [
  ["awareness", "Emotional awareness (25%)"],
  ["regulation", "Emotional regulation (25%)"],
  ["reflection", "Self-reflection (20%)"],
  ["resilience", "Resilience (20%)"],
  ["consistency", "Consistency (10%)"],
];

const REFLECTION_TYPES = [
  ["valid_reflection", "Emotional reflection (+5 pts)"],
  ["trigger_identified", "Identified trigger (+3 pts)"],
  ["automatic_thought_identified", "Automatic thought (+3 pts)"],
  ["constructive_response", "Constructive response (+4 pts)"],
  ["ftba_reflection", "Weekly FTBA reflection (+10 pts)"],
];

function fmtTs(isoStr) {
  if (!isoStr) return "—";
  try {
    return new Date(isoStr).toLocaleString();
  } catch {
    return isoStr;
  }
}

const PlantPage = memo(function PlantPage({ onRefreshRef }) {
  const [plant, setPlant] = useState(null);
  const [history, setHistory] = useState({ growth_history: [], events: [] });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [isWateringAnim, setIsWateringAnim] = useState(false);

  // Explicit verified reflection form
  const [reflType, setReflType] = useState("valid_reflection");
  const [reflNote, setReflNote] = useState("");

  const loadPlantData = async () => {
    setLoading(true);
    setError("");
    try {
      const [sRes, hRes] = await Promise.all([
        fetch("/api/plant/state"),
        fetch("/api/plant/history"),
      ]);
      const sData = await sRes.json();
      const hData = await hRes.json();
      if (!sRes.ok) throw new Error(sData.detail || "Failed to load plant state");
      if (!hRes.ok) throw new Error(hData.detail || "Failed to load plant history");

      setPlant(sData);
      setHistory(hData);
      if (sData.auto_watered_now) {
        setIsWateringAnim(true);
        setTimeout(() => setIsWateringAnim(false), 3000);
      }
    } catch (err) {
      setError(err.message || String(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadPlantData();
    if (onRefreshRef) onRefreshRef.current = loadPlantData;
  }, []);

  const handleWaterPlant = async () => {
    setError("");
    try {
      const res = await fetch("/api/plant/water", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Unable to water plant");
      setPlant(data);
      setIsWateringAnim(true);
      setTimeout(() => setIsWateringAnim(false), 3000);
      const hRes = await fetch("/api/plant/history");
      if (hRes.ok) setHistory(await hRes.json());
    } catch (err) {
      setError(err.message || String(err));
    }
  };

  const handleSyncReflection = async (e) => {
    e.preventDefault();
    setError("");
    try {
      const cleanNote = reflNote.trim();
      const res = await fetch("/api/plant/sync-growth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(
          cleanNote
            ? {
                event_type: reflType,
                description: cleanNote,
                event_key: `${reflType}_${new Date().toISOString().slice(0, 10)}_${cleanNote.toLowerCase().slice(0, 40)}`,
              }
            : {}
        ),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to sync growth");
      setPlant(data);
      setReflNote("");
      const hRes = await fetch("/api/plant/history");
      if (hRes.ok) setHistory(await hRes.json());
    } catch (err) {
      setError(err.message || String(err));
    }
  };

  if (loading && !plant) {
    return (
      <section className="panel" role="tabpanel" id="panel-plant" aria-labelledby="tab-plant">
        <p className="card-meta">Loading your living digital plant...</p>
      </section>
    );
  }

  const growthHist = history.growth_history || [];
  const events = history.events || [];

  // Build historical growth SVG polyline
  const W = 520;
  const H = 190;
  const PAD_L = 38;
  const PAD_R = 14;
  const PAD_T = 16;
  const PAD_B = 24;
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;
  const toX = (idx) => (growthHist.length <= 1 ? PAD_L + plotW / 2 : PAD_L + (idx / (growthHist.length - 1)) * plotW);
  const toY = (val) => PAD_T + plotH - (Math.min(100, Math.max(0, val)) / 100) * plotH;
  const polyPts = growthHist.map((pt, i) => `${toX(i).toFixed(1)},${toY(pt.overall_growth_score).toFixed(1)}`);

  return (
    <div role="tabpanel" id="panel-plant" aria-labelledby="tab-plant" className="plant-page">
      {error && (
        <div className="feedback-bar error" role="alert">
          {error}
        </div>
      )}

      <div className="plant-hero-grid">
        {/* Left / Central Holographic Plant Stage */}
        <section className="plant-stage-card" aria-label="Digital Plant Visualization">
          <PlantEnvironment
            stageIndex={plant?.stage_index || 1}
            isWatering={isWateringAnim}
            waterLevel={plant?.water_level ?? 75}
          />
          <div className="plant-stage-overlay-top">
            <span className="plant-holo-badge">
              Stage {plant?.stage_index || 1}: {plant?.stage_label || "Seed"}
            </span>
            <span className="plant-holo-badge">Level {plant?.level || 1}</span>
          </div>

          <DigitalPlant
            stageIndex={plant?.stage_index || 1}
            level={plant?.level || 1}
            waterLevel={plant?.water_level ?? 75}
            awarenessScore={plant?.dimensions?.awareness}
            resilienceScore={plant?.dimensions?.resilience}
            isWatering={isWateringAnim}
          />

          <div className="plant-stage-overlay-bottom">
            <p className="plant-stage-desc">{plant?.stage_description}</p>
            <div className="btn-group">
              <button type="button" className="btn btn-primary" onClick={handleWaterPlant}>
                {isWateringAnim ? "Watering..." : "Water plant"}
              </button>
              <button type="button" className="btn" onClick={loadPlantData}>
                Refresh
              </button>
            </div>
          </div>
        </section>

        {/* Right Supporting Metrics */}
        <div className="plant-side-col">
          <section className="panel card-interactive">
            <h2 className="panel-title">
              <span className="title-dot" />
              Water level &amp; nurturing
            </h2>
            <div className="card-big">{plant ? `${plant.water_level.toFixed(1)}%` : "75.0%"}</div>
            <div className="meter-track" aria-hidden="true">
              <div
                className="meter-fill"
                style={{ width: `${Math.min(100, Math.max(0, plant?.water_level ?? 75))}%` }}
              />
            </div>
            <div className="card-meta">
              Status: <strong>{plant?.water_status || "optimal"}</strong> · Capacity:{" "}
              {plant?.max_water_capacity || 100}% · Consumption: {plant?.water_consumption_per_hour || 1.2}%/hr
            </div>
            <div className="card-meta">
              Auto-watering triggers below {plant?.auto_water_threshold || 20}% · Last auto:{" "}
              {fmtTs(plant?.last_automatic_watering_at)}
            </div>
          </section>

          <section className="panel card-interactive">
            <h2 className="panel-title">
              <span className="title-dot" />
              Emotional growth progression
            </h2>
            <div className="card-big">
              Level {plant?.level || 1} · {plant?.total_growth_points || 0} pts
            </div>
            <div className="meter-track" aria-hidden="true">
              <div
                className="meter-fill"
                style={{ width: `${plant?.level_progress_pct ?? 0}%` }}
              />
            </div>
            <div className="card-meta">
              Overall growth score: <strong>{plant?.current_growth_score ?? 0} / 100</strong> ·{" "}
              {plant?.next_level
                ? `${plant.points_to_next} pts to Level ${plant.next_level}`
                : "Maximum level reached"}
            </div>
            <div className="card-meta">
              Days since planted: <strong>{plant?.days_since_created ?? 0}</strong>
            </div>
          </section>

          <section className="panel">
            <h2 className="panel-title">
              <span className="title-dot" />
              Growth dimensions
            </h2>
            <div className="dim-list">
              {DIMENSION_LABELS.map(([key, label]) => {
                const val = plant?.dimensions?.[key];
                return (
                  <div key={key} className="dim-row">
                    <div className="dim-head">
                      <span>{label}</span>
                      <strong>{val != null ? `${val} / 100` : "Insufficiently observed"}</strong>
                    </div>
                    <div className="meter-track" style={{ margin: "4px 0 0" }}>
                      <div className="meter-fill" style={{ width: `${val != null ? val : 0}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </div>
      </div>

      {/* Bottom Insights, Reflection Input & History */}
      <div className="cards-grid" style={{ marginTop: 14 }}>
        <section className="panel">
          <h3 className="panel-title">
            <span className="title-dot" />
            Emotional growth insights
          </h3>
          <ul className="insight-list">
            {(plant?.insights || []).map((txt, idx) => (
              <li key={idx}>{txt}</li>
            ))}
          </ul>

          <form onSubmit={handleSyncReflection} className="reflection-form">
            <div className="field">
              <label htmlFor="refl-type">Log verified reflection / growth event</label>
              <select
                id="refl-type"
                value={reflType}
                onChange={(e) => setReflType(e.target.value)}
                className="select-input"
              >
                {REFLECTION_TYPES.map(([k, lbl]) => (
                  <option key={k} value={k}>
                    {lbl}
                  </option>
                ))}
              </select>
            </div>
            <div className="btn-group" style={{ marginTop: 8 }}>
              <input
                type="text"
                className="inline-input"
                style={{ flex: 1 }}
                placeholder="Brief reflection or trigger note..."
                value={reflNote}
                onChange={(e) => setReflNote(e.target.value)}
              />
              <button type="submit" className="btn btn-primary">
                Record &amp; sync
              </button>
            </div>
          </form>
        </section>

        <section className="panel">
          <h3 className="panel-title">
            <span className="title-dot" />
            Historical growth score
          </h3>
          {growthHist.length === 0 ? (
            <p className="card-meta">
              No historical growth snapshots yet. Your plant will develop as meaningful emotional
              observations and reflections accumulate.
            </p>
          ) : (
            <svg viewBox={`0 0 ${W} ${H}`} className="line-svg" role="img" aria-label="Historical growth chart">
              {[100, 50, 0].map((v) => (
                <g key={v}>
                  <line x1={PAD_L} y1={toY(v)} x2={W - PAD_R} y2={toY(v)} stroke="var(--border)" strokeDasharray="3 3" />
                  <text x={PAD_L - 6} y={toY(v) + 4} textAnchor="end" fontSize="9.5" fill="var(--muted)">
                    {v}
                  </text>
                </g>
              ))}
              {polyPts.length > 1 && (
                <polyline
                  fill="none"
                  stroke="var(--emotion-accent)"
                  strokeWidth="2.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  points={polyPts.join(" ")}
                />
              )}
              {growthHist.map((pt, i) => (
                <circle
                  key={pt.date}
                  cx={toX(i)}
                  cy={toY(pt.overall_growth_score)}
                  r="3.5"
                  fill="var(--surface-solid)"
                  stroke="var(--emotion-accent)"
                  strokeWidth="2"
                >
                  <title>{`${pt.date}: ${pt.overall_growth_score}/100 (+${pt.growth_points_earned} pts)`}</title>
                </circle>
              ))}
            </svg>
          )}
        </section>
      </div>

      <section className="panel" style={{ marginTop: 14 }}>
        <h3 className="panel-title">
          <span className="title-dot" />
          Plant growth &amp; watering timeline
        </h3>
        {events.length === 0 ? (
          <p className="card-meta">No plant events recorded yet.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Event</th>
                  <th>Description</th>
                  <th>Growth Pts</th>
                  <th>Water</th>
                </tr>
              </thead>
              <tbody>
                {events.slice(0, 20).map((ev) => (
                  <tr key={ev.id}>
                    <td>{fmtTs(ev.created_at)}</td>
                    <td>{ev.event_type.replaceAll("_", " ")}</td>
                    <td>{ev.event_description}</td>
                    <td>{ev.growth_points > 0 ? `+${ev.growth_points}` : "0"}</td>
                    <td>{ev.water_change !== 0 ? `${ev.water_change > 0 ? "+" : ""}${ev.water_change}%` : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
});

export default PlantPage;
