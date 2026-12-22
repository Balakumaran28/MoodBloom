import { memo } from "react";

const EMOTION_COLORS = {
  joy: "#FFD166",
  love: "#F4A2B8",
  surprise: "#00F5D4",
  neutral: "#C8C2BC",
  sadness: "#4A6FA5",
  fear: "#5C5470",
  anger: "#D90429",
  disgust: "#9ACD32",
};

function cap(s) {
  if (!s) return "—";
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function fmtTs(isoStr) {
  if (!isoStr) return "—";
  try {
    return new Date(isoStr).toLocaleString();
  } catch {
    return isoStr;
  }
}

function polar(cx, cy, r, deg) {
  const rad = ((deg - 90) * Math.PI) / 180;
  return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
}

function pieArc(cx, cy, r, startDeg, endDeg) {
  if (endDeg - startDeg >= 359.99) {
    return `M ${cx} ${cy - r} A ${r} ${r} 0 1 1 ${cx - 0.01} ${cy - r} Z`;
  }
  const p1 = polar(cx, cy, r, startDeg);
  const p2 = polar(cx, cy, r, endDeg);
  const large = endDeg - startDeg > 180 ? 1 : 0;
  return `M ${cx} ${cy} L ${p1.x.toFixed(2)} ${p1.y.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${p2.x.toFixed(2)} ${p2.y.toFixed(2)} Z`;
}

const ResultsCharts = memo(function ResultsCharts({ results, loading, onRefresh }) {
  if (loading && !results) {
    return (
      <section className="panel" role="tabpanel" id="panel-results" aria-labelledby="tab-results">
        <p className="card-meta">Loading your emotion analytics from database...</p>
      </section>
    );
  }

  const total = results?.total_readings || 0;
  const distribution = results?.distribution || [];
  const dominant = results?.dominant_emotion;
  const growth = results?.growth_series || [];
  const readings = results?.readings || [];

  // Build Pie slices
  let angleAcc = 0;
  const slices = distribution.map((item) => {
    const sweep = total > 0 ? (item.count / total) * 360 : 0;
    const start = angleAcc;
    angleAcc += sweep;
    return {
      ...item,
      startDeg: start,
      endDeg: angleAcc,
      color: EMOTION_COLORS[item.emotion] || "#94a3b8",
    };
  });

  // Build Line chart coordinates (viewBox 520 x 230)
  const W = 520;
  const H = 220;
  const PAD_L = 42;
  const PAD_R = 16;
  const PAD_T = 18;
  const PAD_B = 28;
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;

  const toX = (idx) => {
    if (growth.length <= 1) return PAD_L + plotW / 2;
    return PAD_L + (idx / (growth.length - 1)) * plotW;
  };
  const toY = (score) => PAD_T + plotH - (Math.min(100, Math.max(0, score)) / 100) * plotH;

  const avgPoints = growth.map((pt, idx) => `${toX(idx).toFixed(1)},${toY(pt.growth_avg).toFixed(1)}`);
  const areaPath =
    growth.length > 0
      ? `M ${toX(0).toFixed(1)},${(PAD_T + plotH).toFixed(1)} L ${avgPoints.join(" L ")} L ${toX(
          growth.length - 1
        ).toFixed(1)},${(PAD_T + plotH).toFixed(1)} Z`
      : "";

  const latestAvg = growth.length > 0 ? growth[growth.length - 1].growth_avg : null;
  const firstAvg = growth.length > 0 ? growth[0].growth_avg : null;
  const delta = latestAvg != null && firstAvg != null ? latestAvg - firstAvg : 0;

  return (
    <div role="tabpanel" id="panel-results" aria-labelledby="tab-results" className="results-stack">
      <section className="panel results-header-bar">
        <div>
          <h2 className="panel-title" style={{ marginBottom: 2 }}>
            <span className="title-dot" />
            Emotion Analytics for {results?.username}
          </h2>
          <p className="card-meta" style={{ margin: 0 }}>
            Total recorded readings: <strong>{total}</strong>
            {dominant ? (
              <>
                {" "}· Maximum emotion: <strong>{cap(dominant.emotion)}</strong> ({dominant.percentage}%)
              </>
            ) : null}
          </p>
        </div>
        <button type="button" className="btn" onClick={onRefresh}>
          {loading ? "Refreshing..." : "Refresh results"}
        </button>
      </section>

      {total === 0 ? (
        <section className="panel">
          <p className="card-meta">
            No emotion readings stored yet for this account. Start monitoring to record readings, then
            open Results again.
          </p>
        </section>
      ) : (
        <>
          <div className="cards-grid">
            <section className="panel card-interactive">
              <h3 className="panel-title">
                <span className="title-dot" />
                Emotion Distribution (Maximum Emotion)
              </h3>
              <div className="pie-layout">
                <svg viewBox="0 0 220 220" className="pie-svg" role="img" aria-label="Emotion distribution pie chart">
                  {slices.map((sl) => (
                    <path
                      key={sl.emotion}
                      d={pieArc(110, 110, 96, sl.startDeg, sl.endDeg)}
                      fill={sl.color}
                      stroke="var(--surface-solid)"
                      strokeWidth="2"
                      className="pie-slice"
                    >
                      <title>{`${cap(sl.emotion)}: ${sl.count} (${sl.percentage}%)`}</title>
                    </path>
                  ))}
                  <circle cx="110" cy="110" r="46" fill="var(--surface-solid)" />
                  <text
                    x="110"
                    y="104"
                    textAnchor="middle"
                    fontSize="12"
                    fontWeight="700"
                    fill="var(--emotion-accent)"
                  >
                    {dominant ? cap(dominant.emotion) : "—"}
                  </text>
                  <text x="110" y="122" textAnchor="middle" fontSize="11" fill="var(--muted)">
                    {dominant ? `${dominant.percentage}% max` : ""}
                  </text>
                </svg>

                <ul className="pie-legend">
                  {slices.map((sl) => (
                    <li key={sl.emotion} className="legend-item">
                      <span className="legend-swatch" style={{ background: sl.color }} />
                      <span className="legend-name">{cap(sl.emotion)}</span>
                      <span className="legend-val">
                        {sl.count} ({sl.percentage}%)
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            </section>

            <section className="panel card-interactive">
              <h3 className="panel-title">
                <span className="title-dot" />
                Mindset Growth Toward Balanced &amp; Positive
              </h3>
              <div className="card-meta" style={{ marginBottom: 6 }}>
                Current mindset index: <strong>{latestAvg != null ? `${latestAvg} / 100` : "—"}</strong>{" "}
                ({delta >= 0 ? `+${delta.toFixed(1)}` : delta.toFixed(1)} trend)
              </div>
              <svg viewBox={`0 0 ${W} ${H}`} className="line-svg" role="img" aria-label="Mindset growth line chart">
                <defs>
                  <linearGradient id="mindsetFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="var(--emotion-accent)" stopOpacity="0.35" />
                    <stop offset="100%" stopColor="var(--emotion-accent)" stopOpacity="0.02" />
                  </linearGradient>
                </defs>

                {[
                  [100, "Positive (100)"],
                  [50, "Balanced (50)"],
                  [0, "Negative (0)"],
                ].map(([val, lbl]) => {
                  const y = toY(val);
                  return (
                    <g key={val}>
                      <line
                        x1={PAD_L}
                        y1={y}
                        x2={W - PAD_R}
                        y2={y}
                        stroke="var(--border)"
                        strokeDasharray={val === 50 ? "5 4" : "2 4"}
                      />
                      <text x={PAD_L - 6} y={y + 4} textAnchor="end" fontSize="9.5" fill="var(--muted)">
                        {val}
                      </text>
                    </g>
                  );
                })}

                <text x={PAD_L + 4} y={toY(50) - 5} fontSize="9.5" fill="var(--muted)">
                  Balanced baseline
                </text>

                {areaPath && <path d={areaPath} fill="url(#mindsetFill)" />}
                {avgPoints.length > 1 && (
                  <polyline
                    fill="none"
                    stroke="var(--emotion-accent)"
                    strokeWidth="2.8"
                    strokeLinejoin="round"
                    strokeLinecap="round"
                    points={avgPoints.join(" ")}
                  />
                )}
                {growth.map((pt, idx) => (
                  <circle
                    key={pt.index}
                    cx={toX(idx)}
                    cy={toY(pt.growth_avg)}
                    r="3.6"
                    fill="var(--surface-solid)"
                    stroke="var(--emotion-accent)"
                    strokeWidth="2"
                  >
                    <title>{`#${pt.index} ${cap(pt.emotion)} (${pt.valence}) — Mindset Avg: ${pt.growth_avg}`}</title>
                  </circle>
                ))}
              </svg>
            </section>
          </div>

          <section className="panel">
            <h3 className="panel-title">
              <span className="title-dot" />
              Stored User Emotion Readings
            </h3>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Timestamp</th>
                    <th>Mode</th>
                    <th>Text Result</th>
                    <th>Vision Result</th>
                    <th>Aggregated Result</th>
                  </tr>
                </thead>
                <tbody>
                  {readings.map((r) => (
                    <tr key={r.id}>
                      <td>{fmtTs(r.timestamp)}</td>
                      <td>{r.mode}</td>
                      <td>{r.text_result ? cap(r.text_result) : "NULL"}</td>
                      <td>{r.vision_result ? cap(r.vision_result) : "NULL"}</td>
                      <td>
                        <strong>{cap(r.aggregated_result)}</strong> ({(r.aggregated_confidence * 100).toFixed(1)}%)
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
});

export default ResultsCharts;
