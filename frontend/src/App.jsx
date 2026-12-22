import { memo, useEffect, useRef, useState } from "react";
import EmotionWheel from "./EmotionWheel.jsx";
import ResultsCharts from "./ResultsCharts.jsx";
import PlantPage from "./components/Plant/PlantPage.jsx";

const API_BASE = "/api";

const WORKSPACE_TABS = [
  ["monitor", "Live Monitor"],
  ["plant", "Plant"],
  ["results", "Results"],
  ["config", "Configuration"],
];

const CONFIG_FIELDS = [
  ["text_weight", "Text fusion weight", "number"],
  ["face_weight", "Face fusion weight", "number"],
  ["camera_index", "Webcam index", "number"],
  ["sample_interval", "Webcam sample interval (sec)", "number"],
];

async function postJson(path, body = undefined) {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || "Request failed");
  }
  return data;
}

function fmtTs(isoStr) {
  if (!isoStr || isoStr === "—") return "—";
  try {
    return new Date(isoStr).toLocaleString();
  } catch {
    return isoStr;
  }
}

function cap(s) {
  if (!s) return "—";
  return s.charAt(0).toUpperCase() + s.slice(1);
}

const ConfigPanel = memo(function ConfigPanel({ cfgDraft, setCfgDraft, onApply, onTestAudio }) {
  return (
    <section className="panel" role="tabpanel" id="panel-config" aria-labelledby="tab-config">
      <h2 className="panel-title">
        <span className="title-dot" />
        Camera &amp; Fusion Configuration
      </h2>
      <div className="config-grid">
        {CONFIG_FIELDS.map(([key, label, inputType]) => (
          <div className="field" key={key}>
            <label htmlFor={`cfg-${key}`}>{label}</label>
            <input
              id={`cfg-${key}`}
              type={inputType}
              step={inputType === "number" ? "any" : undefined}
              value={cfgDraft[key] ?? ""}
              onChange={(e) =>
                setCfgDraft((prev) => ({ ...prev, [key]: e.target.value }))
              }
            />
          </div>
        ))}
      </div>

      <h3 className="panel-title" style={{ marginTop: 18 }}>
        <span className="title-dot" />
        Audio Feedback (90-second window)
      </h3>
      <div className="audio-config-box">
        <label className="checkbox-row" htmlFor="cfg-audio-enabled" style={{ marginBottom: 10 }}>
          <input
            id="cfg-audio-enabled"
            type="checkbox"
            checked={Boolean(cfgDraft.audio_enabled ?? true)}
            onChange={(e) =>
              setCfgDraft((prev) => ({ ...prev, audio_enabled: e.target.checked }))
            }
          />
          Audio feedback enabled ({cfgDraft.audio_enabled ?? true ? "ON" : "OFF"})
        </label>

        <div className="field" style={{ maxWidth: 320, marginBottom: 12 }}>
          <label htmlFor="cfg-audio-volume">
            Audio volume: {cfgDraft.audio_volume ?? 50}%
          </label>
          <input
            id="cfg-audio-volume"
            type="range"
            min="0"
            max="100"
            step="1"
            className="range-input"
            value={cfgDraft.audio_volume ?? 50}
            onChange={(e) =>
              setCfgDraft((prev) => ({ ...prev, audio_volume: Number(e.target.value) }))
            }
          />
        </div>

        <div className="btn-group">
          <button
            type="button"
            className="btn"
            onClick={() => onTestAudio("positive_chime")}
          >
            Test Positive Chime
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => onTestAudio("negative_alert")}
          >
            Test Negative Alert
          </button>
        </div>
      </div>

      <button type="button" className="btn btn-primary" style={{ marginTop: 16 }} onClick={onApply}>
        Apply configuration
      </button>
    </section>
  );
});

export default function App() {
  const [state, setState] = useState(null);
  const [activeTab, setActiveTab] = useState("monitor");
  const [errorMsg, setErrorMsg] = useState("");
  const [cfgDraft, setCfgDraft] = useState(null);
  const [resultsData, setResultsData] = useState(null);
  const [resultsLoading, setResultsLoading] = useState(false);
  const plantRefreshRef = useRef(null);

  // Auth form state
  const [authMode, setAuthMode] = useState("login"); // "login" | "register"
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");

  const [theme, setTheme] = useState(
    () => document.documentElement.getAttribute("data-theme") || "light"
  );

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    setTheme(next);
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("moodbloom:theme:v1", next);
    } catch {
      // ignore storage failure
    }
  };

  const fetchState = async () => {
    try {
      const res = await fetch(`${API_BASE}/state`);
      if (!res.ok) return;
      const data = await res.json();
      setState(data);
      setCfgDraft((prev) => prev || data.config);
    } catch {
      // Backend still starting
    }
  };

  const fetchResults = async () => {
    setResultsLoading(true);
    try {
      const res = await fetch(`${API_BASE}/results`);
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to load results");
      }
      setResultsData(data);
    } catch (err) {
      setErrorMsg(err.message || String(err));
    } finally {
      setResultsLoading(false);
    }
  };

  useEffect(() => {
    fetchState();
    const timer = setInterval(fetchState, 1000);
    return () => clearInterval(timer);
  }, []);

  const runAction = async (fn) => {
    setErrorMsg("");
    try {
      const next = await fn();
      if (next) setState(next);
    } catch (err) {
      setErrorMsg(err.message || String(err));
    }
  };

  const handleAuthSubmit = async (e) => {
    e.preventDefault();
    const endpoint = authMode === "register" ? "/auth/register" : "/auth/login";
    await runAction(async () => {
      const next = await postJson(endpoint, { username, password });
      setPassword("");
      setActiveTab("monitor");
      setResultsData(null);
      return next;
    });
  };

  if (!state) {
    return (
      <div className="app-shell">
        <div className="app-container">
          <div className="panel">Connecting to MoodBloom backend...</div>
        </div>
      </div>
    );
  }

  const snap = state.status;
  const sessionStatus = snap.session_status;
  const isActive = sessionStatus === "active";
  const isPaused = sessionStatus === "paused";
  const isRunning = isActive || isPaused;
  const mode = snap.monitoring_mode || "idle";
  const camOn = Boolean(snap.camera_running);

  const dur = Number(snap.duration_seconds || 0);
  const mins = String(Math.floor(dur / 60)).padStart(2, "0");
  const secs = String(dur % 60).padStart(2, "0");

  const fused = state.latest_fused;
  const activeEmotion = fused?.status === "ok" ? fused.emotion.toLowerCase() : "neutral";
  const detectedEmotion = fused?.status === "ok" ? fused.emotion : null;
  const detectedConfidence = fused?.status === "ok" ? fused.confidence : null;
  const fusedSources =
    fused?.available_sources?.map((s) => (s === "face" ? "camera" : s)).join(", ") || "none";
  const score = state.latest_score || { current_score: 0, previous_score: 0, score_change: 0 };

  return (
    <div className="app-shell" data-emotion={activeEmotion}>
      <div className="ambient-bg" aria-hidden="true">
        <div className="orb orb-1" />
        <div className="orb orb-2" />
        <div className="orb orb-3" />
      </div>
      <a href="#main-content" className="skip-link">
        Skip to workspace
      </a>

      <div className="app-container">
        <header className="header">
          <div>
            <h1 className="brand-title">✿ MoodBloom</h1>
            <p className="brand-sub">
              Multimodal emotional monitoring with real-time keystroke &amp; facial analysis
            </p>
          </div>

          <div className="header-actions">
            {state.current_user && (
              <>
                <span className="status-pill" aria-label="Session status">
                  <span className={`status-dot ${sessionStatus}`} />
                  {cap(sessionStatus)} · {mins}:{secs}
                </span>
                <span className="status-pill" aria-label="Signed in user">
                  User: {state.current_user}
                </span>
                <button
                  type="button"
                  className="btn"
                  onClick={() =>
                    runAction(async () => {
                      const next = await postJson("/auth/logout");
                      setResultsData(null);
                      return next;
                    })
                  }
                >
                  Sign out
                </button>
              </>
            )}
            <button
              type="button"
              className="btn"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? "☀ Light theme" : "☾ Dark theme"}
            </button>
          </div>
        </header>

        {errorMsg && (
          <div className="feedback-bar error" role="alert" aria-live="assertive">
            {errorMsg}
          </div>
        )}

        {!state.current_user ? (
          <main id="main-content" className="auth-wrap">
            <section className="panel auth-card" aria-label="Sign in">
              <h2 className="panel-title">
                <span className="title-dot" />
                {authMode === "login" ? "Sign in to MoodBloom" : "Create MoodBloom account"}
              </h2>
              <p className="card-meta" style={{ marginBottom: 14 }}>
                Your text, camera, and aggregated emotion readings are stored under your account for
                personalized growth analytics.
              </p>

              <form onSubmit={handleAuthSubmit} className="auth-form">
                <div className="field">
                  <label htmlFor="auth-username">Username</label>
                  <input
                    id="auth-username"
                    type="text"
                    required
                    minLength={2}
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                    placeholder="Enter username"
                  />
                </div>
                <div className="field">
                  <label htmlFor="auth-password">Password</label>
                  <input
                    id="auth-password"
                    type="password"
                    required
                    minLength={4}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="Enter password"
                  />
                </div>
                <div className="btn-group" style={{ marginTop: 6 }}>
                  <button type="submit" className="btn btn-primary">
                    {authMode === "login" ? "Sign in" : "Create account"}
                  </button>
                  <button
                    type="button"
                    className="btn"
                    onClick={() => {
                      setErrorMsg("");
                      setAuthMode((m) => (m === "login" ? "register" : "login"));
                    }}
                  >
                    {authMode === "login" ? "Need an account? Register" : "Already have an account? Sign in"}
                  </button>
                </div>
              </form>
            </section>
          </main>
        ) : (
          <>
            <nav className="tabs" role="tablist" aria-label="Workspace views">
              {WORKSPACE_TABS.map(([id, label]) => (
                <button
                  key={id}
                  id={`tab-${id}`}
                  type="button"
                  role="tab"
                  aria-selected={activeTab === id}
                  aria-controls={`panel-${id}`}
                  className={`tab-btn ${activeTab === id ? "active" : ""}`}
                  onClick={() => {
                    setActiveTab(id);
                    if (id === "results") {
                      fetchResults();
                    } else if (id === "plant" && plantRefreshRef.current) {
                      plantRefreshRef.current();
                    }
                  }}
                >
                  {label}
                </button>
              ))}
            </nav>

            {activeTab === "monitor" ? (
              <main className="main-split" id="main-content">
                <aside className="left-pane" aria-label="Interactive Emotion Wheel">
                  <EmotionWheel
                    detectedEmotion={detectedEmotion}
                    detectedConfidence={detectedConfidence}
                    theme={theme}
                  />
                </aside>

                <section className="right-pane" aria-label="Monitoring & Analytics">
                  <div role="tabpanel" id="panel-monitor" aria-labelledby="tab-monitor">
                    <section className="panel controls-stack">
                      <div className="control-groups">
                        <div className="segmented" role="group" aria-label="Monitoring mode">
                          <button
                            type="button"
                            className={`btn btn-primary ${isRunning && mode === "both" ? "btn-active-mode" : ""}`}
                            disabled={isRunning && mode === "both"}
                            onClick={() => runAction(() => postJson("/monitoring/start", { mode: "both" }))}
                          >
                            Start Monitoring
                          </button>
                          <button
                            type="button"
                            className={`btn ${isRunning && mode === "face_only" ? "btn-active-mode" : ""}`}
                            disabled={isRunning && mode === "face_only"}
                            onClick={() => runAction(() => postJson("/monitoring/start", { mode: "face_only" }))}
                          >
                            No Text Monitoring (Face Only)
                          </button>
                          <button
                            type="button"
                            className={`btn ${isRunning && mode === "text_only" ? "btn-active-mode" : ""}`}
                            disabled={isRunning && mode === "text_only"}
                            onClick={() => runAction(() => postJson("/monitoring/start", { mode: "text_only" }))}
                          >
                            No Camera Monitoring (Text Only)
                          </button>
                        </div>

                        <div className="btn-group" role="group" aria-label="Session lifecycle">
                          <button
                            type="button"
                            className="btn"
                            disabled={!isActive}
                            onClick={() => runAction(() => postJson("/monitoring/pause"))}
                          >
                            Pause
                          </button>
                          <button
                            type="button"
                            className="btn"
                            disabled={!isPaused}
                            onClick={() => runAction(() => postJson("/monitoring/resume"))}
                          >
                            Resume
                          </button>
                          <button
                            type="button"
                            className="btn btn-danger"
                            disabled={!isRunning}
                            onClick={() => runAction(() => postJson("/monitoring/stop"))}
                          >
                            Stop Monitoring
                          </button>
                        </div>

                        <div className="btn-group" role="group" aria-label="Camera controls">
                          <button
                            type="button"
                            className="btn"
                            disabled={!isRunning || camOn}
                            onClick={() => runAction(() => postJson("/camera/start"))}
                          >
                            Start Webcam
                          </button>
                          <button
                            type="button"
                            className="btn"
                            disabled={!camOn}
                            onClick={() => runAction(() => postJson("/camera/stop"))}
                          >
                            Stop Webcam
                          </button>
                        </div>
                      </div>

                      <div className="card-meta" style={{ margin: 0 }}>
                        <strong>Session:</strong> {snap.session_id} · <strong>Mode:</strong> {mode} ·{" "}
                        <strong>Keylogger:</strong> {snap.keyboard_running ? "active" : "stopped"} ·{" "}
                        <strong>Webcam:</strong> {camOn ? "active" : "stopped"} ·{" "}
                        <strong>Obs:</strong> {snap.total_observations} · <strong>Preds:</strong>{" "}
                        {snap.total_predictions}
                      </div>
                    </section>

                    <div className="feedback-bar" role="status" aria-live="polite">
                      {state.feedback}
                    </div>

                    <div className="cards-grid">
                      <section className="panel card-interactive card-highlight">
                        <h2 className="panel-title">
                          <span className="title-dot" />
                          Cumulative emotion (Aggregated)
                        </h2>
                        <div className="card-big">
                          {fused && fused.status === "ok"
                            ? `${cap(fused.emotion)} (${(fused.confidence * 100).toFixed(1)}%)`
                            : "—"}
                        </div>
                        <div className="meter-track" aria-hidden="true">
                          <div
                            className="meter-fill"
                            style={{
                              width: `${
                                fused && fused.status === "ok"
                                  ? Math.min(100, Math.max(4, fused.confidence * 100))
                                  : 0
                              }%`,
                            }}
                          />
                        </div>
                        <div className="card-meta">
                          Sources: {fused?.status === "ok" ? fusedSources : "none"}
                        </div>
                        <div className="card-meta">
                          Valence: {fused?.status === "ok" ? fused.valence : "—"}
                          {fused?.contradiction_detected ? " · Contradiction detected" : ""}
                        </div>
                      </section>

                      <section className="panel card-interactive">
                        <h2 className="panel-title">
                          <span className="title-dot" />
                          Cumulative negative score
                        </h2>
                        <div className="card-big">{score.current_score.toFixed(2)} / 100</div>
                        <div className="meter-track" aria-hidden="true">
                          <div
                            className="meter-fill"
                            style={{
                              width: `${Math.min(100, Math.max(0, score.current_score))}%`,
                            }}
                          />
                        </div>
                        <div className="card-meta">
                          Previous: {score.previous_score.toFixed(2)} · Change:{" "}
                          {score.score_change >= 0 ? "+" : ""}
                          {score.score_change.toFixed(2)}
                        </div>
                        <div className="card-meta">
                          Experimental metric only; not a clinical assessment.
                        </div>
                      </section>

                      <section className="panel card-interactive">
                        <h2 className="panel-title">
                          <span className="title-dot" />
                          Text emotion (Background keylogger)
                        </h2>
                        <div className="card-big">
                          {isRunning && mode === "face_only"
                            ? "Disabled"
                            : state.latest_text
                            ? cap(state.latest_text.emotion)
                            : "—"}
                        </div>
                        <div className="meter-track" aria-hidden="true">
                          <div
                            className="meter-fill"
                            style={{
                              width: `${
                                state.latest_text && !(isRunning && mode === "face_only")
                                  ? Math.min(100, Math.max(4, state.latest_text.confidence * 100))
                                  : 0
                              }%`,
                            }}
                          />
                        </div>
                        <div className="card-meta">
                          Confidence:{" "}
                          {state.latest_text ? `${(state.latest_text.confidence * 100).toFixed(1)}%` : "—"}
                        </div>
                        <div className="card-meta">
                          Timestamp:{" "}
                          {isRunning && mode === "face_only"
                            ? "Text monitoring disabled (Face Only mode)"
                            : state.latest_text
                            ? fmtTs(state.latest_text.timestamp)
                            : "—"}
                        </div>
                      </section>

                      <section className="panel card-interactive">
                        <h2 className="panel-title">
                          <span className="title-dot" />
                          Facial expression (Webcam)
                        </h2>
                        <div className="card-big">
                          {isRunning && mode === "text_only"
                            ? "Disabled"
                            : state.latest_face
                            ? cap(state.latest_face.emotion)
                            : state.face_info.toLowerCase().includes("no face") ||
                              state.face_info.toLowerCase().includes("blurry") ||
                              state.face_info.toLowerCase().includes("unclear")
                            ? "No Face"
                            : "—"}
                        </div>
                        <div className="meter-track" aria-hidden="true">
                          <div
                            className="meter-fill"
                            style={{
                              width: `${
                                state.latest_face && !(isRunning && mode === "text_only")
                                  ? Math.min(100, Math.max(4, state.latest_face.confidence * 100))
                                  : 0
                              }%`,
                            }}
                          />
                        </div>
                        <div className="card-meta">
                          Confidence:{" "}
                          {state.latest_face ? `${(state.latest_face.confidence * 100).toFixed(1)}%` : "—"}
                        </div>
                        <div className="card-meta">{state.face_info}</div>
                      </section>
                    </div>
                  </div>
                </section>
              </main>
            ) : (
              <main id="main-content">
                {activeTab === "plant" && (
                  <PlantPage onRefreshRef={plantRefreshRef} />
                )}

                {activeTab === "results" && (
                  <ResultsCharts
                    results={resultsData}
                    loading={resultsLoading}
                    onRefresh={fetchResults}
                  />
                )}

                {activeTab === "config" && cfgDraft && (
                  <ConfigPanel
                    cfgDraft={cfgDraft}
                    setCfgDraft={setCfgDraft}
                    onTestAudio={(sound) =>
                      runAction(async () => {
                        await postJson("/audio/test", { sound });
                        return null;
                      })
                    }
                    onApply={() =>
                      runAction(() =>
                        postJson("/config", {
                          planned_ml: Number(cfgDraft.planned_ml),
                          score_threshold: Number(cfgDraft.score_threshold),
                          base_reduction_pct: Number(cfgDraft.base_reduction_pct),
                          max_reduction_pct: Number(cfgDraft.max_reduction_pct),
                          min_safe_ml: Number(cfgDraft.min_safe_ml),
                          max_safe_ml: Number(cfgDraft.max_safe_ml),
                          pump_flow_rate:
                            String(cfgDraft.pump_flow_rate ?? "").trim() === ""
                              ? null
                              : Number(cfgDraft.pump_flow_rate),
                          text_weight: Number(cfgDraft.text_weight),
                          face_weight: Number(cfgDraft.face_weight),
                          camera_index: parseInt(cfgDraft.camera_index, 10),
                          sample_interval: Number(cfgDraft.sample_interval),
                          audio_enabled: Boolean(cfgDraft.audio_enabled ?? true),
                          audio_volume: Number(cfgDraft.audio_volume ?? 50),
                        })
                      )
                    }
                  />
                )}
              </main>
            )}
          </>
        )}
      </div>
    </div>
  );
}
