"""FastAPI backend server exposing MoodBloomController for the React UI."""

import queue
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ai.vision.predict import FaceAnalysisResult
from app.interface import MoodBloomController
from config.settings import BASE_DIR, DEFAULT_SETTINGS
from core.prediction import EmotionPrediction


class _StateBridge:
    """Drains controller.ui_queue in a background thread and maintains live UI state."""

    def __init__(self, controller: MoodBloomController) -> None:
        self.controller = controller
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.nlp_status: str = "NLP Model: Loading..."
        self.vision_status: str = "Vision Model: Idle (loads on camera start)"
        self.feedback: str = "Click Start Monitoring, No Text Monitoring, or No Camera Monitoring to begin."

        self.current_user: str | None = None
        self.latest_text: dict[str, Any] | None = None
        self.latest_face: dict[str, Any] | None = None
        self.face_info: str = "Camera inactive"
        self.minute_logs: list[str] = []

        log_path = controller.settings.emotion_log_path
        if log_path.exists():
            try:
                self.minute_logs = [
                    ln for ln in log_path.read_text(encoding="utf-8").splitlines()[-30:] if ln.strip()
                ]
            except Exception:
                pass

    def start(self) -> None:
        self.controller.start_background_services(load_vision=False)
        if self._thread is None or not self._thread.is_alive():
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._loop, name="MoodBloom-APIBridge", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.controller.shutdown()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                event = self.controller.ui_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                self._handle_event(event.event_type, event.payload)
            except Exception as exc:
                with self._lock:
                    self.feedback = f"Bridge error: {exc}"

    def _handle_event(self, etype: str, payload: Any) -> None:
        if etype == "model_ready":
            with self._lock:
                self.nlp_status = f"NLP Model Ready: {payload}"
        elif etype == "model_error":
            with self._lock:
                self.nlp_status = f"NLP Model Error: {payload}"
        elif etype == "vision_model_ready":
            with self._lock:
                self.vision_status = f"Vision Model Ready: {payload}"
                if self.controller.webcam.is_running and self.latest_face is None:
                    self.face_info = "Vision model ready — sampling frames..."
        elif etype == "vision_model_error":
            with self._lock:
                self.vision_status = "Vision Model Error"
                self.face_info = f"Model error: {payload}"
        elif etype == "prediction_ready":
            pred: EmotionPrediction = payload
            self.controller.session_manager.record_prediction()
            fused, _, _ = self.controller.process_prediction_through_pipeline(pred)
            with self._lock:
                self.latest_text = pred.to_dict()
                self.feedback = f"Text classified as '{pred.emotion}' ({pred.confidence * 100:.1f}%)."
            self._persist_user_reading(fused, pred.timestamp)
        elif etype == "face_prediction_ready":
            res: FaceAnalysisResult = payload
            if res.prediction is not None:
                self.controller.session_manager.record_prediction()
                fused, _, _ = self.controller.process_prediction_through_pipeline(res.prediction)
                with self._lock:
                    self.latest_face = {
                        **res.prediction.to_dict(),
                        "faces_detected": res.faces_detected,
                    }
                    self.face_info = f"Faces: {res.faces_detected} | {datetime.now().strftime('%H:%M:%S')}"
                self._persist_user_reading(fused, res.prediction.timestamp)
        elif etype == "vision_status":
            msg = str(payload)
            if any(k in msg.lower() for k in ("no face", "blurry", "unclear")):
                self.controller.clear_face_signal()
                with self._lock:
                    self.latest_face = None
            with self._lock:
                self.face_info = f"{msg} ({datetime.now().strftime('%H:%M:%S')})"
        elif etype == "vision_error":
            with self._lock:
                self.face_info = f"Camera error: {payload}"
        elif etype == "minute_log_ready":
            with self._lock:
                self.minute_logs.append(str(payload))
                self.minute_logs = self.minute_logs[-50:]
        elif etype == "minute_log_error":
            with self._lock:
                self.feedback = f"Log error: {payload}"
        elif etype in ("prediction_error", "minute_log_error"):
            with self._lock:
                self.feedback = f"Error: {payload}"

    def _persist_user_reading(self, fused: Any, timestamp: str) -> None:
        if not fused or fused.status != "ok":
            return
        with self._lock:
            username = self.current_user
            text_val = self.latest_text["emotion"] if self.latest_text else None
            face_val = self.latest_face["emotion"] if self.latest_face else None

        if not username:
            return

        mode = self.controller.monitoring_mode
        if mode == "face_only":
            text_val = None
        elif mode == "text_only":
            face_val = None

        self.controller.repository.save_user_reading(
            username=username,
            text_result=text_val,
            vision_result=face_val,
            aggregated_result=fused.emotion,
            aggregated_confidence=fused.confidence,
            aggregated_valence=fused.valence,
            mode=mode,
            timestamp=timestamp,
        )
        self.controller.sync_plant_growth(username=username)

    def snapshot(self) -> dict[str, Any]:
        snap = self.controller.get_status_snapshot()
        s = self.controller.settings
        w_cfg = self.controller.watering_engine.config
        f_cfg = self.controller.fusion_engine.config

        with self._lock:
            current_user = self.current_user
            nlp_status = (
                f"NLP Model Ready: {s.model_name}"
                if snap["model_loaded"]
                else self.nlp_status
            )
            vision_status = (
                f"Vision Model Ready: {s.vision_model_name}"
                if snap["vision_model_loaded"]
                else self.vision_status
            )
            latest_text = self.latest_text
            latest_face = self.latest_face
            face_info = self.face_info
            feedback = self.feedback
            minute_logs = list(self.minute_logs)

        fused = self.controller.latest_fused
        score_upd = self.controller.latest_score_update
        watering = self.controller.latest_watering

        return {
            "current_user": current_user,
            "status": snap,
            "nlp_status": nlp_status,
            "vision_status": vision_status,
            "feedback": feedback,
            "latest_text": latest_text,
            "latest_face": latest_face,
            "face_info": face_info,
            "latest_fused": fused.to_dict() if fused else None,
            "latest_score": {
                "current_score": round(score_upd.current_score, 2) if score_upd else 0.0,
                "previous_score": round(score_upd.previous_score, 2) if score_upd else 0.0,
                "score_change": round(score_upd.score_change, 2) if score_upd else 0.0,
            },
            "latest_watering": watering.to_dict() if watering else None,
            "minute_logs": minute_logs,
            "history": {
                "predictions": [p.to_dict() for p in self.controller.get_recent_predictions(30)],
                "fused": self.controller.repository.get_recent_fused_signals(30),
                "scores": self.controller.repository.get_recent_negative_scores(30),
                "watering": self.controller.repository.get_recent_watering_events(30),
            },
            "config": {
                "planned_ml": w_cfg.planned_quantity_ml,
                "score_threshold": w_cfg.score_threshold,
                "base_reduction_pct": w_cfg.base_reduction_percent,
                "max_reduction_pct": w_cfg.max_reduction_percent,
                "min_safe_ml": w_cfg.min_safe_quantity_ml,
                "max_safe_ml": w_cfg.max_safe_quantity_ml,
                "pump_flow_rate": w_cfg.pump_flow_rate_ml_per_sec,
                "text_weight": f_cfg.text_weight,
                "face_weight": f_cfg.face_weight,
                "camera_index": self.controller.webcam.camera_index,
                "sample_interval": (
                    self.controller._vision_worker.sample_interval_seconds
                    if self.controller._vision_worker
                    else s.camera_sample_interval_seconds
                ),
                "audio_enabled": self.controller.audio_controller.enabled,
                "audio_volume": self.controller.audio_controller.volume,
            },
        }


controller = MoodBloomController(settings=DEFAULT_SETTINGS)
bridge = _StateBridge(controller)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    bridge.start()
    try:
        yield
    finally:
        bridge.stop()


app = FastAPI(title="MoodBloom API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AuthRequest(BaseModel):
    username: str
    password: str


class StartModeRequest(BaseModel):
    mode: str = "both"  # "both", "face_only", "text_only"


class AudioTestRequest(BaseModel):
    sound: str  # "positive_chime" | "negative_alert"


class PlantWaterRequest(BaseModel):
    amount: float | None = None


class PlantSyncRequest(BaseModel):
    event_type: str | None = None
    description: str | None = None
    event_key: str | None = None


class ConfigRequest(BaseModel):
    planned_ml: float
    score_threshold: float
    base_reduction_pct: float
    max_reduction_pct: float
    min_safe_ml: float
    max_safe_ml: float
    pump_flow_rate: float | None = None
    text_weight: float
    face_weight: float
    camera_index: int
    sample_interval: float
    audio_enabled: bool | None = None
    audio_volume: int | None = None


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    return bridge.snapshot()


@app.post("/api/auth/register")
def register_user(req: AuthRequest) -> dict[str, Any]:
    try:
        controller.repository.create_user(req.username, req.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    with bridge._lock:
        bridge.current_user = req.username.strip()
        bridge.feedback = f"Account created and signed in as {bridge.current_user}."
    return bridge.snapshot()


@app.post("/api/auth/login")
def login_user(req: AuthRequest) -> dict[str, Any]:
    if not controller.repository.verify_user(req.username, req.password):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    with bridge._lock:
        bridge.current_user = req.username.strip()
        bridge.feedback = f"Signed in as {bridge.current_user}."
    return bridge.snapshot()


@app.post("/api/auth/logout")
def logout_user() -> dict[str, Any]:
    controller.audio_controller.on_user_logout()
    controller.stop_monitoring()
    controller.fusion_engine.reset()
    controller.negative_score_engine.reset()
    controller.latest_fused = None
    controller.latest_score_update = None
    with bridge._lock:
        bridge.current_user = None
        bridge.latest_text = None
        bridge.latest_face = None
        bridge.face_info = "Camera inactive"
        bridge.feedback = "Signed out."
    return bridge.snapshot()


@app.get("/api/results")
def get_user_results() -> dict[str, Any]:
    with bridge._lock:
        username = bridge.current_user
    if not username:
        raise HTTPException(status_code=401, detail="Sign in required to view results.")

    readings = controller.repository.get_user_readings(username, limit=500)
    counts: dict[str, int] = {}
    for r in readings:
        emo = str(r["aggregated_result"]).lower()
        counts[emo] = counts.get(emo, 0) + 1

    total = len(readings)
    distribution = sorted(
        [
            {
                "emotion": emo,
                "count": cnt,
                "percentage": round((cnt / total) * 100.0, 1) if total > 0 else 0.0,
            }
            for emo, cnt in counts.items()
        ],
        key=lambda x: x["count"],
        reverse=True,
    )
    dominant = distribution[0] if distribution else None

    # Map valence + confidence to a 0-100 mindset scale (0=negative, 50=balanced, 100=positive)
    growth_series: list[dict[str, Any]] = []
    running_sum = 0.0
    for idx, r in enumerate(readings, start=1):
        val = str(r["aggregated_valence"]).lower()
        conf = float(r["aggregated_confidence"])
        if val == "positive":
            point_score = 65.0 + 35.0 * conf
        elif val == "negative":
            point_score = 35.0 - 35.0 * conf
        else:
            point_score = 50.0 + 10.0 * conf
        running_sum += point_score
        growth_series.append(
            {
                "index": idx,
                "timestamp": r["timestamp"],
                "emotion": r["aggregated_result"],
                "valence": val,
                "mindset_score": round(point_score, 1),
                "growth_avg": round(running_sum / idx, 1),
                "text_result": r["text_result"],
                "vision_result": r["vision_result"],
                "mode": r["mode"],
            }
        )

    return {
        "username": username,
        "total_readings": total,
        "dominant_emotion": dominant,
        "distribution": distribution,
        "growth_series": growth_series,
        "readings": list(reversed(readings[-30:])),
    }


@app.post("/api/monitoring/start")
def start_monitoring(req: StartModeRequest) -> dict[str, Any]:
    mode_map = {
        "both": (True, True),
        "face_only": (False, True),
        "text_only": (True, False),
    }
    if req.mode not in mode_map:
        raise HTTPException(status_code=400, detail=f"Invalid mode: {req.mode}")

    start_text, start_camera = mode_map[req.mode]
    controller.set_consent(start_text)
    controller.set_camera_permission(start_camera)

    try:
        sid = controller.switch_monitoring_mode(start_text=start_text, start_camera=start_camera)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with bridge._lock:
        if start_camera:
            bridge.vision_status = (
                f"Vision Model Ready: {controller.settings.vision_model_name}"
                if controller.vision_classifier.is_loaded
                else "Vision Model: Loading..."
            )
            bridge.face_info = (
                "Webcam active — sampling frames..."
                if controller.vision_classifier.is_loaded
                else "Webcam active — loading vision model..."
            )
        else:
            bridge.latest_face = None
            bridge.face_info = "Camera monitoring disabled (Text Only mode)."

        if not start_text:
            bridge.latest_text = None

        mode_desc = {
            "both": "background keylogger, camera, and 1-min logger",
            "face_only": "camera-only monitoring and 1-min logger (no text)",
            "text_only": "text-only monitoring and 1-min logger (no camera)",
        }[req.mode]
        bridge.feedback = f"Session {sid} active — {mode_desc} running."

    return bridge.snapshot()


@app.post("/api/monitoring/pause")
def pause_monitoring() -> dict[str, Any]:
    try:
        controller.pause_monitoring()
        with bridge._lock:
            bridge.feedback = "Session paused."
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return bridge.snapshot()


@app.post("/api/monitoring/resume")
def resume_monitoring() -> dict[str, Any]:
    try:
        controller.resume_monitoring()
        with bridge._lock:
            bridge.feedback = "Session resumed."
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return bridge.snapshot()


@app.post("/api/monitoring/stop")
def stop_monitoring() -> dict[str, Any]:
    controller.stop_monitoring()
    with bridge._lock:
        bridge.feedback = "Session stopped."
        bridge.face_info = "Webcam stopped."
    return bridge.snapshot()


@app.post("/api/camera/start")
def start_camera() -> dict[str, Any]:
    try:
        controller.set_camera_permission(True)
        controller.start_camera()
        with bridge._lock:
            if not controller.vision_classifier.is_loaded:
                bridge.vision_status = "Vision Model: Loading..."
                bridge.face_info = "Webcam active — loading vision model..."
            else:
                bridge.face_info = "Webcam active — sampling frames..."
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return bridge.snapshot()


@app.post("/api/camera/stop")
def stop_camera() -> dict[str, Any]:
    controller.stop_camera()
    controller.clear_face_signal()
    with bridge._lock:
        bridge.latest_face = None
        bridge.face_info = "Webcam stopped."
    return bridge.snapshot()


@app.post("/api/audio/test")
def test_audio(req: AudioTestRequest) -> dict[str, Any]:
    if req.sound == "positive_chime":
        controller.audio_controller.test_positive_chime()
    elif req.sound == "negative_alert":
        controller.audio_controller.test_negative_alert()
    else:
        raise HTTPException(status_code=400, detail=f"Invalid sound type: {req.sound}")
    return {"status": "ok", "sound": req.sound}


def _require_user() -> str:
    with bridge._lock:
        username = bridge.current_user
    if not username:
        raise HTTPException(status_code=401, detail="Sign in required.")
    return username


@app.get("/api/plant/state")
def get_plant_state() -> dict[str, Any]:
    username = _require_user()
    return controller.get_plant_state(username=username)


@app.get("/api/plant/history")
def get_plant_history() -> dict[str, Any]:
    username = _require_user()
    return controller.get_plant_history(username=username)


@app.post("/api/plant/water")
def water_plant(req: PlantWaterRequest | None = None) -> dict[str, Any]:
    username = _require_user()
    try:
        return controller.water_plant(
            username=username,
            amount=req.amount if req else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/plant/sync-growth")
def sync_plant_growth(req: PlantSyncRequest | None = None) -> dict[str, Any]:
    username = _require_user()
    try:
        return controller.sync_plant_growth(
            username=username,
            event_type=req.event_type if req else None,
            description=req.description if req else None,
            event_key=req.event_key if req else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/config")
def apply_config(req: ConfigRequest) -> dict[str, Any]:
    try:
        data = req.model_dump()
        audio_enabled = data.pop("audio_enabled", None)
        audio_volume = data.pop("audio_volume", None)
        controller.apply_runtime_settings(**data)
        if audio_enabled is not None or audio_volume is not None:
            controller.update_audio_preferences(
                enabled=controller.audio_controller.enabled if audio_enabled is None else bool(audio_enabled),
                volume=controller.audio_controller.volume if audio_volume is None else int(audio_volume),
            )
        with bridge._lock:
            bridge.feedback = "Configuration validated and updated."
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return bridge.snapshot()


@app.post("/api/history/clear")
def clear_history() -> dict[str, Any]:
    controller.clear_history()
    with bridge._lock:
        bridge.latest_text = None
        bridge.latest_face = None
        bridge.feedback = "History cleared."
    return bridge.snapshot()


FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
