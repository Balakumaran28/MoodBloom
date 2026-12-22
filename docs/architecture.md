# MoodBloom Architecture Overview

MoodBloom is a local-first, full-stack emotional monitoring and personal growth application built with **FastAPI**, **React 19 + Vite**, **SQLite**, and locally trained **Scikit-learn** & **TensorFlow/Keras** models.

---

## Core Modules

- **`monitoring/`**: `BackgroundKeyboardMonitor` (`pynput` 15s keystroke buffering), `InputValidator` (blocks passwords, tokens, API keys, card numbers), and `SessionManager`.
- **`ai/` & `ai/vision/`**:
  - Text: `TextPreprocessor`, `EmotionModelLoader`, and `EmotionClassifier` (`models/Text/Milestone_01/`).
  - Vision: `WebcamCapture`, `FaceDetector` (Haar Cascade), `FacePreprocessor`, and `KerasFacialExpressionClassifier` (`models/Vision/Milestone_03/vision_model.keras`).
- **`core/`**:
  - `EmotionFusionEngine`: Normalizes and fuses text (`0.60`) and facial (`0.40`) predictions over a 120-second window into 8 canonical emotions.
  - `NegativeScoreEngine`: Experimental 0–100 cumulative negative score tracker.
  - `WateringEngine`: Safe watering calculation logic.
  - `AudioFeedbackController`: 90-second dominant-emotion audio feedback (`services/audio_service.py`).
  - `EmotionalGrowthEngine`: Deterministic 5-dimension growth scoring, 10 levels, 6 plant stages, and persistent watering simulation.
- **`storage/`**: Thread-safe SQLite (`DatabaseManager`, `HistoryStore`, `MoodBloomRepository`).
- **`app/` & `frontend/`**: `app/server.py` (FastAPI + `_StateBridge`), `app/interface.py` (`MoodBloomController`), `app/workers.py`, and the React 19 SPA (`Live Monitor`, `Plant`, `Results`, `Configuration`).

See [digital_plant_architecture.md](digital_plant_architecture.md) for detailed digital plant and growth engine specifications.
