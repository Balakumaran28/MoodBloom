# MoodBloom

**An AI-powered emotional awareness and personal growth platform that transforms emotional insights into a living digital plant.**

MoodBloom is a local-first, full-stack emotional monitoring and self-reflection application. It combines **background keyboard text analysis**, **webcam facial-expression recognition**, **multimodal emotion fusion**, **90-second emotion-based audio feedback**, and a **procedural holographic digital plant** that evolves based on long-term emotional awareness, regulation, reflection, resilience, and consistency.

> **Disclaimer:** MoodBloom predicts computational emotion-related signals and tracks self-reflection habits for personal awareness only. It is **not** a clinical, medical, or psychological diagnostic tool.

---

## Key Features

- **Local Text Emotion Recognition**: Classifies buffered keystroke text (`15s` intervals, never storing raw text to disk) using a locally trained **TF-IDF + Logistic Regression** model (`6` emotions: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`).
- **Local Facial Expression Recognition**: Detects the primary face with OpenCV Haar Cascades and classifies expressions using a locally trained **MobileNetV2** Keras model (`7` emotions: `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`), with blur and low-confidence fallback to text-only mode.
- **Multimodal Emotion Fusion (`EmotionFusionEngine`)**: Normalizes and fuses text (`0.60`) and facial (`0.40`) signals over a `120s` rolling window into `8` canonical emotions (`joy`, `love`, `sadness`, `anger`, `fear`, `disgust`, `surprise`, `neutral`).
- **Three Live-Switchable Monitoring Modes**: Switch anytime between **Start Monitoring** (`both`), **No Text Monitoring** (`face_only`), and **No Camera Monitoring** (`text_only`).
- **Living Digital Plant (`Plant` Tab)**: Procedural holographic SVG plant + HTML5 Canvas particle and water-droplet animations across `6` growth stages (`Seed` → `Flourishing Plant`) and `10` levels, driven by a deterministic 5-dimension `EmotionalGrowthEngine` and persistent watering simulation.
- **90-Second Audio Feedback**: Programmatically synthesized WAV chimes (`660→880 Hz` for `joy`/`love`) and alerts (`440→330 Hz` for `sadness`/`anger`/`fear`/`disgust`) triggered from the dominant fused emotion of each completed 90-second window.
- **User Accounts & Analytics (`Results` Tab)**: Salted PBKDF2-SHA256 authentication in SQLite, per-user emotion reading storage, an **Emotion Distribution Pie Chart**, and a **Mindset Growth Line Chart**.
- **Interactive Half Emotion Wheel & Adaptive Themes**: 3-layer independently rotatable SVG wheel (`6` inner, `12` middle, `24` outer emotions) with Light/Dark themes and emotion-adaptive color palettes.

---

## Technology Stack

**Frontend**
- React 19
- Vite 6
- Custom CSS (glassmorphism, CSS custom properties, SVG & HTML5 Canvas animations)

**Backend**
- Python 3.10–3.13
- FastAPI & Uvicorn
- Pydantic

**Machine Learning & Vision**
- Scikit-learn (`TF-IDF` + `LogisticRegression`) & Joblib
- TensorFlow / Keras (`MobileNetV2`)
- OpenCV (`cv2`), Pillow, NumPy, Pandas, `pynput`

**Database & Testing**
- SQLite (`sqlite3`)
- Pytest & HTTPX (`TestClient`)

---

## Architecture

```mermaid
flowchart LR
    U["User Input (Keyboard + Webcam)"] --> M["Monitoring & Validation\n(BackgroundKeyboardMonitor, WebcamCapture)"]
    M --> NLP["Text Model (Milestone 01)\nTF-IDF + LogisticRegression"]
    M --> VIS["Vision Model (Milestone 03)\nMobileNetV2"]
    NLP --> FUSE["EmotionFusionEngine\n(120s window, 8 canonical emotions)"]
    VIS --> FUSE
    FUSE --> AUDIO["AudioFeedbackController\n(90s dominant emotion -> WAV)"]
    FUSE --> DB[("SQLite\nmoodbloom.db")]
    FUSE --> GROWTH["EmotionalGrowthEngine\n(5 dimensions, levels, water)"]
    GROWTH --> DB
    DB --> API["FastAPI Server\n(app/server.py)"]
    API --> UI["React 19 Dashboard\n(Monitor, Plant, Results, Config)"]
```

---

## Machine Learning Models

### 1. Text Emotion Model (`models/Text/Milestone_01/`)
- **Dataset**: `dair-ai/emotion` (`2,000` test samples)
- **Preprocessing**: NFKC Unicode normalization, control-character and URL stripping, lowercase TF-IDF (`ngram_range=(1, 2)`, `max_features=20,000`, `sublinear_tf=True`)
- **Classifier**: `LogisticRegression(C=5.0, class_weight="balanced")`
- **Labels (`6`)**: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`
- **Artifacts**: `model.joblib`, `tfidf_vectorizer.joblib`, `label_mapping.json`, `model_config.json`
- **Evaluation (`dair-ai/emotion` test split)**:
  - **Accuracy**: `87.95%` (`0.8795`)
  - **Macro F1**: `83.52%` (`0.8352`)
  - **Weighted F1**: `88.09%` (`0.8809`)

### 2. Vision Emotion Model (`models/Vision/Milestone_03/`)
- **Dataset**: `AutumnQiu/fer2013` (`3,589` test samples)
- **Architecture**: `MobileNetV2` transfer learning (`96×96` RGB, scaled to `[-1, 1]`)
- **Face Detection**: OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) + Laplacian blur check (`>= 25.0`) + confidence threshold (`>= 0.25`)
- **Labels (`7`)**: `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`
- **Artifacts**: `vision_model.keras`, `label_mapping.json`, `model_config.json`
- **Evaluation (`FER2013` test split)**:
  - **Accuracy**: `58.85%` (`0.5885`)
  - **Macro F1**: `56.44%` (`0.5644`)
  - **Weighted F1**: `57.55%` (`0.5755`)

*(Note: `models/Text/Milestone_02/` retains evaluation metrics and plots from the BiLSTM learning experiment; its large binary weights are excluded from the runtime distribution.)*

---

## Digital Plant & Emotional Growth System

The **Digital Plant** represents long-term emotional development rather than short-term mood fluctuations:
- **Five Weighted Dimensions (`0–100`)**:
  - Emotional Awareness (`25%`), Emotional Regulation (`25%`), Self-Reflection (`20%`), Resilience (`20%`), Consistency (`10%`).
  - Unobserved dimensions are labeled `Insufficiently observed` rather than invented.
  - Difficult emotions (`sadness`, `anger`, `fear`) never destroy or brown the plant.
- **Six Growth Stages (`10` Levels)**: `Seed` (`0` pts) → `Sprout` (`50`) → `Young Plant` (`120`) → `Growing Plant` (`350`) → `Mature Plant` (`700`) → `Flourishing Plant` (`1250`–`1600+`).
- **Watering System**: `100%` capacity (`75%` initial), gradual timestamp-based consumption (`1.2%/hr × stage_factor`), automatic watering below `20%` (`+35%`), and manual watering (`+20%` with `30s` cooldown; awards `0` growth points).

See [docs/digital_plant_architecture.md](docs/digital_plant_architecture.md) for full formulas and API details.

---

## Installation & Running Locally (Windows)

### Prerequisites
- **Python 3.10 – 3.13**
- **Node.js 20+** and **npm**
- **Git** and **Git LFS** (required to download `.keras` and `.joblib` model artifacts)
- Webcam (optional, required only for facial emotion detection)

### 1. Clone the Repository
```powershell
git lfs install
git clone https://github.com/Balakumaran28/MoodBloom.git
cd MoodBloom
```

### 2. Backend Setup
```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Frontend Build
```powershell
cd frontend
npm ci
npm run build
cd ..
```

### 4. Start the Application
```powershell
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser. The SQLite database (`data/moodbloom.db`) is created automatically on first startup.

*(Optional Frontend Dev Mode: run `npm run dev` inside `frontend/` alongside `uvicorn` to use Vite HMR at `http://localhost:5173`.)*

---

## Project Structure

```text
MoodBloom/
├── ai/                         # Text & Vision ML inference and preprocessing
│   └── vision/                 # Webcam capture, Haar face detection, MobileNetV2 predictor
├── app/                        # FastAPI server (server.py), MoodBloomController, background workers
├── config/                     # Centralized AppSettings configuration
├── core/                       # Fusion, NegativeScore, Watering, EmotionalGrowth, AudioFeedback engines
├── data/                       # Runtime SQLite DB & logs directory (gitignored except README.md)
├── docs/                       # Architecture, Digital Plant, algorithms, and evaluation docs
├── frontend/                   # React 19 + Vite SPA (Live Monitor, EmotionWheel, Plant, Results, Config)
├── models/                     # Trained Milestone 01 (Text) & Milestone 03 (Vision) artifacts (Git LFS)
├── monitoring/                 # Background keyboard listener (pynput), InputValidator, SessionManager
├── notebooks/                  # Google Colab training notebooks (Milestones 01–03)
├── scripts/                    # Standalone local webcam test utility
├── services/                   # Programmatic WAV synthesis & non-blocking audio playback
├── storage/                    # Thread-safe SQLite database manager & repositories
└── tests/                      # Automated Pytest unit & integration suite
```

---

## Testing

Run the full automated Python test suite:
```powershell
python -m pytest -v
```
Tests cover text preprocessing and Milestone 01 inference, Milestone 03 Keras preprocessing and face/blur handling, emotion fusion, negative scoring, emotional growth & plant persistence, audio feedback (20 test cases with mocked playback), SQLite user auth/readings, and end-to-end API integration.

---

## Limitations & Responsible Use

- **Experimental Estimates**: Text and facial models provide probabilistic estimates and may misclassify sarcasm, mixed emotions, or poor lighting/camera angles.
- **Privacy**: Raw keystrokes are processed in memory and never written to disk; `InputValidator` filters obvious credential/token/card patterns.
- **Platform Notes**: Background keyboard monitoring uses `pynput` (requires desktop session permissions), and audio playback uses Windows `winsound` (non-Windows platforms would require an alternative audio backend).

---

## Learning Outcomes

This project demonstrates end-to-end full-stack ML engineering: text preprocessing and TF-IDF/Logistic Regression modeling, MobileNetV2 transfer learning and Keras cross-version serialization compatibility, OpenCV face detection, multimodal signal fusion, multithreaded background workers, FastAPI + React 19 integration, SQLite persistence, deterministic state engines, and automated testing.

---

## Author

- **Balakumaran S S**
  - GitHub: https://github.com/Balakumaran28
  - LinkedIn: https://www.linkedin.com/in/balakumaranss/
  - Repository: https://github.com/Balakumaran28/MoodBloom

---

## License

No license file is currently assigned in this repository. Contact the author regarding usage or licensing terms.
