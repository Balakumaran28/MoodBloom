# MoodBloom Algorithms & Beginner's Learning Guide

> **Important Disclaimer**: MoodBloom's emotion predictions, fused signals, and cumulative negative score are **experimental computational metrics** for driving a real-plant watering experiment. They are **not** clinical, psychological, or medical assessments.

---

## 1. Emotion Fusion Engine (`core/fusion_engine.py`)

### Purpose
Combine timestamped predictions from two independent sources (`text` and `face`) into a single explainable signal without failing when one source is missing.

### Mathematical Logic
1. **Label Normalization**:
   - Vision labels (`happy`, `sad`, `angry`) and NLP labels (`joy`, `sadness`, `anger`) are mapped to canonical categories (`joy`, `sadness`, `anger`, `fear`, `disgust`, `surprise`, `love`, `neutral`).
2. **Duplicate & Noise Filtering**:
   - Exact duplicates `(source, timestamp, emotion, rounded_confidence)` are ignored.
   - Predictions below `min_confidence` (default `0.25`) are excluded.
3. **Time-Window Filtering**:
   - Only the latest prediction per source within `time_window_seconds` (default `30s`) is active.
   - If no source is active, the engine returns `status="no_signal"` (missing input is **never** treated as negative).
4. **Dynamic Weight Re-Normalization**:
   - Given configured weights $w_{\text{text}}$ (default `0.60`) and $w_{\text{face}}$ (default `0.40`):
     $$w'_s = \frac{w_s}{\sum_{k \in \text{active}} w_k}$$
   - If only `text` is active, $w'_{\text{text}} = 1.0$. If both are active, $w'_{\text{text}} = 0.60, w'_{\text{face}} = 0.40$.
5. **Weighted Probability Combination**:
   - For each canonical emotion $e$:
     $$P_{\text{fused}}(e) = \sum_{s \in \text{active}} w'_s \cdot P_s(e)$$
   - Contradiction is flagged (`contradiction_detected=True`) when active sources have opposite valence (`positive` vs `negative`).

---

## 2. Cumulative Negative-Score Engine (`core/negative_score.py`)

### Mathematical Formula
The score $S \in [0, 100]$ starts at $0.0$ and updates deterministically on each unique `signal_id`:

1. **Exponential Time Decay** (recovery toward `0.0` over elapsed minutes $\Delta t$):
   $$S_{\text{decayed}} = S_{\text{prev}} \cdot e^{-\lambda \cdot \Delta t}$$
   where $\lambda = \text{decay\_rate\_per\_minute}$ (default `0.05`).
2. **Signal Contribution** $\Delta S$:
   - If `valence == "negative"`: $\Delta S = +w_{\text{neg}} \cdot c$ (default $w_{\text{neg}} = 12.0$)
   - If `valence == "positive"`: $\Delta S = -w_{\text{pos}} \cdot c$ (default $w_{\text{pos}} = 8.0$)
   - If `valence == "neutral"`: $\Delta S = -w_{\text{neu}} \cdot c$ (default $w_{\text{neu}} = 2.0$)
   where $c$ is the fused confidence $\in [0, 1]$.
3. **Boundary Clamping**:
   $$S_{\text{new}} = \text{clamp}(S_{\text{decayed}} + \Delta S,\; 0.0,\; 100.0)$$

---

## 3. Watering Calculation Engine (`core/watering_engine.py`)

### Preserved Experimental Relationship
- **Higher negative score → Greater reduction in planned watering.**
- **Lower negative score → Less reduction (or full planned quantity below threshold).**

### Formula & Physical Safety
1. If $S \le S_{\text{threshold}}$ (default `20.0`), `reduction_pct = 0.0%`.
2. Otherwise:
   $$\text{excess} = \min\!\left(1.0,\; \frac{S - S_{\text{threshold}}}{100.0 - S_{\text{threshold}}}\right)$$
   $$\text{reduction\_pct} = \min(\text{max\_reduction\_pct},\; \text{excess} \cdot \text{base\_reduction\_pct})$$
3. Adjusted quantity:
   $$Q_{\text{raw}} = Q_{\text{planned}} \cdot \left(1 - \frac{\text{reduction\_pct}}{100}\right)$$
   $$Q_{\text{safe}} = \text{clamp}(Q_{\text{raw}},\; Q_{\text{min\_safe}},\; Q_{\text{max\_safe}})$$
4. Pump operating time (when calibrated flow rate $R > 0$ ml/s is configured):
   $$T_{\text{pump}} = \min\!\left(T_{\text{max\_timeout}},\; \frac{Q_{\text{safe}}}{R}\right)$$

---

## 4. Beginner's Concept Map (What Each Module Teaches)

| Domain | Key Concepts Implemented in MoodBloom | Where to Study |
|---|---|---|
| **NLP** | Tokenization, DistilBERT Transformer, `torch.no_grad()` inference, Softmax probabilities | `ai/preprocess.py`, `ai/predict.py` |
| **Computer Vision** | OpenCV frame capture, Haar-cascade face detection, ROI cropping, ViT image classification | `ai/vision/*.py` |
| **Software Architecture** | Abstract Base Classes (`InputSource`, `ESP32DeviceInterface`), Worker Threads, Event Queue UI (`root.after`), SQLite Repositories | `monitoring/`, `app/`, `storage/` |
| **Emotion Fusion** | Label normalization, confidence thresholds, time-windowing, dynamic weight normalization | `core/fusion_engine.py` |
| **Negative Score** | Exponential decay, weighted accumulation, idempotency (`signal_id`), clamping | `core/negative_score.py` |
| **Watering & Safety** | Thresholded linear scaling, plant min/max safety bounds, manual override, flow-rate conversion | `core/watering_engine.py` |
| **IoT & Hardware Abstraction** | JSON-over-Serial protocol, command IDs, acknowledgements, timeouts, emergency stop, simulation mode | `hardware/*.py` |
