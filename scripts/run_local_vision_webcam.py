"""Local Windows webcam inference script for MoodBloom Vision Milestone 03.

Privacy guarantees:
- Requires explicit user confirmation before opening the webcam.
- Processes frames in memory and discards them immediately (no recording or saving).
- Performs no identity recognition; outputs experimental expression estimates only.
"""

import argparse
import sys
from pathlib import Path

import cv2

# Ensure repo root is on sys.path when invoked as `python scripts/run_local_vision_webcam.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.vision.keras_predictor import KerasFacialExpressionClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local MoodBloom Milestone 03 webcam inference.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=REPO_ROOT / "models" / "Vision" / "Milestone_03",
        help="Directory containing exported Milestone 03 Keras artifacts.",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index.")
    args = parser.parse_args()

    print("MoodBloom Local Webcam Inference (Milestone 03)")
    print("Privacy notice: Frames are processed in memory only and never saved or uploaded.")
    consent = input("Grant webcam permission to start? [y/N]: ").strip().lower()
    if consent not in ("y", "yes"):
        print("Camera permission not granted. Exiting.")
        return

    classifier = KerasFacialExpressionClassifier(artifact_dir=args.model_dir)
    classifier.load_model()

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        print(f"Error: Could not open camera index {args.camera_index}.")
        return

    print("Webcam active. Press 'q' or ESC in the video window to stop.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Failed to read frame from camera.")
                break

            result = classifier.predict_frame(frame)
            if result.status == "ok" and result.face_box is not None and result.prediction is not None:
                b = result.face_box
                label = f"{result.prediction.emotion} ({result.prediction.confidence * 100:.1f}%)"
                cv2.rectangle(frame, (b.x, b.y), (b.x + b.w, b.y + b.h), (46, 111, 86), 2)
                cv2.putText(frame, label, (b.x, max(20, b.y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (46, 111, 86), 2)
            else:
                cv2.putText(frame, result.message, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)

            cv2.imshow("MoodBloom - Milestone 03 Webcam Inference (Experimental)", frame)
            del frame  # Discard frame immediately

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 'q' or ESC
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam released cleanly.")


if __name__ == "__main__":
    main()
