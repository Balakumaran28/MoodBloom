"""Local Milestone 03 MobileNetV2 Keras model loader for facial-expression classification."""

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai.model_loader import ModelLoadError
from config.settings import DEFAULT_SETTINGS


_VISION_LOAD_LOCK = threading.Lock()


@dataclass
class VisionModelBundle:
    """Container holding a loaded Keras MobileNetV2 model, config, and label mapping."""

    model_name: str
    model: Any
    id2label: dict[int, str]
    config: dict[str, Any] = field(default_factory=dict)


class VisionModelLoader:
    """Loads and caches the local Milestone 03 MobileNetV2 facial-expression model."""

    def __init__(
        self,
        artifact_dir: Path | str = DEFAULT_SETTINGS.vision_model_dir,
        model_name: str = DEFAULT_SETTINGS.vision_model_name,
        device: str = "cpu",
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.model_name = model_name
        self.device = device
        self._bundle: VisionModelBundle | None = None

    def load(self) -> VisionModelBundle:
        """Load the local Keras MobileNetV2 classifier and metadata (thread-safe)."""
        with _VISION_LOAD_LOCK:
            if self._bundle is not None:
                return self._bundle

            try:
                from ai.vision.keras_predictor import _load_keras_model_compat

                labels_path = self.artifact_dir / "label_mapping.json"
                config_path = self.artifact_dir / "model_config.json"

                if not labels_path.exists():
                    raise ModelLoadError(f"Missing label mapping file: {labels_path}")
                if not config_path.exists():
                    raise ModelLoadError(f"Missing model config file: {config_path}")

                with open(labels_path, "r", encoding="utf-8") as f:
                    raw_id2label = json.load(f).get("id2label", {}) or {}
                id2label = {int(k): str(v).lower() for k, v in raw_id2label.items()}
                if not id2label:
                    raise ModelLoadError(f"Vision model '{self.artifact_dir}' has no id2label mapping.")

                with open(config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)

                vision_model_path = self.artifact_dir / "vision_model.keras"
                mobilenet_best_path = self.artifact_dir / "mobilenetv2_best.keras"
                model_path = vision_model_path if vision_model_path.exists() else mobilenet_best_path
                if not model_path.exists():
                    raise ModelLoadError(
                        f"Missing MobileNetV2 model in '{self.artifact_dir}'."
                    )

                model = _load_keras_model_compat(model_path)
                self._bundle = VisionModelBundle(
                    model_name=self.model_name,
                    model=model,
                    id2label=id2label,
                    config=config,
                )
                return self._bundle
            except ModelLoadError:
                raise
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load local facial-expression model from '{self.artifact_dir}': {exc}"
                ) from exc
