"""Local Milestone 01 TF-IDF + LogisticRegression model loader for MoodBloom."""

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config.settings import DEFAULT_SETTINGS


_LOAD_LOCK = threading.Lock()


class ModelLoadError(RuntimeError):
    """Raised when the local text emotion model or vectorizer fails to load."""


@dataclass
class ModelBundle:
    """Container holding a loaded TF-IDF vectorizer, classifier, and label mapping."""

    model_name: str
    vectorizer: Any
    model: Any
    id2label: dict[int, str]
    config: dict[str, Any] = field(default_factory=dict)


class EmotionModelLoader:
    """Loads and caches the local Milestone 01 TF-IDF + LogisticRegression artifacts."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_SETTINGS.text_model_dir,
        model_name: str = DEFAULT_SETTINGS.model_name,
        device: str = "cpu",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_name = model_name
        self.device = device
        self._bundle: ModelBundle | None = None

    def load(self) -> ModelBundle:
        """Load the TF-IDF vectorizer, LogisticRegression model, and config (thread-safe)."""
        with _LOAD_LOCK:
            if self._bundle is not None:
                return self._bundle

            try:
                import joblib

                model_path = self.model_dir / "model.joblib"
                vectorizer_path = self.model_dir / "tfidf_vectorizer.joblib"
                labels_path = self.model_dir / "label_mapping.json"
                config_path = self.model_dir / "model_config.json"

                for required_path, desc in (
                    (model_path, "model.joblib"),
                    (vectorizer_path, "tfidf_vectorizer.joblib"),
                    (labels_path, "label_mapping.json"),
                ):
                    if not required_path.exists():
                        raise ModelLoadError(
                            f"Missing Milestone 01 artifact '{desc}': {required_path}"
                        )

                vectorizer = joblib.load(vectorizer_path)
                model = joblib.load(model_path)

                with open(labels_path, "r", encoding="utf-8") as f:
                    raw_id2label = json.load(f).get("id2label", {}) or {}
                id2label = {int(k): str(v).lower() for k, v in raw_id2label.items()}
                if not id2label:
                    raise ModelLoadError(
                        f"Label mapping '{labels_path}' does not define id2label mappings."
                    )

                config: dict[str, Any] = {}
                if config_path.exists():
                    with open(config_path, "r", encoding="utf-8") as f:
                        config = json.load(f)

                self._bundle = ModelBundle(
                    model_name=self.model_name,
                    vectorizer=vectorizer,
                    model=model,
                    id2label=id2label,
                    config=config,
                )
                return self._bundle
            except ModelLoadError:
                raise
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load local text emotion model from '{self.model_dir}': {exc}"
                ) from exc
