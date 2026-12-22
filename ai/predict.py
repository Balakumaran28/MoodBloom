"""Standalone local NLP emotion inference module for MoodBloom (Milestone 01)."""

import threading
from pathlib import Path

from ai.model_loader import EmotionModelLoader, ModelBundle
from ai.preprocess import TextPreprocessor
from config.settings import DEFAULT_SETTINGS
from core.observation import TextObservation, utc_now_iso
from core.prediction import EmotionPrediction


class EmotionClassifier:
    """Runs local Milestone 01 TF-IDF + LogisticRegression inference on text."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_SETTINGS.text_model_dir,
        model_name: str = DEFAULT_SETTINGS.model_name,
        device: str = DEFAULT_SETTINGS.device,
        max_length: int = DEFAULT_SETTINGS.max_sequence_length,
        preprocessor: TextPreprocessor | None = None,
        bundle: ModelBundle | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.preprocessor = preprocessor or TextPreprocessor(max_chars=DEFAULT_SETTINGS.max_text_length)
        self._loader = EmotionModelLoader(
            model_dir=self.model_dir,
            model_name=model_name,
            device=device,
        )
        self._bundle: ModelBundle | None = bundle
        self._load_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    def load_model(self) -> None:
        """Explicitly load the local model, vectorizer, and label mapping (thread-safe)."""
        with self._load_lock:
            if self._bundle is None:
                self._bundle = self._loader.load()
                strip_urls = bool(
                    self._bundle.config.get("preprocessing", {}).get("strip_urls", True)
                )
                self.preprocessor.strip_urls = strip_urls

    def predict_text(
        self,
        text: str,
        session_id: str = "standalone",
        source: str = "direct_api",
        timestamp: str | None = None,
    ) -> EmotionPrediction:
        """Preprocess, vectorize, and classify a raw text string."""
        cleaned = self.preprocessor.clean(text)
        if not cleaned:
            raise ValueError("Text is empty after preprocessing.")

        self.load_model()
        assert self._bundle is not None

        features = self._bundle.vectorizer.transform([cleaned])
        probs = self._bundle.model.predict_proba(features)[0]
        class_ids = getattr(self._bundle.model, "classes_", range(len(probs)))

        all_scores = {
            self._bundle.id2label[int(cls_id)]: float(prob)
            for cls_id, prob in zip(class_ids, probs)
        }
        top_emotion = max(all_scores, key=all_scores.__getitem__)
        top_confidence = all_scores[top_emotion]

        return EmotionPrediction(
            emotion=top_emotion,
            confidence=top_confidence,
            model=self._bundle.model_name,
            session_id=session_id,
            source=source,
            timestamp=timestamp or utc_now_iso(),
            all_scores=all_scores,
        )

    def predict_observation(self, observation: TextObservation) -> EmotionPrediction:
        """Classify a structured TextObservation from an InputSource."""
        return self.predict_text(
            text=observation.text,
            session_id=observation.session_id,
            source=observation.source,
            timestamp=observation.timestamp,
        )
