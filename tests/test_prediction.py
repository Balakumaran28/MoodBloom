"""Tests for NLP emotion classification (unit test + local Milestone 01 model verification)."""

import numpy as np

from ai.model_loader import ModelBundle
from ai.predict import EmotionClassifier
from config.settings import DEFAULT_SETTINGS


class _DummyVectorizer:
    def transform(self, texts):
        return np.ones((len(texts), 3), dtype=np.float32)


class _DummyModel:
    classes_ = np.array([0, 1, 2, 3, 4, 5])

    def predict_proba(self, features):
        # Highest probability at index 1 -> 'joy'
        return np.array([[0.05, 0.75, 0.05, 0.05, 0.05, 0.05]], dtype=np.float32)


def test_classifier_with_injected_bundle() -> None:
    bundle = ModelBundle(
        model_name="dummy-emotion-model",
        vectorizer=_DummyVectorizer(),
        model=_DummyModel(),
        id2label={0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"},
    )
    classifier = EmotionClassifier(bundle=bundle)
    pred = classifier.predict_text("I am feeling wonderful today!")
    assert pred.emotion == "joy"
    assert 0.0 < pred.confidence <= 1.0
    assert abs(sum(pred.all_scores.values()) - 1.0) < 1e-5


def test_real_pretrained_model_inference() -> None:
    """Verify genuine local Milestone 01 TF-IDF + LogisticRegression inference on CPU."""
    classifier = EmotionClassifier(
        model_dir=DEFAULT_SETTINGS.text_model_dir,
        model_name=DEFAULT_SETTINGS.model_name,
        device="cpu",
    )
    joy_pred = classifier.predict_text("I am so happy and excited that my flower is blooming!")
    sad_pred = classifier.predict_text("I feel very sad, lonely, and disappointed today.")

    assert joy_pred.emotion in joy_pred.all_scores
    assert 0.0 <= joy_pred.confidence <= 1.0
    assert abs(sum(joy_pred.all_scores.values()) - 1.0) < 1e-4
    assert joy_pred.emotion == "joy"
    assert sad_pred.emotion == "sadness"
