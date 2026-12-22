"""Reproducible evaluation script for MoodBloom's pretrained emotion classifier."""

import argparse
from collections import Counter

from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from ai.predict import EmotionClassifier
from config.settings import DEFAULT_SETTINGS


# dair-ai/emotion integer labels -> string names
DAIR_LABELS = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}


def evaluate_on_dair_emotion(sample_size: int = 300, seed: int = 42) -> dict:
    """Evaluate the configured classifier on overlapping labels from dair-ai/emotion test split."""
    dataset = load_dataset("dair-ai/emotion", split="test")
    if sample_size > 0 and sample_size < len(dataset):
        dataset = dataset.shuffle(seed=seed).select(range(sample_size))

    classifier = EmotionClassifier(model_name=DEFAULT_SETTINGS.model_name, device=DEFAULT_SETTINGS.device)
    classifier.load_model()

    y_true: list[str] = []
    y_pred: list[str] = []
    skipped_unmapped = 0

    for row in dataset:
        true_label = DAIR_LABELS[int(row["label"])]
        # Skip 'love' if evaluating a 7-class Ekman model that lacks a 'love' class
        pred = classifier.predict_text(row["text"])
        if true_label not in pred.all_scores:
            skipped_unmapped += 1
            continue
        y_true.append(true_label)
        y_pred.append(pred.emotion)

    labels = sorted(set(y_true) | set(y_pred))
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "model": DEFAULT_SETTINGS.model_name,
        "dataset": "dair-ai/emotion (test split)",
        "evaluated_samples": len(y_true),
        "skipped_unmapped_labels": skipped_unmapped,
        "true_distribution": dict(Counter(y_true)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MoodBloom text emotion classifier.")
    parser.add_argument("--samples", type=int, default=300, help="Number of test samples (0 for full 2000).")
    args = parser.parse_args()

    results = evaluate_on_dair_emotion(sample_size=args.samples)
    print(f"Model: {results['model']}")
    print(f"Dataset: {results['dataset']}")
    print(f"Evaluated Samples: {results['evaluated_samples']} (skipped unmapped: {results['skipped_unmapped_labels']})")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1: {results['macro_f1']:.4f}")
    print(f"Weighted F1: {results['weighted_f1']:.4f}")
    print("\nClassification Report:\n")
    print(results["classification_report"])
    print("Labels order:", results["labels"])
    print("Confusion Matrix:")
    for row in results["confusion_matrix"]:
        print(row)


if __name__ == "__main__":
    main()
