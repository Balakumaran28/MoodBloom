# Evaluation Report — MoodBloom Task 01

## 1. Evaluation Setup

- **Model**: `bhadresh-savani/distilbert-base-uncased-emotion` (pretrained, CPU-only inference)
- **Dataset**: `dair-ai/emotion` (`test` split, 200 shuffled samples with `seed=42`)
- **Command**: `python -m ai.evaluate --samples 200`
- **Note**: Published model-card accuracy on the full 2,000-sample `dair-ai/emotion` test set is **93.8%**. The metrics below are our own measured results on the 200-sample evaluation run.

## 2. Measured Results

- **Evaluated Samples**: 200 (0 skipped)
- **Accuracy**: `0.9150` (91.50%)
- **Macro F1**: `0.8415` (84.15%)
- **Weighted F1**: `0.9174` (91.74%)

### Per-Class Classification Report

| Emotion | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `anger` | 0.78 | 0.95 | 0.86 | 19 |
| `fear` | 0.91 | 0.95 | 0.93 | 22 |
| `joy` | 0.97 | 0.92 | 0.94 | 83 |
| `love` | 0.69 | 0.85 | 0.76 | 13 |
| `sadness` | 0.98 | 0.93 | 0.96 | 58 |
| `surprise` | 0.60 | 0.60 | 0.60 | 5 |

### Confusion Matrix

Labels order: `['anger', 'fear', 'joy', 'love', 'sadness', 'surprise']`

```text
[18,  0,  0,  0,  1,  0]  # anger
[ 0, 21,  0,  0,  0,  1]  # fear
[ 2,  0, 76,  4,  0,  1]  # joy
[ 1,  0,  1, 11,  0,  0]  # love
[ 2,  0,  1,  1, 54,  0]  # sadness
[ 0,  2,  0,  0,  0,  3]  # surprise
```

## 3. Observations & Limitations

- **Class Imbalance**: `joy` (83) and `sadness` (58) dominate the sample, while `surprise` (5) and `love` (13) are underrepresented, pulling Macro F1 (`0.8415`) below Accuracy (`0.9150`).
- **Domain & Label Scope**: `dair-ai/emotion` consists of English Twitter messages and does not include a `neutral` class.
- **No Clinical Claims**: Outputs are experimental probability estimates over 6 text emotion categories, not psychological or clinical diagnoses.
