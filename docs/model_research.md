# Model & Dataset Research — MoodBloom Task 01

## 1. Candidate Pretrained Models Compared

| Criterion | `bhadresh-savani/distilbert-base-uncased-emotion` (Selected) | `j-hartmann/emotion-english-distilroberta-base` | `SamLowe/roberta-base-go_emotions` |
|---|---|---|---|
| **Architecture** | DistilBERT (~66M params) | DistilRoBERTa (~82M params) | RoBERTa-base (~125M params) |
| **Supported Labels** | **6**: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise` | **7**: `anger`, `disgust`, `fear`, `joy`, `neutral`, `sadness`, `surprise` | **28** multi-label GoEmotions classes |
| **Includes `neutral`?** | No | Yes | Yes |
| **Training Data** | `dair-ai/emotion` (Twitter English messages, 16k train) | Balanced ~20k samples across 6 datasets | `go_emotions` (58k Reddit comments) |
| **Published Metrics** | 93.8% test accuracy on `dair-ai/emotion` | 66% holdout accuracy across 7 balanced classes | Multi-label macro F1 ~0.46 across 28 classes |
| **Weights Format** | **`model.safetensors` (safe on PyTorch < 2.6)** | `pytorch_model.bin` only (blocked on PyTorch < 2.6 by CVE-2025-32434 check) | `model.safetensors` |
| **CPU Suitability** | Very fast (~66M params) | Fast (~82M params) | Slower (~125M params) |
| **License** | **Apache 2.0** | Inherits `distilroberta-base` (MIT); no separate license declared | MIT |

### Why `bhadresh-savani/distilbert-base-uncased-emotion` Was Selected

1. **Safe `safetensors` weights & PyTorch 2.5 compatibility**: Ships `model.safetensors`, avoiding `torch.load` pickle security restrictions (CVE-2025-32434) on PyTorch 2.5.1.
2. **Clear Apache 2.0 License**: Permissive, well-documented licensing.
3. **Lightweight CPU-friendly footprint**: DistilBERT (~66M parameters) runs fast on a standard Windows laptop CPU without GPU acceleration.
4. **1-to-1 alignment with `dair-ai/emotion`**: Allows exact, unskipped evaluation on the public `dair-ai/emotion` test split.
5. **Known trade-off (No `neutral` class)**: Because it predicts 6 emotion classes without `neutral`, future MoodBloom modules (Emotion Fusion / Negative Score Engine) should account for low-confidence or ambiguous neutral sentences rather than treating every prediction as a strong emotional signal.
6. **Swappable**: Configured in `config/settings.py` (`DEFAULT_SETTINGS.model_name`), so another Hugging Face classifier can be substituted without changing application code.

## 2. Candidate Public Datasets Compared

| Dataset | Size | Labels | License | Known Limitations |
|---|---|---|---|---|
| **`dair-ai/emotion`** | 20,000 English tweets (16k train / 2k val / 2k test) | 6 single-label (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`) | `other` (educational & research use only) | No `neutral` class; Twitter-specific slang/style; class imbalance (`joy` and `sadness` dominate, `surprise` is rare). |
| **`google-research-datasets/go_emotions`** | ~58,000 Reddit comments | 28 multi-label (27 emotions + `neutral`) | Apache 2.0 | Reddit-specific domain/slang; multi-label ambiguity; severe class imbalance across rare emotions. |

## 3. Pretrained vs. Fine-Tuning Decision

For Task 01, using `j-hartmann/emotion-english-distilroberta-base` directly without custom fine-tuning is the right engineering choice:
- It already aligns with Ekman's 6 basic emotions + `neutral`.
- Fine-tuning a transformer on CPU is slow and unnecessary before validating the end-to-end MoodBloom pipeline.
- We provide `ai/evaluate.py` to benchmark the model reproducibly on public test data (`dair-ai/emotion`).

## 4. Documented Model Limitations

- **Sarcasm & Irony**: Literal positive words in sarcastic sentences (e.g., *"Oh great, another crash"*) may be misclassified as `joy` or `surprise`.
- **Short & Ambiguous Text**: Very short inputs (3–5 words) lack context and can yield unstable confidence scores.
- **Multilingual / Non-English Input**: Trained on English text; non-English or code-switched text is out-of-distribution.
- **Class Imbalance & Domain Shift**: Published accuracy differs when evaluated on single-domain corpora (e.g., Twitter vs. personal notes).
- **Not a Clinical Tool**: Confidence scores are softmax probabilities over model logits, **not** clinical measurements of a person's mental health or true emotional state.
