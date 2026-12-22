# MoodBloom Models Directory

MoodBloom uses two locally trained models exported from Google Colab:

1. **Text Emotion Detection (`models/Text/Milestone_01/`)** — Active:
   - `model.joblib` (Logistic Regression classifier)
   - `tfidf_vectorizer.joblib` (TF-IDF 1–2 gram vectorizer, max 20,000 features)
   - `label_mapping.json` & `model_config.json`
2. **Vision Emotion Detection (`models/Vision/Milestone_03/`)** — Active:
   - `vision_model.keras` (MobileNetV2 transfer-learning model, `96x96` RGB)
   - `label_mapping.json` & `model_config.json`

`models/Text/Milestone_02/` retains evaluation metrics, configs, and training plots from the BiLSTM learning experiment (its large `.keras` and `tokenizer.json` binaries are excluded from the runtime repository).

Active `.keras` and `.joblib` artifacts are tracked via Git LFS (`.gitattributes`).
