from __future__ import annotations

from pathlib import Path
from typing import List

import joblib
import numpy as np

from afsi.training.bert_classifier import predict_proba


def predict_fusion_prob(model_dir: str | Path, texts: List[str], physical_x: np.ndarray) -> np.ndarray:
    model_dir = Path(model_dir)
    tfidf_vec = joblib.load(model_dir / "tfidf_vectorizer.joblib")
    tfidf_clf = joblib.load(model_dir / "tfidf_clf.joblib")
    rf_clf = joblib.load(model_dir / "rf_clf.joblib")
    bert_model_dir = (model_dir / "bert_model_dir.txt").read_text(encoding="utf-8").strip()

    tfidf_x = tfidf_vec.transform(texts)
    tfidf_prob = tfidf_clf.predict_proba(tfidf_x)[:, 1]
    bert_prob = predict_proba(bert_model_dir, texts)[:, 1]

    fusion_x = np.column_stack([physical_x, tfidf_prob, bert_prob])
    return rf_clf.predict_proba(fusion_x)[:, 1]
