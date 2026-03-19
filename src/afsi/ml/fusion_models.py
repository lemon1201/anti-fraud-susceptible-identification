from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from afsi.ml.bert_text import BertEmbedder


@dataclass
class FusionBundle:
    tfidf_vectorizer: TfidfVectorizer
    tfidf_clf: LogisticRegression
    bert_clf: LogisticRegression
    rf_clf: RandomForestClassifier
    bert_model_name: str


def train_fusion_bundle(texts: Iterable[str], physical_x: np.ndarray, y: np.ndarray, bert_model_name: str = "bert-base-chinese") -> FusionBundle:
    texts = list(texts)
    tfidf_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    tfidf_x = tfidf_vectorizer.fit_transform(texts)
    tfidf_clf = LogisticRegression(max_iter=500)
    tfidf_clf.fit(tfidf_x, y)
    tfidf_prob = tfidf_clf.predict_proba(tfidf_x)[:, 1]

    embedder = BertEmbedder(model_name=bert_model_name)
    bert_x = embedder.encode(texts)
    bert_clf = LogisticRegression(max_iter=500)
    bert_clf.fit(bert_x, y)
    bert_prob = bert_clf.predict_proba(bert_x)[:, 1]

    fusion_x = np.column_stack([physical_x, tfidf_prob, bert_prob])
    rf_clf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf_clf.fit(fusion_x, y)

    return FusionBundle(
        tfidf_vectorizer=tfidf_vectorizer,
        tfidf_clf=tfidf_clf,
        bert_clf=bert_clf,
        rf_clf=rf_clf,
        bert_model_name=bert_model_name,
    )


def save_bundle(bundle: FusionBundle, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle.tfidf_vectorizer, out / "tfidf_vectorizer.joblib")
    joblib.dump(bundle.tfidf_clf, out / "tfidf_clf.joblib")
    joblib.dump(bundle.bert_clf, out / "bert_clf.joblib")
    joblib.dump(bundle.rf_clf, out / "rf_clf.joblib")
    (out / "bert_model_name.txt").write_text(bundle.bert_model_name, encoding="utf-8")


def load_bundle(model_dir: str | Path) -> FusionBundle:
    model_dir = Path(model_dir)
    return FusionBundle(
        tfidf_vectorizer=joblib.load(model_dir / "tfidf_vectorizer.joblib"),
        tfidf_clf=joblib.load(model_dir / "tfidf_clf.joblib"),
        bert_clf=joblib.load(model_dir / "bert_clf.joblib"),
        rf_clf=joblib.load(model_dir / "rf_clf.joblib"),
        bert_model_name=(model_dir / "bert_model_name.txt").read_text(encoding="utf-8").strip(),
    )


def predict_with_bundle(bundle: FusionBundle, texts: Iterable[str], physical_x: np.ndarray) -> np.ndarray:
    texts = list(texts)
    tfidf_x = bundle.tfidf_vectorizer.transform(texts)
    tfidf_prob = bundle.tfidf_clf.predict_proba(tfidf_x)[:, 1]

    embedder = BertEmbedder(model_name=bundle.bert_model_name)
    bert_x = embedder.encode(texts)
    bert_prob = bundle.bert_clf.predict_proba(bert_x)[:, 1]

    fusion_x = np.column_stack([physical_x, tfidf_prob, bert_prob])
    return bundle.rf_clf.predict_proba(fusion_x)[:, 1]
