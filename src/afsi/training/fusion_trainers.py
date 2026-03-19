from __future__ import annotations

from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from afsi.training.bert_classifier import predict_proba


SENSITIVE = {"READ_SMS", "READ_CONTACTS", "RECORD_AUDIO", "READ_CALL_LOG"}


def _fit_tfidf_branch(train_texts: List[str], train_y: np.ndarray, val_texts: List[str], test_texts: List[str]):
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    x_train = tfidf.fit_transform(train_texts)
    x_val = tfidf.transform(val_texts)
    x_test = tfidf.transform(test_texts)

    clf = LogisticRegression(max_iter=500)
    clf.fit(x_train, train_y)
    return tfidf, clf, clf.predict_proba(x_train)[:, 1], clf.predict_proba(x_val)[:, 1], clf.predict_proba(x_test)[:, 1]


def train_url_fusion(url_data_dir: str, bert_model_dir: str, out_dir: str) -> None:
    train_df = pd.read_csv(f"{url_data_dir}/train.csv")
    val_df = pd.read_csv(f"{url_data_dir}/val.csv")
    test_df = pd.read_csv(f"{url_data_dir}/test.csv")

    train_y = train_df["label"].to_numpy(dtype=int)
    val_y = val_df["label"].to_numpy(dtype=int)
    test_y = test_df["label"].to_numpy(dtype=int)

    train_phys = np.column_stack([train_df["whois_age_days"], train_df["domain_segments"], train_df["has_at_symbol"], train_df["has_ip_in_domain"], train_df["url"].map(len)])
    val_phys = np.column_stack([val_df["whois_age_days"], val_df["domain_segments"], val_df["has_at_symbol"], val_df["has_ip_in_domain"], val_df["url"].map(len)])
    test_phys = np.column_stack([test_df["whois_age_days"], test_df["domain_segments"], test_df["has_at_symbol"], test_df["has_ip_in_domain"], test_df["url"].map(len)])

    tfidf, tfidf_clf, train_tfidf_p, val_tfidf_p, test_tfidf_p = _fit_tfidf_branch(train_df["page_text"].tolist(), train_y, val_df["page_text"].tolist(), test_df["page_text"].tolist())

    train_bert_p = predict_proba(bert_model_dir, train_df["page_text"].tolist())[:, 1]
    val_bert_p = predict_proba(bert_model_dir, val_df["page_text"].tolist())[:, 1]
    test_bert_p = predict_proba(bert_model_dir, test_df["page_text"].tolist())[:, 1]

    x_train = np.column_stack([train_phys, train_tfidf_p, train_bert_p])
    x_val = np.column_stack([val_phys, val_tfidf_p, val_bert_p])
    x_test = np.column_stack([test_phys, test_tfidf_p, test_bert_p])

    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(x_train, train_y)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf, out / "tfidf_vectorizer.joblib")
    joblib.dump(tfidf_clf, out / "tfidf_clf.joblib")
    joblib.dump(rf, out / "rf_clf.joblib")
    (out / "bert_model_dir.txt").write_text(str(bert_model_dir), encoding="utf-8")


def train_app_fusion(app_data_dir: str, bert_model_dir: str, out_dir: str) -> None:
    train_df = pd.read_csv(f"{app_data_dir}/train.csv")
    val_df = pd.read_csv(f"{app_data_dir}/val.csv")
    test_df = pd.read_csv(f"{app_data_dir}/test.csv")

    train_y = train_df["label"].to_numpy(dtype=int)

    train_phys = np.column_stack([
        train_df["package_name"].map(len),
        train_df["permissions"].fillna("").map(lambda x: len([v for v in str(x).split("|") if v])),
        train_df["permissions"].fillna("").map(lambda x: sum(1 for p in str(x).split("|") if p in SENSITIVE)),
        train_df["behavior_flags"].fillna("").map(lambda x: len([v for v in str(x).split("|") if v])),
    ])
    val_phys = np.column_stack([
        val_df["package_name"].map(len),
        val_df["permissions"].fillna("").map(lambda x: len([v for v in str(x).split("|") if v])),
        val_df["permissions"].fillna("").map(lambda x: sum(1 for p in str(x).split("|") if p in SENSITIVE)),
        val_df["behavior_flags"].fillna("").map(lambda x: len([v for v in str(x).split("|") if v])),
    ])
    test_phys = np.column_stack([
        test_df["package_name"].map(len),
        test_df["permissions"].fillna("").map(lambda x: len([v for v in str(x).split("|") if v])),
        test_df["permissions"].fillna("").map(lambda x: sum(1 for p in str(x).split("|") if p in SENSITIVE)),
        test_df["behavior_flags"].fillna("").map(lambda x: len([v for v in str(x).split("|") if v])),
    ])

    tfidf, tfidf_clf, train_tfidf_p, val_tfidf_p, test_tfidf_p = _fit_tfidf_branch(train_df["app_text"].tolist(), train_y, val_df["app_text"].tolist(), test_df["app_text"].tolist())
    train_bert_p = predict_proba(bert_model_dir, train_df["app_text"].tolist())[:, 1]
    val_bert_p = predict_proba(bert_model_dir, val_df["app_text"].tolist())[:, 1]
    test_bert_p = predict_proba(bert_model_dir, test_df["app_text"].tolist())[:, 1]

    x_train = np.column_stack([train_phys, train_tfidf_p, train_bert_p])
    _ = np.column_stack([val_phys, val_tfidf_p, val_bert_p])
    _ = np.column_stack([test_phys, test_tfidf_p, test_bert_p])

    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(x_train, train_y)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf, out / "tfidf_vectorizer.joblib")
    joblib.dump(tfidf_clf, out / "tfidf_clf.joblib")
    joblib.dump(rf, out / "rf_clf.joblib")
    (out / "bert_model_dir.txt").write_text(str(bert_model_dir), encoding="utf-8")
