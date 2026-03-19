from pathlib import Path

import numpy as np

from afsi.features.url_features import extract_url_physical_features, extract_url_text_features
from afsi.models.schemas import URLPredictRequest, URLPredictResponse, BlacklistRecord
from afsi.storage.blacklist_store import add_blacklist_record


def _predict_by_trained_model(req: URLPredictRequest, physical: dict, text: dict) -> float | None:
    model_dir = Path("artifacts/url")
    if not model_dir.exists():
        return None

    try:
        from afsi.ml.fusion_models import load_bundle, predict_with_bundle

        bundle = load_bundle(model_dir)
        x = np.array(
            [[
                float(physical["whois_age_days"]),
                float(physical["domain_segments"]),
                float(physical["has_at_symbol"]),
                float(physical["has_ip_in_domain"]),
                float(physical["url_len"]),
            ]],
            dtype=float,
        )
        return float(predict_with_bundle(bundle, [req.page_text], x)[0])
    except Exception:
        return None


def predict_url(req: URLPredictRequest) -> URLPredictResponse:
    physical = extract_url_physical_features(
        req.url,
        req.whois_age_days,
        req.domain_segments,
        req.has_at_symbol,
        req.has_ip_in_domain,
    )
    text = extract_url_text_features(req.page_text)

    score = _predict_by_trained_model(req, physical, text)

    # 无模型时规则兜底
    if score is None:
        score = 0.0
        score += 0.25 if physical["whois_age_days"] <= 30 else 0.05
        score += 0.15 if physical["domain_segments"] >= 4 else 0.05
        score += 0.2 * text["bert_prob_fraud"]
        score += 0.2 * text["tfidf_prob_fraud"]
        score += 0.2 if physical["has_ip_in_domain"] == 1 else 0.0
        score = min(score, 1.0)

    if score >= 0.8:
        fraud_type = "high-risk-fraud-url"
    elif score >= 0.6:
        fraud_type = "suspected-fraud-url"
    else:
        fraud_type = "normal"

    is_fraud = score >= 0.6
    evidence = []
    if physical["whois_age_days"] <= 30:
        evidence.append("域名注册时间短")
    if physical["domain_segments"] >= 4:
        evidence.append("域名分段较多")
    if text["keyword_hit_count"] > 0:
        evidence.append("页面文本命中诈骗关键词")

    resp = URLPredictResponse(
        is_fraud=is_fraud,
        fraud_type=fraud_type,
        risk_score=round(score, 4),
        physical_features=physical,
        text_features=text,
        evidence=evidence,
    )

    if is_fraud:
        add_blacklist_record(
            BlacklistRecord(
                entity_type="url",
                entity_id=req.url,
                risk_score=resp.risk_score,
                fraud_type=resp.fraud_type,
                source="url_pipeline",
            )
        )

    return resp
