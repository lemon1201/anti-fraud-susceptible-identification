from pathlib import Path

import numpy as np

from afsi.features.app_features import extract_app_physical_features, extract_app_text_features
from afsi.models.schemas import APPPredictRequest, APPPredictResponse, BlacklistRecord
from afsi.storage.blacklist_store import add_blacklist_record


SENSITIVE = {"READ_SMS", "READ_CONTACTS", "RECORD_AUDIO", "READ_CALL_LOG"}


def _predict_by_trained_model(req: APPPredictRequest, physical: dict) -> float | None:
    model_dir = Path("artifacts/app")
    if not model_dir.exists():
        return None

    try:
        from afsi.ml.fusion_models import load_bundle, predict_with_bundle

        bundle = load_bundle(model_dir)
        x = np.array(
            [[
                float(physical["pkg_len"]),
                float(physical["permission_count"]),
                float(physical["sensitive_permission_count"]),
                float(physical["behavior_flag_count"]),
            ]],
            dtype=float,
        )
        return float(predict_with_bundle(bundle, [req.app_text], x)[0])
    except Exception:
        return None


def predict_app(req: APPPredictRequest) -> APPPredictResponse:
    physical = extract_app_physical_features(req.package_name, req.permissions, req.behavior_flags)
    text = extract_app_text_features(req.app_text)

    score = _predict_by_trained_model(req, physical)

    # 无模型时规则兜底
    if score is None:
        score = 0.0
        score += 0.2 if physical["sensitive_permission_count"] >= 2 else 0.05
        score += 0.15 if physical["behavior_flag_count"] >= 2 else 0.05
        score += 0.25 * text["bert_prob_fraud"]
        score += 0.2 * text["tfidf_prob_fraud"]
        score += 0.2 if "domain-new" in req.behavior_flags else 0.0
        score = min(score, 1.0)

    if score >= 0.8:
        fraud_type = "high-risk-fraud-app"
    elif score >= 0.6:
        fraud_type = "suspected-fraud-app"
    else:
        fraud_type = "normal"

    is_fraud = score >= 0.6
    evidence = []
    if physical["sensitive_permission_count"] >= 2:
        evidence.append("敏感权限请求较多")
    if text["keyword_hit_count"] > 0:
        evidence.append("应用文本命中诈骗关键词")
    if "domain-new" in req.behavior_flags:
        evidence.append("行为日志存在可疑新域名访问")

    resp = APPPredictResponse(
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
                entity_type="app",
                entity_id=req.package_name or req.app_name,
                risk_score=resp.risk_score,
                fraud_type=resp.fraud_type,
                source="app_pipeline",
            )
        )

    return resp
