from afsi.features.user_features import extract_user_features
from afsi.models.schemas import UserSusceptibilityRequest, UserSusceptibilityResponse


def predict_user_susceptibility(req: UserSusceptibilityRequest) -> UserSusceptibilityResponse:
    f = extract_user_features(
        req.age,
        req.phone_age_days,
        req.avg_call_duration_sec,
        req.click_fraud_url_count_30d,
        req.install_fraud_app_count_30d,
    )

    score = 0.0
    evidence = []

    if f["phone_age_days"] and f["phone_age_days"] <= 180:
        score += 0.2
        evidence.append("号龄较短")
    if f["avg_call_duration_sec"] and f["avg_call_duration_sec"] <= 20:
        score += 0.15
        evidence.append("通话时长偏短")
    if f["click_fraud_url_count_30d"] >= 1:
        score += min(0.35, 0.12 * f["click_fraud_url_count_30d"])
        evidence.append("近30天点击过涉诈URL")
    if f["install_fraud_app_count_30d"] >= 1:
        score += min(0.35, 0.15 * f["install_fraud_app_count_30d"])
        evidence.append("近30天安装过涉诈APP")

    if req.education_level in {"primary", "junior"}:
        score += 0.1
        evidence.append("受教育程度较低（风险因子）")

    score = min(score, 1.0)
    if score >= 0.75:
        level = "high"
    elif score >= 0.45:
        level = "medium"
    else:
        level = "low"

    return UserSusceptibilityResponse(
        user_id=req.user_id,
        susceptible_score=round(score, 4),
        risk_level=level,
        evidence=evidence,
    )
