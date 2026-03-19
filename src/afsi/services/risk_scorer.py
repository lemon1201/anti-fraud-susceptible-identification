from afsi.models.schemas import RiskInput, RiskOutput


def score_risk(req: RiskInput) -> RiskOutput:
    score = 0.0
    evidence = []

    text = f"{req.url_text} {req.app_desc}".lower()
    if any(k in text for k in ["兼职", "刷单", "返利", "贷款", "中奖", "客服"]):
        score += 0.35
        evidence.append("文本命中高风险诈骗关键词")

    if len(req.permission_flags) >= 3:
        score += 0.25
        evidence.append("APP权限请求异常偏多")

    if len(req.behavior_flags) >= 2:
        score += 0.25
        evidence.append("行为日志存在高危特征")

    if "short-url" in req.behavior_flags or "domain-new" in req.behavior_flags:
        score += 0.15
        evidence.append("URL来源风险高")

    score = min(score, 1.0)
    if score >= 0.8:
        level = "high"
    elif score >= 0.5:
        level = "medium"
    else:
        level = "low"

    return RiskOutput(user_id=req.user_id, risk_score=round(score, 4), risk_level=level, evidence=evidence)
