from typing import Dict, Any


RISK_KEYWORDS = ["刷单", "返利", "贷款", "中奖", "客服", "解冻", "验证码"]


def extract_url_physical_features(url: str, whois_age_days: int | None, domain_segments: int | None, has_at_symbol: bool, has_ip_in_domain: bool) -> Dict[str, Any]:
    seg = domain_segments if domain_segments is not None else max(1, url.count(".") + 1)
    return {
        "url_len": len(url),
        "domain_segments": seg,
        "whois_age_days": whois_age_days if whois_age_days is not None else 0,
        "has_at_symbol": int(has_at_symbol),
        "has_ip_in_domain": int(has_ip_in_domain),
    }


def extract_url_text_features(page_text: str) -> Dict[str, Any]:
    text = page_text.lower()
    hit = sum(1 for k in RISK_KEYWORDS if k in text)
    return {
        "keyword_hit_count": hit,
        "text_len": len(page_text),
        # 作为 TF-IDF/BERT 分类概率占位特征
        "bert_prob_fraud": min(0.2 + 0.12 * hit, 0.95),
        "tfidf_prob_fraud": min(0.15 + 0.1 * hit, 0.9),
    }
