from typing import Dict, Any, List


def extract_app_physical_features(package_name: str, permissions: List[str], behavior_flags: List[str]) -> Dict[str, Any]:
    sensitive_perm = {"READ_SMS", "READ_CONTACTS", "RECORD_AUDIO", "READ_CALL_LOG"}
    return {
        "pkg_len": len(package_name),
        "permission_count": len(permissions),
        "sensitive_permission_count": len([p for p in permissions if p in sensitive_perm]),
        "behavior_flag_count": len(behavior_flags),
    }


def extract_app_text_features(app_text: str) -> Dict[str, Any]:
    text = app_text.lower()
    hit_words = ["贷款", "返利", "中奖", "客服", "兼职", "刷单"]
    hit = sum(1 for k in hit_words if k in text)
    return {
        "keyword_hit_count": hit,
        "text_len": len(app_text),
        "bert_prob_fraud": min(0.25 + 0.1 * hit, 0.95),
        "tfidf_prob_fraud": min(0.2 + 0.08 * hit, 0.9),
    }
