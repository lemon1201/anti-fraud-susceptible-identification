from typing import Dict, Any


def extract_user_features(age: int | None, phone_age_days: int | None, avg_call_duration_sec: float | None, click_fraud_url_count_30d: int, install_fraud_app_count_30d: int) -> Dict[str, Any]:
    return {
        "age": age if age is not None else 0,
        "phone_age_days": phone_age_days if phone_age_days is not None else 0,
        "avg_call_duration_sec": avg_call_duration_sec if avg_call_duration_sec is not None else 0.0,
        "click_fraud_url_count_30d": click_fraud_url_count_30d,
        "install_fraud_app_count_30d": install_fraud_app_count_30d,
    }
