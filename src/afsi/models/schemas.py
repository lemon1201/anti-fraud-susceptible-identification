from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class URLPredictRequest(BaseModel):
    url: str
    page_text: str = ""
    whois_age_days: Optional[int] = None
    domain_segments: Optional[int] = None
    has_at_symbol: bool = False
    has_ip_in_domain: bool = False


class URLPredictResponse(BaseModel):
    is_fraud: bool
    fraud_type: str
    risk_score: float
    physical_features: Dict[str, Any]
    text_features: Dict[str, Any]
    evidence: List[str]


class APPPredictRequest(BaseModel):
    app_name: str
    package_name: str = ""
    app_text: str = ""
    permissions: List[str] = Field(default_factory=list)
    behavior_flags: List[str] = Field(default_factory=list)


class APPPredictResponse(BaseModel):
    is_fraud: bool
    fraud_type: str
    risk_score: float
    physical_features: Dict[str, Any]
    text_features: Dict[str, Any]
    evidence: List[str]


class UserSusceptibilityRequest(BaseModel):
    user_id: str
    age: Optional[int] = None
    gender: Optional[str] = None
    occupation: Optional[str] = None
    education_level: Optional[str] = None
    phone_age_days: Optional[int] = None
    avg_call_duration_sec: Optional[float] = None
    click_fraud_url_count_30d: int = 0
    install_fraud_app_count_30d: int = 0


class UserSusceptibilityResponse(BaseModel):
    user_id: str
    susceptible_score: float
    risk_level: str
    evidence: List[str]


class BlacklistRecord(BaseModel):
    entity_type: str
    entity_id: str
    risk_score: float
    fraud_type: str
    source: str


class TaskInput(BaseModel):
    task_id: str = "task-temp"
    title: str
    industry: Optional[str] = "telecom"
    description: str
