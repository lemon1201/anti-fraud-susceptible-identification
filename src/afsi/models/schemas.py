from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class TaskInput(BaseModel):
    task_id: str = "task-temp"
    title: str
    industry: Optional[str] = "telecom"
    description: str


class ClassifiedTask(BaseModel):
    industry: str
    task_type: str
    confidence: float


class CaseHit(BaseModel):
    case_id: str
    score: float
    title: str


class RetrieveCasesResponse(BaseModel):
    cases: List[CaseHit]


class ModuleCandidate(BaseModel):
    module_id: str
    module_type: str
    content: Dict[str, Any]
    provenance: Dict[str, Any]


class SelectModulesResponse(BaseModel):
    selected: Dict[str, Dict[str, Any]]
    explanations: List[str]


class RiskInput(BaseModel):
    user_id: str
    url_text: str = ""
    app_desc: str = ""
    permission_flags: List[str] = Field(default_factory=list)
    behavior_flags: List[str] = Field(default_factory=list)


class RiskOutput(BaseModel):
    user_id: str
    risk_score: float
    risk_level: str
    evidence: List[str]
