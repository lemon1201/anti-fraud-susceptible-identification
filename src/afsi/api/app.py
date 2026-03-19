from fastapi import FastAPI

from afsi.models.schemas import (
    TaskInput,
    ClassifiedTask,
    RetrieveCasesResponse,
    RiskInput,
    RiskOutput,
    SelectModulesResponse,
)
from afsi.services.classifier import classify_task
from afsi.services.retriever import retrieve_cases
from afsi.services.module_extractor import extract_module_candidates
from afsi.services.ahp_selector import select_modules
from afsi.services.pipeline import run_pipeline
from afsi.services.risk_scorer import score_risk

app = FastAPI(title="anti-fraud-susceptible-identification", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify-task", response_model=ClassifiedTask)
def classify_task_api(req: TaskInput):
    return classify_task(req)


@app.post("/retrieve-cases", response_model=RetrieveCasesResponse)
def retrieve_cases_api(req: TaskInput):
    classified = classify_task(req)
    cases = retrieve_cases(classified.industry, classified.task_type, top_n=5)
    return RetrieveCasesResponse(cases=cases)


@app.post("/select-modules", response_model=SelectModulesResponse)
def select_modules_api(req: TaskInput):
    classified = classify_task(req)
    hits = retrieve_cases(classified.industry, classified.task_type, top_n=5)
    candidates = extract_module_candidates([h.case_id for h in hits], ["labeling", "url_model", "app_model", "risk_scoring"])
    weights = {"accuracy_fit": 0.35, "coverage": 0.25, "stability": 0.2, "cost": 0.1, "interpretability": 0.1}
    result = select_modules(candidates, weights)
    return SelectModulesResponse(selected=result["selected"], explanations=result["explanations"])


@app.post("/pipeline/run")
def pipeline_run(req: TaskInput):
    return run_pipeline(req)


@app.post("/risk/score", response_model=RiskOutput)
def risk_score(req: RiskInput):
    return score_risk(req)
