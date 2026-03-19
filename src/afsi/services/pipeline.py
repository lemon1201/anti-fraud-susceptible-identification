from typing import Dict, Any
from afsi.models.schemas import TaskInput
from afsi.services.classifier import classify_task
from afsi.services.retriever import retrieve_cases
from afsi.services.module_extractor import extract_module_candidates
from afsi.services.ahp_selector import select_modules


def run_pipeline(req: TaskInput) -> Dict[str, Any]:
    classified = classify_task(req)
    hits = retrieve_cases(classified.industry, classified.task_type, top_n=5)
    case_ids = [h.case_id for h in hits]

    module_types = ["labeling", "url_model", "app_model", "risk_scoring"]
    candidates = extract_module_candidates(case_ids, module_types)

    weights = {
        "accuracy_fit": 0.35,
        "coverage": 0.25,
        "stability": 0.2,
        "cost": 0.1,
        "interpretability": 0.1,
    }
    selected = select_modules(candidates, weights)

    return {
        "classified": classified,
        "retrieved_case_ids": case_ids,
        "selected": selected,
    }
