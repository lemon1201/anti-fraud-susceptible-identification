from collections import defaultdict
from typing import Dict, List
from afsi.models.schemas import ModuleCandidate


def extract_module_candidates(case_ids: List[str], module_types: List[str]) -> Dict[str, List[ModuleCandidate]]:
    modules = [
        ModuleCandidate(module_id="mod-url-bert", module_type="url_model", content={"algo": "BERT + TFIDF + Siamese + RF/GBDT"}, provenance={"case_id": "case-telecom-001"}),
        ModuleCandidate(module_id="mod-app-multi", module_type="app_model", content={"algo": "desc+perm+behavior multimodal"}, provenance={"case_id": "case-telecom-002"}),
        ModuleCandidate(module_id="mod-weak-active", module_type="labeling", content={"algo": "weak supervision + active learning"}, provenance={"case_id": "case-reg-001"}),
        ModuleCandidate(module_id="mod-risk-score", module_type="risk_scoring", content={"algo": "blacklist + score stratification"}, provenance={"case_id": "case-reg-001"}),
    ]
    out = defaultdict(list)
    for m in modules:
        if m.module_type in module_types:
            out[m.module_type].append(m)
    return dict(out)
