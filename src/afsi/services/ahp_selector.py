from typing import Dict, Any, List
from afsi.models.schemas import ModuleCandidate

DIMENSIONS = ["accuracy_fit", "coverage", "stability", "cost", "interpretability"]


def _normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    vals = {k: max(float(weights.get(k, 0.0)), 0.0) for k in DIMENSIONS}
    s = sum(vals.values())
    if s <= 0:
        vals = {"accuracy_fit": 0.35, "coverage": 0.25, "stability": 0.2, "cost": 0.1, "interpretability": 0.1}
        s = sum(vals.values())
    return {k: v / s for k, v in vals.items()}


def _score_candidate(c: ModuleCandidate) -> Dict[str, float]:
    text = str(c.content).lower()
    has_bert = "bert" in text
    has_multi = "multi" in text or "multimodal" in text
    has_active = "active" in text
    return {
        "accuracy_fit": 0.9 if has_bert else 0.78,
        "coverage": 0.88 if has_multi else 0.76,
        "stability": 0.86 if has_active else 0.8,
        "cost": 0.72,
        "interpretability": 0.82,
    }


def select_modules(candidates: Dict[str, List[ModuleCandidate]], weights: Dict[str, float]) -> Dict[str, Any]:
    w = _normalize_weights(weights)
    selected, explanations = {}, []
    for m_type, options in candidates.items():
        best, best_score, best_dim = None, -1.0, None
        for c in options:
            dim = _score_candidate(c)
            score = sum(dim[d] * w[d] for d in DIMENSIONS)
            if score > best_score:
                best, best_score, best_dim = c, score, dim
        if best:
            selected[m_type] = {
                "module_id": best.module_id,
                "score": round(best_score, 4),
                "dimension_scores": {k: round(v, 4) for k, v in best_dim.items()},
                "weights": {k: round(v, 4) for k, v in w.items()},
            }
            explanations.append(f"{m_type} -> {best.module_id} ({round(best_score, 4)})")
    return {"selected": selected, "explanations": explanations}
