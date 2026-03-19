from typing import List
from afsi.models.schemas import CaseHit


def retrieve_cases(industry: str, task_type: str, top_n: int = 5) -> List[CaseHit]:
    # 可替换为真实向量检索；当前用规则打分模拟“已审核案例召回”
    pool = [
        CaseHit(case_id="case-telecom-001", score=0.93, title="运营商反诈触达策略评测"),
        CaseHit(case_id="case-telecom-002", score=0.88, title="短信预警人群筛选方案"),
        CaseHit(case_id="case-reg-001", score=0.84, title="监管侧高风险用户识别"),
    ]
    return pool[:top_n]
