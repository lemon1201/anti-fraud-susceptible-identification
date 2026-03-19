from afsi.models.schemas import ClassifiedTask, TaskInput


def classify_task(task: TaskInput) -> ClassifiedTask:
    text = f"{task.title} {task.description}"
    industry = task.industry or "telecom"
    task_type = "susceptible_population_identification"
    confidence = 0.86 if "诈骗" in text or "反诈" in text else 0.72
    return ClassifiedTask(industry=industry, task_type=task_type, confidence=confidence)
