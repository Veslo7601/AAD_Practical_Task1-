"""Дрібні допоміжні функції, спільні для вузлів графа (уникаємо дублювання)."""
from typing import List, Tuple


def format_past_steps(past_steps: List[Tuple[str, str]]) -> str:
    """Форматує список (крок, результат) для вставки у промпт executor/replanner."""
    if not past_steps:
        return "(ще нічого не виконано)"
    return "\n".join(f"{i + 1}. {step} -> {result}" for i, (step, result) in enumerate(past_steps))
