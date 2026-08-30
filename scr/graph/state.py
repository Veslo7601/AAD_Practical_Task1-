"""Стан графа та Pydantic-моделі structured output для Plan-and-Execute агента.

Ключова відмінність від ReAct (ДЗ1): тут немає єдиного циклу "agent -> tools",
натомість є явний план (список кроків), який виконується послідовно, а після
кожного кроку окремий вузол (replanner) вирішує, чи план ще актуальний.
"""
from typing import List, Literal, Optional, Tuple, TypedDict

from pydantic import BaseModel, Field


class PlanExecuteState(TypedDict):
    """Стан, що передається між вузлами planner -> executor -> replanner.

    Саме цей TypedDict зберігається SqliteSaver-ом у agent_state.db на кожному
    "супер-кроці" графа, що і дає змогу відновити виконання після перезапуску.

    Усі поля перезаписуються ЦІЛКОМ (без reducer'ів) — зокрема past_steps
    повертається executor-ом як повний оновлений список, а не лише новий
    елемент. Це навмисно: без reducer'а planner_node може безпечно
    ІНІЦІАЛІЗУВАТИ past_steps=[] на початку нового запуску (в т.ч. якщо той
    самий thread_id використовується повторно для нової цілі) — з reducer'ом
    типу operator.add такий запис лише додався б до історії попереднього
    запуску, а не замінив би її.
    """

    input: str  # оригінальна ціль користувача
    plan: List[str]  # кроки плану, що ЩЕ ЛИШИЛОСЬ виконати
    past_steps: List[Tuple[str, str]]  # (крок, результат) — повний список
    response: Optional[str]  # фінальна відповідь користувачу (None -> ще не завершено)
    iterations: int  # кількість пройдених executor->replanner циклів (захист від нескінченного replanning)


class Plan(BaseModel):
    """Structured output planner-а: повний план дій для досягнення цілі."""

    goal: str = Field(description="Переформульована ціль користувача одним реченням")
    steps: List[str] = Field(
        min_length=1,
        description=(
            "Впорядкований список конкретних, атомарних кроків для досягнення цілі. "
            "Кожен крок має бути настільки конкретним, щоб його можна було виконати "
            "одним викликом інструменту (tool) або одним пошуком у базі знань. "
            "Список має містити щонайменше один крок."
        ),
    )


class ReplanDecision(BaseModel):
    """Structured output replanner-а: що робити далі з планом."""

    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "'continue' — план ще актуальний, продовжити виконання наступного кроку; "
            "'replan' — потрібно скласти новий/скоригований план (наприклад, через "
            "помилку валідації аргументів tool); "
            "'finish' — ціль досягнута (або досягнення неможливе), завершити роботу."
        )
    )
    updated_plan: Optional[List[str]] = Field(
        default=None,
        description="Новий список кроків, що лишились виконати. Заповнюється лише при action='replan'.",
    )
    final_response: Optional[str] = Field(
        default=None,
        description="Фінальне повідомлення користувачу. Заповнюється лише при action='finish'.",
    )
    reasoning: str = Field(description="Коротке пояснення українською, чому прийнято саме таке рішення")


class ApprovalRequest(BaseModel):
    """Форма payload, що передається у interrupt() перед ризиковою дією.

    Не використовується напряму LangGraph-ом (interrupt приймає будь-який
    серіалізовний обʼєкт), але документує контракт між executor-ом і людиною,
    яка підтверджує/відхиляє дію.
    """

    tool: str = Field(description="Назва ризикового інструменту, що очікує підтвердження")
    args: dict = Field(description="Аргументи, з якими інструмент буде викликано")
    step: str = Field(description="Крок плану, в рамках якого відбувається виклик")
    reason: str = Field(description="Пояснення, чому ця дія вважається ризиковою")


class ApprovalDecision(BaseModel):
    """Форма значення, яким людина резюмує interrupt() (Command(resume=...))."""

    approved: bool = Field(description="True - дозволити виконання tool, False - відхилити")
    comment: str = Field(default="", description="Необовʼязковий коментар/причина рішення людини")
