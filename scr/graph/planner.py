"""Вузол planner: складає ПОВНИЙ план дій ще ДО початку виконання.

Це і є головна відмінність від ReAct (ДЗ1), де LLM вирішувала лише "наступний
крок" на льоту. Тут LLM одразу отримує structured output Plan (goal + steps)
через with_structured_output, і подальші вузли (executor/replanner) виконують
і коригують саме цей план.
"""
from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import PlanExecuteState, Plan
from llm import get_chat_llm

_planner_llm = get_chat_llm().with_structured_output(Plan)

_SYSTEM_PROMPT = (
    "Ти — планувальник для персонального асистента побутових команд. "
    "Твоя задача: розбити ціль користувача на впорядкований список конкретних, "
    "атомарних кроків.\n\n"
    "Доступні можливості виконавця:\n"
    "- дії: set_alarm (будильник), set_timer (таймер), set_reminder (нагадування), "
    "make_phone_call (телефонний дзвінок — це РИЗИКОВА дія, що вимагає підтвердження людини);\n"
    "- довідка: search_knowledge — пошук у базі знань асистента (політики, FAQ, обмеження). "
    "Використовуй окремий крок для search_knowledge, якщо для виконання дії потрібна "
    "довідкова інформація (наприклад, з'ясувати політику чи правило перед дією).\n\n"
    "Кожен крок формулюй так, щоб він відповідав РІВНО одному викликові інструменту. "
    "Не додавай кроків типу 'повідомити користувача про результат' — фінальну відповідь "
    "формує окремий вузол."
)


def planner_node(state: PlanExecuteState) -> dict:
    """Генерує план (Plan) для цілі state['input'] і ІНІЦІАЛІЗУЄ (перезаписує) решту
    стану — важливо, якщо той самий thread_id раніше вже використовувався для
    іншої цілі: past_steps/iterations мають стартувати з нуля, а не додаватись
    до історії попереднього запуску (past_steps без reducer'а — саме тому таке
    перезаписування безпечне, див. graph/state.py)."""
    try:
        plan: Plan = _planner_llm.invoke(
            [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(content=f"Ціль користувача: {state['input']}"),
            ]
        )
        steps = plan.steps
    except Exception:
        # Захист від невдалого structured output (напр. LLM повернула порожній
        # steps, що не проходить Pydantic-валідацію Plan.steps: min_length=1,
        # або мережева/парсингова помилка) — не валимо весь граф, а даємо
        # executor-у рівно один "сирий" крок замість плану.
        steps = [state["input"]]

    return {
        "plan": steps,
        "past_steps": [],
        "response": None,
        "iterations": 0,
    }
