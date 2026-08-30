"""Вузол executor: виконує РІВНО ОДИН крок плану за один прохід графа.

Human-in-the-Loop: перед виконанням РИЗИКОВОГО tool (make_phone_call) вузол
зупиняє граф через interrupt() і чекає рішення людини (approve/reject).

Важлива примітка щодо interrupt() та реплею: коли граф зупинений на
interrupt(), LangGraph при resume ПОВНІСТЮ повторює виконання цього вузла з
початку (а не продовжує з точки зупинки) — кешованим лишається тільше саме
значення interrupt(), а не будь-який код/LLM-виклик ДО нього. Тому executor
свідомо робить РІВНО ОДИН LLM-виклик на крок (без внутрішнього
ReAct-мультираунду з кількома LLM-викликами до interrupt()) — це мінімізує
(хоча й не усуває повністю за відсутності детермінізму LLM) ризик того, що
аргументи, показані людині, розійдуться з аргументами, які буде виконано
після approve. Докладніше — у README, розділ "Обмеження".
"""
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from graph.state import ApprovalDecision, ApprovalRequest, PlanExecuteState
from graph.utils import format_past_steps
from llm import get_chat_llm
from tools.Alarm import set_alarm
from tools.Timer import set_timer
from tools.Reminder import set_reminder
from tools.PhoneCall import make_phone_call
from tools.knowledge import search_knowledge

# Дії, що потребують підтвердження людини перед виконанням (Завдання 4, HITL).
# Дзвінок — по-справжньому чутлива дія: коштує гроші/час іншої людини, і
# помилковий виклик (невірний номер/час) неможливо "скасувати" так само легко,
# як неправильний будильник чи нагадування.
RISKY_TOOLS = {"make_phone_call"}

ACTION_TOOLS = [set_alarm, set_timer, set_reminder, make_phone_call, search_knowledge]
TOOLS_BY_NAME = {t.name: t for t in ACTION_TOOLS}

_executor_llm = get_chat_llm().bind_tools(ACTION_TOOLS)

_SYSTEM_PROMPT = (
    "Ти — виконавець кроків плану персонального асистента побутових команд. "
    "Тобі дають ОДИН конкретний крок плану — виконай ЛИШЕ його, викликавши "
    "відповідний інструмент. Якщо крок вимагає довідкової інформації (політики, "
    "правила, обмеження асистента) — використай search_knowledge, а не дію. "
    "Якщо крок явно про виконання дії (будильник/таймер/нагадування/дзвінок) — "
    "викликай відповідний інструмент дії. Не виконуй інші кроки плану."
)


def _run_tool_call(tool_call: dict, step: str) -> str:
    """Виконує один tool call. Для ризикових tools спершу питає підтвердження людини."""
    name = tool_call["name"]
    args = tool_call["args"]
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        return f"ПОМИЛКА: невідомий інструмент '{name}'."

    if name in RISKY_TOOLS:
        request = ApprovalRequest(
            tool=name,
            args=args,
            step=step,
            reason=(
                "Дзвінок — чутлива дія (витрачає гроші/час іншої людини, "
                "її неможливо легко скасувати), тому потребує підтвердження людини."
            ),
        )
        raw_decision = interrupt(request.model_dump())
        try:
            decision = ApprovalDecision.model_validate(raw_decision)
        except ValidationError:
            # Невалідне резюме (напр. Command(resume=True) замість dict) —
            # трактуємо як відмову, а не як мовчазний approve.
            decision = ApprovalDecision(approved=False, comment="Некоректний формат рішення людини")

        if not decision.approved:
            reason = f" Причина: {decision.comment}" if decision.comment else ""
            return f"ВІДХИЛЕНО ЛЮДИНОЮ: дію '{name}' з аргументами {args} не виконано.{reason}"

    try:
        return str(tool.invoke(args))
    except ValidationError as exc:
        return f"ПОМИЛКА ВАЛІДАЦІЇ інструменту '{name}': {exc}"
    except Exception as exc:  # noqa: BLE001 - навмисно широко, щоб крок не валив весь граф
        return f"ПОМИЛКА виконання інструменту '{name}': {exc}"


def _stringify_content(content) -> str:
    """Приводить response.content до рядка. Деякі моделі (напр. Gemini з function
    calling) повертають content як список частин ([{'type': 'text', 'text': ...}])
    замість простого рядка."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("text"):
                parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return " ".join(parts) if parts else str(content)
    return str(content)


def executor_node(state: PlanExecuteState) -> dict:
    """Виконує state['plan'][0] одним LLM-викликом + виконанням його tool call(ів)."""
    if not state["plan"]:
        # Захист: за штатної роботи planner завжди дає >=1 крок (Plan.steps
        # має min_length=1), тож сюди потрапити не повинні — але без цієї
        # перевірки такий стан призвів би до IndexError і краху графа.
        return {"past_steps": state["past_steps"], "iterations": state.get("iterations", 0) + 1}

    step = state["plan"][0]
    plan_str = "\n".join(f"- {s}" for s in state["plan"])

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Загальна ціль: {state['input']}\n\n"
                f"Повний план:\n{plan_str}\n\n"
                f"Вже виконано:\n{format_past_steps(state['past_steps'])}\n\n"
                f"Виконай ЗАРАЗ саме цей крок: {step}"
            )
        ),
    ]

    response = _executor_llm.invoke(messages)
    tool_calls = response.tool_calls or []

    if tool_calls:
        tool_results = [_run_tool_call(tc, step) for tc in tool_calls]
        result_text = "; ".join(tool_results)
    elif response.content:
        result_text = _stringify_content(response.content)
    else:
        result_text = "Крок не дав результату."

    return {
        "plan": state["plan"][1:],
        "past_steps": state["past_steps"] + [(step, result_text)],
        "iterations": state.get("iterations", 0) + 1,
    }
