"""Вузол replanner: після кожного виконаного кроку вирішує, що робити далі.

Це і є ключова відмінність Plan-and-Execute від ReAct: замість того, щоб LLM
просто дивилась на результат tool і вирішувала наступну дію "на льоту", тут
окремий вузол явно приймає structured-рішення ReplanDecision:
  - continue — план ще актуальний, виконати наступний запланований крок;
  - replan   — ситуація змінилась (напр. помилка валідації аргументів tool),
               потрібен новий/скоригований список кроків;
  - finish   — ціль досягнута (або досягнення неможливе) -> сформувати
               фінальну відповідь користувачу і завершити граф.
"""
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END

from graph.state import PlanExecuteState, ReplanDecision
from graph.utils import format_past_steps
from llm import get_chat_llm

_replanner_llm = get_chat_llm().with_structured_output(ReplanDecision)

# Захист від нескінченного циклу executor<->replanner (напр. якщо replan
# щоразу дає такий самий некоректний крок). У ReAct-версії (ДЗ1) цю роль
# виконував max_steps/timeout/LoopDetector (видалені як специфічні для
# ReAct-циклу) — тут це мінімальний Plan-and-Execute-відповідний аналог.
MAX_ITERATIONS = 10

_SYSTEM_PROMPT = (
    "Ти — реплановщик для персонального асистента побутових команд. "
    "Тобі дають оригінальну ціль, кроки, що лишились, та історію вже виконаних "
    "кроків з результатами. Виконаний крок може містити 'ПОМИЛКА ВАЛІДАЦІЇ' або "
    "'ВІДХИЛЕНО ЛЮДИНОЮ' — це не збій системи, а сигнал, що план треба переглянути "
    "(action='replan') або завершити з поясненням (action='finish'), а не сліпо "
    "продовжувати.\n\n"
    "Обери 'continue', лише якщо лишились кроки і все йде за планом. "
    "Обери 'replan', якщо потрібно скоригувати кроки, що лишились (напр. виправити "
    "аргумент, який не пройшов валідацію) — тоді ОБОВ'ЯЗКОВО заповни updated_plan "
    "(непорожнім списком). Обери 'finish', якщо кроків не лишилось, або ціль вже "
    "досягнута, або подальше виконання неможливе/недоцільне (напр. людина відхилила "
    "ризикову дію) — тоді ОБОВ'ЯЗКОВО заповни final_response ввічливим підсумком для "
    "користувача українською."
)


def replanner_node(state: PlanExecuteState) -> dict:
    iterations = state.get("iterations", 0)
    if iterations >= MAX_ITERATIONS:
        return {
            "plan": [],
            "response": (
                f"Досягнуто ліміту кроків виконання плану ({MAX_ITERATIONS}). "
                "Зупиняю виконання, щоб уникнути нескінченного циклу replanning-у. "
                f"Виконано кроків: {len(state['past_steps'])}."
            ),
        }

    remaining = "\n".join(f"- {s}" for s in state["plan"]) or "(кроків не лишилось)"
    decision: ReplanDecision = _replanner_llm.invoke(
        [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Оригінальна ціль: {state['input']}\n\n"
                    f"Виконані кроки:\n{format_past_steps(state['past_steps'])}\n\n"
                    f"Кроки, що лишились:\n{remaining}"
                )
            ),
        ]
    )

    if decision.action == "finish":
        response_text = decision.final_response or (
            "Виконання плану завершено. " + decision.reasoning
        )
        return {"plan": [], "response": response_text}

    if decision.action == "replan":
        if decision.updated_plan:
            return {"plan": decision.updated_plan}
        # Модель обрала 'replan', але не надала новий план — продовжувати
        # зі старим порожнім/некоректним планом ризикованіше, ніж чесно
        # завершити з поясненням, тому трактуємо це як 'finish'.
        return {
            "plan": [],
            "response": f"Не вдалося скласти новий план кроків. {decision.reasoning}",
        }

    return {}  # continue — стан не змінюється, executor візьме наступний крок plan[0]


def route_after_replan(state: PlanExecuteState):
    """Conditional edge: END, якщо відповідь готова або кроків не лишилось, інакше -> executor."""
    if state.get("response") is not None:
        return END
    if not state["plan"]:
        return END
    return "executor"
