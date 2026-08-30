"""Побудова LangGraph ReAct-агента: цикл agent (LLM) -> tools -> agent.

На відміну від Plan-and-Execute (`graph/builder.py`), тут немає окремого
плану: LLM сама вирішує наступний крок (tool call чи завершення) у кожній
ітерації, дивлячись на всю історію повідомлень, — класичний ReAct-цикл
LLM -> tools -> LLM.

Захисні механізми (Завдання 2):
  - max_steps        — обмеження кількості ітерацій циклу (за замовчуванням 10).
  - timeout          — загальний тайм-аут виконання, time.monotonic() (120с).
  - LoopDetector     — детекція повторюваних (ідентичних) "сигнатур кроку".
  - TrajectoryLogger — опційне логування кожного кроку у JSON (trajectory.json).

HITL і checkpointer НЕ реалізовані тут навмисно: за проєктним рішенням обидва
реалізовано лише в Plan-and-Execute-гілці (`graph/`), де для interrupt()
потрібен персистентний checkpointer (див. README, розділ про ReAct). Тут
make_phone_call (ризиковий tool для PnE) виконується без підтвердження
людини — ReAct-агент лишається простим циклом без цієї production-можливості.
"""
import time

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from graph_react.state import AgentState, AssistantResponse
from graph_react.safety import LoopDetector, is_timed_out
from llm import get_chat_llm
from tools.Alarm import set_alarm
from tools.Timer import set_timer
from tools.Reminder import set_reminder
from tools.PhoneCall import make_phone_call
from tools.knowledge import search_knowledge

ASSISTANT_TOOLS = [set_alarm, set_timer, set_reminder, make_phone_call, search_knowledge]

# Значення за замовчуванням — точно ті, що вимагає завдання (max_steps=10, timeout=120с).
DEFAULT_MAX_STEPS = 10
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_LOOP_MAX_REPEATS = 3

_SYSTEM_PROMPT = (
    "Ти — ReAct-агент персонального асистента побутових команд. У кожному кроці "
    "дивись на всю історію діалогу і сам вирішуй, що робити далі: викликати один "
    "чи кілька tools (set_alarm, set_timer, set_reminder, make_phone_call), "
    "звернутись до search_knowledge, якщо крок вимагає довідкової інформації "
    "(політики, обмеження, поради асистента), або — якщо ціль користувача вже "
    "ПОВНІСТЮ досягнута — викликати AssistantResponse з підсумком виконаних дій. "
    "Не викликай AssistantResponse, поки лишились дії з початкового запиту, які "
    "ще не виконано."
)


def _step_info(step: int, response: AIMessage, tool_calls: list, flag: str | None = None) -> dict:
    """Сформувати запис кроку для полегшеної траєкторії в state['trajectory']."""
    info = {"step": step, "content": response.content, "tool_calls": tool_calls}
    if flag:
        info["flag"] = flag
    return info


def _last_input_text(messages: list) -> str:
    """Дістати текст останнього людського/tool-повідомлення для логування."""
    for msg in reversed(messages):
        if getattr(msg, "type", None) in ("human", "tool"):
            return str(msg.content)
    return ""


def build_react_graph(
    max_steps: int = DEFAULT_MAX_STEPS,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    loop_max_repeats: int = DEFAULT_LOOP_MAX_REPEATS,
    trajectory_logger=None,
):
    """Побудувати скомпільований StateGraph ReAct-агента.

    Args:
        max_steps: макс. кількість ітерацій циклу agent<->tools.
        timeout_seconds: загальний тайм-аут виконання (від state['start_time']).
        loop_max_repeats: скільки однакових "сигнатур кроку" (tool calls) поспіль
            вважати зацикленням.
        trajectory_logger: опційний graph_react.logger.TrajectoryLogger. Якщо
            передано, кожен крок agent/tools додатково пишеться туди (для
            подальшого logger.save('trajectory.json')).
    """
    llm_with_tools = get_chat_llm().bind_tools(ASSISTANT_TOOLS + [AssistantResponse])
    loop_detector = LoopDetector(max_repeats=loop_max_repeats)

    def agent_node(state: AgentState) -> dict:
        step = state.get("step_count", 0)
        start_time = state.get("start_time") or time.monotonic()
        trajectory = state.get("trajectory", [])
        step_hashes = state.get("step_hashes", [])

        if step >= max_steps:
            response = AIMessage(content=(
                f"Досягнуто ліміт кроків ({max_steps}). Часткова відповідь: "
                f"агента зупинено після {step} кроків, не всі дії могли бути завершені."
            ))
            if trajectory_logger:
                trajectory_logger.log_step(
                    len(trajectory_logger.steps), "agent",
                    _last_input_text(state["messages"]), response.content, [],
                )
            return {
                "messages": [response],
                "step_count": step,
                "trajectory": trajectory + [_step_info(step, response, [], "max_steps_reached")],
                "start_time": start_time,
                "step_hashes": step_hashes,
            }

        if is_timed_out(start_time, timeout_seconds):
            response = AIMessage(content=(
                f"Перевищено загальний тайм-аут виконання ({timeout_seconds} сек). "
                f"Виконання зупинено достроково."
            ))
            if trajectory_logger:
                trajectory_logger.log_step(
                    len(trajectory_logger.steps), "agent",
                    _last_input_text(state["messages"]), response.content, [],
                )
            return {
                "messages": [response],
                "step_count": step,
                "trajectory": trajectory + [_step_info(step, response, [], "timeout")],
                "start_time": start_time,
                "step_hashes": step_hashes,
            }

        llm_messages = [SystemMessage(content=_SYSTEM_PROMPT)] + list(state["messages"])
        response = llm_with_tools.invoke(llm_messages)
        tool_calls = getattr(response, "tool_calls", []) or []

        new_hashes = step_hashes
        flag = None
        if tool_calls:
            step_hash = loop_detector.hash_step(tool_calls)
            new_hashes = step_hashes + [step_hash]
            if loop_detector.is_looping(new_hashes):
                tool_names = ", ".join(tc["name"] for tc in tool_calls)
                response = AIMessage(content=(
                    f"Виявлено зациклення: інструмент(и) [{tool_names}] викликано "
                    f"з тими самими аргументами {loop_max_repeats} рази поспіль. "
                    f"Зупиняю виконання."
                ))
                tool_calls = []
                flag = "loop_detected"

        if trajectory_logger:
            trajectory_logger.log_step(
                len(trajectory_logger.steps), "agent",
                _last_input_text(state["messages"]),
                str(response.content) if response.content else str(tool_calls),
                tool_calls,
            )

        return {
            "messages": [response],
            "step_count": step + 1,
            "trajectory": trajectory + [_step_info(step, response, tool_calls, flag)],
            "start_time": start_time,
            "step_hashes": new_hashes,
        }

    def tools_node(state: AgentState) -> dict:
        """Виконує tool call(и) через ToolNode і додатково логує результат."""
        result = ToolNode(ASSISTANT_TOOLS).invoke(state)

        if trajectory_logger:
            last_ai = next(
                (m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None
            )
            calls = getattr(last_ai, "tool_calls", []) if last_ai else []
            for msg, call in zip(result.get("messages", []), calls):
                trajectory_logger.log_step(
                    len(trajectory_logger.steps), "tools",
                    f"{call.get('name')}({call.get('args')})",
                    str(msg.content),
                    [call],
                )

        return result

    def router(state: AgentState):
        """Conditional edge: якщо LLM повернула tool_calls -> tools, інакше -> END."""
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None)

        if not tool_calls:
            return END
        if any(tc["name"] == "AssistantResponse" for tc in tool_calls):
            return END
        return "tools"

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tools_node)

    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", router, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent")

    return workflow.compile()
