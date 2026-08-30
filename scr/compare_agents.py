"""Порівняння ReAct vs Plan-and-Execute на одних і тих самих цілях (бонус).

Прогонить обидва агенти на кількох цілях різної складності й записує метрики
(кроки, кількість tool-викликів, час, фінальна відповідь) у
comparison_results.json. Якісну оцінку відповіді робить людина (читає реальний
текст final_response) — скрипт її не оцінює автоматично.

Свідомо уникаємо ризикового tool (make_phone_call) у цілях порівняння: ReAct
виконав би дзвінок одразу (без HITL — див. graph_react/builder.py), а PnE
зупинився б на interrupt() і зламав би автоматичний прогін без участі людини.
HITL уже окремо продемонстровано в run_demo.py/demo_persistence.py — тут
порівнюємо саме кроки/час/якість.

Запуск: python scr/compare_agents.py
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scr/

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from graph.builder import build_plan_execute_graph
from graph_react.builder import build_react_graph

GOALS = [
    {
        "id": "simple",
        "text": "Постав будильник на 07:30 з міткою Ранок.",
    },
    {
        "id": "medium",
        "text": "Постав таймер на 5 хвилин для кави і нагадування 2026-09-01 09:00 купити подарунок.",
    },
    {
        "id": "complex",
        "text": (
            "Дізнайся яка політика дзвінків вночі, а потім постав будильник "
            "на 7:30 і таймер на 10 хвилин на пробіжку."
        ),
    },
]

RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "comparison_results.json"
)


def _invoke_with_retry(fn, *args, max_retries: int = 5, default_delay: float = 20.0, **kwargs):
    """Прогнати fn(*args, **kwargs), автоматично повторюючи при 429 RESOURCE_EXHAUSTED.

    Безкоштовний тариф Gemini API має жорсткий ліміт запитів/хвилину (15/хв на
    момент розробки) — на кількох цілях поспіль (кожна — кілька LLM-викликів
    planner/executor/replanner чи agent/tools) ліміт вичерпується посеред
    порівняння. Google повертає у тексті помилки "retry in Ns" — довіряємо
    цій підказці замість довільної паузи.
    """
    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - навмисно широко: ловимо будь-яку 429-помилку від google-genai
            message = str(exc)
            if "RESOURCE_EXHAUSTED" not in message and "429" not in message:
                raise
            if attempt == max_retries:
                raise
            match = re.search(r"retry in ([\d.]+)s", message)
            delay = float(match.group(1)) + 2 if match else default_delay
            print(f"    [rate limit] 429 від Gemini API, чекаю {delay:.0f}с і повторюю ({attempt + 1}/{max_retries})...")
            time.sleep(delay)


def _count_tool_calls_react(messages) -> int:
    """Порахувати кількість реальних tool calls у ReAct-траєкторії (без AssistantResponse)."""
    count = 0
    for msg in messages:
        for tc in getattr(msg, "tool_calls", None) or []:
            if tc["name"] != "AssistantResponse":
                count += 1
    return count


def run_react(goal: str) -> dict:
    app = build_react_graph()
    state = {
        "messages": [HumanMessage(content=goal)],
        "step_count": 0,
        "trajectory": [],
        "start_time": time.monotonic(),
        "step_hashes": [],
    }
    start = time.perf_counter()
    result = _invoke_with_retry(app.invoke, state)
    elapsed = time.perf_counter() - start

    last = result["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    structured = next((tc["args"] for tc in tool_calls if tc["name"] == "AssistantResponse"), None)
    final_text = structured["user_message"] if structured else str(last.content)

    return {
        "agent": "ReAct",
        "steps": result["step_count"],
        "tool_calls": _count_tool_calls_react(result["messages"]),
        "elapsed_seconds": round(elapsed, 2),
        "final_response": final_text,
    }


def run_plan_execute(goal: str, thread_id: str) -> dict:
    graph = build_plan_execute_graph(MemorySaver())
    config = {"configurable": {"thread_id": thread_id}}

    start = time.perf_counter()
    result = _invoke_with_retry(
        graph.invoke,
        {"input": goal, "plan": [], "past_steps": [], "response": None},
        config=config,
    )
    elapsed = time.perf_counter() - start

    return {
        "agent": "Plan-and-Execute",
        "steps": result.get("iterations", 0),
        "tool_calls": len(result.get("past_steps", [])),
        "elapsed_seconds": round(elapsed, 2),
        "final_response": result.get("response"),
    }


def main():
    all_results = []
    for goal in GOALS:
        print(f"\n=== Ціль [{goal['id']}]: {goal['text']} ===")

        react_result = run_react(goal["text"])
        print(
            f"  ReAct:             steps={react_result['steps']}, "
            f"tool_calls={react_result['tool_calls']}, "
            f"time={react_result['elapsed_seconds']}s"
        )

        pe_result = run_plan_execute(goal["text"], thread_id=f"compare-{goal['id']}")
        print(
            f"  Plan-and-Execute:  steps={pe_result['steps']}, "
            f"tool_calls={pe_result['tool_calls']}, "
            f"time={pe_result['elapsed_seconds']}s"
        )

        all_results.append({
            "goal_id": goal["id"],
            "goal_text": goal["text"],
            "react": react_result,
            "plan_execute": pe_result,
        })

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nРезультати збережено в {RESULTS_PATH}")


if __name__ == "__main__":
    main()
