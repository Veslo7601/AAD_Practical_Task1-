"""Інтерактивний CLI-запуск ReAct-агента (один процес, без persistence/HITL).

На відміну від Plan-and-Execute (`run_demo.py`), тут немає ні checkpointer-а,
ні interrupt() для ризикових дій (за проєктним рішенням: HITL і persistence
реалізовано лише для Plan-and-Execute-гілки, див. README) — ReAct-агент
виконує РІВНО ОДИН прогін циклу agent<->tools на одну ціль користувача.

Запуск (з кореня репозиторію):
    python scr/run_react_demo.py "Постав будильник на 7:30 і таймер на 5 хвилин"

Захисні механізми (max_steps=10, timeout=120с, детекція повторів) активні
завжди; кожен запуск перезаписує повну JSON-траєкторію у trajectory.json
(вимога завдання: "JSON-лог траєкторії виконання").
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scr/

from langchain_core.messages import HumanMessage

from graph_react.builder import build_react_graph, DEFAULT_MAX_STEPS, DEFAULT_TIMEOUT_SECONDS
from graph_react.logger import TrajectoryLogger

TRAJECTORY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "trajectory.json"
)


def _print_final(result: dict) -> None:
    last = result["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    structured = next((tc["args"] for tc in tool_calls if tc["name"] == "AssistantResponse"), None)

    print(f"\nКроків виконано: {result.get('step_count')}")
    if structured:
        print(f"Статус: {structured.get('status')}")
        print(f"Підсумок дій: {structured.get('action_summary')}")
        print(f"\n=== Фінальна відповідь ===\n{structured.get('user_message')}")
    else:
        # Агент завершився без AssistantResponse (напр. спрацював max_steps/
        # timeout/LoopDetector) — content уже готовий людський текст.
        print(f"\n=== Фінальна відповідь ===\n{last.content}")


def main():
    parser = argparse.ArgumentParser(description="ReAct-агент побутового асистента")
    parser.add_argument("goal", help="Ціль користувача природною мовою")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    args = parser.parse_args()

    logger = TrajectoryLogger()
    graph = build_react_graph(
        max_steps=args.max_steps,
        timeout_seconds=args.timeout,
        trajectory_logger=logger,
    )

    initial_state = {
        "messages": [HumanMessage(content=args.goal)],
        "step_count": 0,
        "trajectory": [],
        "start_time": time.monotonic(),
        "step_hashes": [],
    }

    print(f"Ціль: {args.goal}\nmax_steps={args.max_steps}, timeout={args.timeout}с\n")
    result = graph.invoke(initial_state)
    _print_final(result)

    logger.save(TRAJECTORY_PATH)


if __name__ == "__main__":
    main()
