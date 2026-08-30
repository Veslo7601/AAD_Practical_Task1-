"""Інтерактивний CLI-запуск Plan-and-Execute агента (одна сесія, один процес).

Запуск (з кореня репозиторію):
    python scr/run_demo.py "Постав будильник на 7:30, а потім дізнайся яка
    політика дзвінків вночі і зателефонуй +380671112233 щоб привітати з
    днем народження"

Демонструє planner -> executor -> replanner, самостійний вибір search_knowledge
vs дії, а також HITL: коли граф зупиняється перед make_phone_call, скрипт
показує деталі й питає підтвердження в терміналі (approve/reject).

Для демонстрації persistence між ОКРЕМИМИ процесами використовуйте
demo_persistence.py — тут же і при перезапуску, і interrupt, і approve/reject
все відбувається в рамках одного запуску процесу.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scr/

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from graph.builder import build_plan_execute_graph
from tools.result import describe

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agent_state.db")


def _print_state(result: dict) -> None:
    print(f"\nПлан, що лишився: {result.get('plan')}")
    for step, res in result.get("past_steps", []):
        # past_steps зберігає сирий JSON-контракт tools ({"status": ...});
        # describe() лише для приємного виводу в термінал, агент бачить сирий JSON.
        print(f"  [DONE] {step}\n    -> {describe(res)}")
    if result.get("response"):
        print(f"\n=== Фінальна відповідь ===\n{result['response']}")


def _handle_interrupts(graph, config, result: dict) -> dict:
    """Поки граф зупинений на interrupt() — показати деталі й запитати рішення людини."""
    while "__interrupt__" in result:
        interrupt_obj = result["__interrupt__"][0]
        payload = interrupt_obj.value
        print("\nПОТРІБНЕ ПІДТВЕРДЖЕННЯ РИЗИКОВОЇ ДІЇ")
        print(f"   Крок плану: {payload['step']}")
        print(f"   Інструмент: {payload['tool']}")
        print(f"   Аргументи:  {payload['args']}")
        print(f"   Причина:    {payload['reason']}")
        answer = input("   Підтвердити виконання? [approve/reject]: ").strip().lower()
        comment = ""
        if answer not in ("approve", "a", "yes", "y"):
            comment = input("   Причина відмови (необов'язково): ").strip()
            decision = {"approved": False, "comment": comment}
        else:
            decision = {"approved": True, "comment": ""}
        result = graph.invoke(Command(resume=decision), config=config)
    return result


def main():
    parser = argparse.ArgumentParser(description="Plan-and-Execute агент побутового асистента")
    parser.add_argument("goal", help="Ціль користувача природною мовою")
    parser.add_argument("--thread", default="demo-session", help="thread_id для checkpointer-а")
    args = parser.parse_args()

    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        graph = build_plan_execute_graph(checkpointer)
        config = {"configurable": {"thread_id": args.thread}}

        print(f"Ціль: {args.goal}\nthread_id: {args.thread}\nБД: {DB_PATH}\n")
        result = graph.invoke(
            {"input": args.goal, "plan": [], "past_steps": [], "response": None},
            config=config,
        )
        result = _handle_interrupts(graph, config, result)
        _print_state(result)


if __name__ == "__main__":
    main()
