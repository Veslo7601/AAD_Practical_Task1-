"""Демонстрація SqliteSaver persistence через ДВІ ОКРЕМІ команди/процеси (Завдання 2).

Кожен запуск цього скрипту — окремий процес Python з новим з'єднанням до того
самого файлу agent_state.db. Це чесна демонстрація "зупинити -> перезапустити
процес -> продовжити з того самого місця через thread_id", а не імітація в
рамках одного процесу.

Сценарій 1 — відновлення стану після "перезапуску":
    python scr/demo_persistence.py start --thread demo1 --goal "Постав будильник
        на 7:30, а потім зателефонуй +380671112233"
    (граф доходить до interrupt() перед дзвінком і зупиняється; процес завершується)

    python scr/demo_persistence.py resume --thread demo1 --decision approve
    (НОВИЙ процес, той самий thread_id -> продовжує рівно з місця зупинки)

Сценарій 2 — незалежність thread_id (різні сесії в тому самому файлі БД):
    python scr/demo_persistence.py start --thread demo2 --goal "Постав таймер на 5 хвилин"
    python scr/demo_persistence.py inspect --thread demo1   # стан demo1 не зачепило
    python scr/demo_persistence.py inspect --thread demo2

Сценарій reject:
    python scr/demo_persistence.py start --thread demo3 --goal "Зателефонуй +380671112233"
    python scr/demo_persistence.py resume --thread demo3 --decision reject --comment "Занадто пізно"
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


def _print_result(result: dict) -> None:
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print("Граф зупинено на interrupt() — чекає підтвердження людини:")
        print(f"   Крок:       {payload['step']}")
        print(f"   Інструмент: {payload['tool']}")
        print(f"   Аргументи:  {payload['args']}")
        print(f"   Причина:    {payload['reason']}")
        print("\n   Процес завершується. Продовжити:")
        print("   python scr/demo_persistence.py resume --thread <thread_id> --decision approve|reject")
        return

    print(f"План, що лишився: {result.get('plan')}")
    for step, res in result.get("past_steps", []):
        # past_steps зберігає сирий JSON-контракт tools; describe() — лише для
        # приємного виводу в термінал (агент сам бачить сирий JSON).
        print(f"  [DONE] {step}\n    -> {describe(res)}")
    if result.get("response"):
        print(f"\n=== Фінальна відповідь ===\n{result['response']}")


def main():
    parser = argparse.ArgumentParser(description="Демонстрація persistence/HITL через окремі процеси")
    parser.add_argument("action", choices=["start", "resume", "inspect"])
    parser.add_argument("--thread", default="demo1", help="thread_id сесії")
    parser.add_argument("--goal", default="Постав будильник на 7:30", help="Ціль (лише для 'start')")
    parser.add_argument("--decision", choices=["approve", "reject"], default="approve")
    parser.add_argument("--comment", default="", help="Причина відмови (для reject)")
    args = parser.parse_args()

    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        graph = build_plan_execute_graph(checkpointer)
        config = {"configurable": {"thread_id": args.thread}}

        print(f"[process pid={os.getpid()}] thread_id={args.thread} db={DB_PATH}\n")

        if args.action == "start":
            result = graph.invoke(
                {"input": args.goal, "plan": [], "past_steps": [], "response": None},
                config=config,
            )
            _print_result(result)

        elif args.action == "resume":
            decision = {"approved": args.decision == "approve", "comment": args.comment}
            result = graph.invoke(Command(resume=decision), config=config)
            _print_result(result)

        elif args.action == "inspect":
            snapshot = graph.get_state(config)
            print("Збережений стан (checkpoint):")
            print(f"  values = {snapshot.values}")
            print(f"  next   = {snapshot.next}  (порожньо -> граф завершено; непорожньо -> є що продовжити)")


if __name__ == "__main__":
    main()
