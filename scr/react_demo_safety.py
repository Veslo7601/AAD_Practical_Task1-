"""Демонстрація спрацювання захисних механізмів ReAct-агента (Завдання 2).

Свідомо занижуємо ліміти, щоб побачити реальну поведінку агента:
  1) max_steps=1      — агент не встигає завершити багатокроковий запит.
  2) timeout_seconds  — виконання зупиняється ще до відповіді LLM.
  3) LoopDetector     — прогін напряму з підробленим станом, де останні
                        3 "кроки" — ідентичний tool call.

Результат зберігається у react_demo_safety_results.json.

Запуск: python scr/react_demo_safety.py
"""
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scr/

from langchain_core.messages import HumanMessage

from graph_react.builder import build_react_graph
from graph_react.safety import LoopDetector

RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "react_demo_safety_results.json"
)


async def demo_max_steps():
    print("== 1) max_steps ==")
    app = build_react_graph(max_steps=1)
    state = {
        "messages": [HumanMessage(content=(
            "Постав будильник на 07:30 з міткою 'Підйом' і таймер на "
            "15 хвилин (900 сек) для кави."
        ))],
        "step_count": 0,
        "trajectory": [],
        "start_time": time.monotonic(),
        "step_hashes": [],
    }
    res = await app.ainvoke(state)
    last = res["messages"][-1]
    print(f"  Фінальне повідомлення: {last.content}")
    print(f"  step_count={res['step_count']}, кроків у trajectory={len(res['trajectory'])}")
    return {
        "mechanism": "max_steps",
        "config": {"max_steps": 1},
        "final_message": last.content,
        "step_count": res["step_count"],
        "trajectory": res["trajectory"],
    }


async def demo_timeout():
    print("== 2) timeout ==")
    app = build_react_graph(timeout_seconds=0.001)
    state = {
        "messages": [HumanMessage(content="Яка політика дзвінків вночі?")],
        "step_count": 0,
        "trajectory": [],
        "start_time": time.monotonic() - 5,
        "step_hashes": [],
    }
    res = await app.ainvoke(state)
    last = res["messages"][-1]
    print(f"  Фінальне повідомлення: {last.content}")
    return {
        "mechanism": "timeout",
        "config": {"timeout_seconds": 0.001},
        "final_message": last.content,
        "step_count": res["step_count"],
        "trajectory": res["trajectory"],
    }


def demo_loop_detector():
    print("== 3) LoopDetector (unit-рівень) ==")
    detector = LoopDetector(max_repeats=3)
    repeated_call = [{"name": "set_timer", "args": {"duration_seconds": 900, "label": "Кава"}}]
    different_call = [{"name": "set_alarm", "args": {"time_str": "07:30", "label": "Підйом"}}]

    hashes = []
    outcomes = []
    for i, calls in enumerate([different_call, repeated_call, repeated_call, repeated_call], start=1):
        h = detector.hash_step(calls)
        hashes.append(h)
        looping = detector.is_looping(hashes)
        outcomes.append({"step": i, "tool_calls": calls, "is_looping": looping})
        print(f"  Крок {i}: {calls[0]['name']}({calls[0]['args']}) -> is_looping={looping}")

    assert outcomes[-1]["is_looping"] is True, "LoopDetector мав виявити зациклення на 3-му повторі"
    return {"mechanism": "loop_detector", "config": {"max_repeats": 3}, "steps": outcomes}


async def main():
    results = {
        "max_steps_demo": await demo_max_steps(),
        "timeout_demo": await demo_timeout(),
        "loop_detector_demo": demo_loop_detector(),
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Результати демонстрації збережено в {RESULTS_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
