"""Тести вузлів Plan-and-Execute (Завдання 3/4/7).

route_after_replan — чиста функція, тестується без жодного LLM-виклику.
replanner_node на іterations>=MAX_ITERATIONS повертається ДО виклику LLM —
теж детерміновано і без мережі. planner_node на збій LLM тестується через
monkeypatch (без реального виклику). Лише test_plan_execute_basic_cycle
робить реальний прогін усього графа і пропускається без API-ключа.

Запуск: python -m pytest scr/test_graph_pe.py -v
"""
import os

import pytest
from langgraph.graph import END

from graph.replanner import MAX_ITERATIONS, replanner_node, route_after_replan


def test_route_after_replan_to_end_when_response_set():
    state = {"response": "Готово", "plan": ["крок"]}
    assert route_after_replan(state) == END


def test_route_after_replan_to_end_when_plan_empty():
    state = {"response": None, "plan": []}
    assert route_after_replan(state) == END


def test_route_after_replan_to_executor_when_plan_remains():
    state = {"response": None, "plan": ["крок"]}
    assert route_after_replan(state) == "executor"


def test_replanner_stops_at_max_iterations_without_llm_call():
    """При iterations >= MAX_ITERATIONS replanner_node не звертається до LLM
    взагалі — тест детермінований і не потребує API-ключа."""
    state = {
        "input": "ціль",
        "plan": ["крок 1", "крок 2"],
        "past_steps": [("крок X", "результат")],
        "response": None,
        "iterations": MAX_ITERATIONS,
    }
    result = replanner_node(state)

    assert result["plan"] == []
    assert "ліміту" in result["response"]


def test_planner_falls_back_to_single_step_on_llm_failure(monkeypatch):
    """Якщо structured-output LLM-виклик впав (мережа/парсинг), planner_node
    не повинен валити граф — має повернути один "сирий" крок (state['input']),
    та ІНІЦІАЛІЗУВАТИ решту стану (past_steps=[], response=None, iterations=0),
    навіть якщо thread_id раніше вже містив стан попереднього запуску."""
    import graph.planner as planner_module

    class _FailingLLM:
        def invoke(self, messages):
            raise RuntimeError("simulated LLM failure")

    monkeypatch.setattr(planner_module, "_planner_llm", _FailingLLM())

    state = {
        "input": "Постав будильник на 7:30",
        "plan": [],
        "past_steps": [("старий крок", "старий результат")],
        "response": "стара відповідь",
        "iterations": 5,
    }
    result = planner_module.planner_node(state)

    assert result["plan"] == ["Постав будильник на 7:30"]
    assert result["past_steps"] == []
    assert result["response"] is None
    assert result["iterations"] == 0


def test_plan_execute_basic_cycle():
    """Smoke-тест повного графа planner->executor->replanner на простій цілі
    (реальний LLM-виклик, in-memory checkpointer — без запису agent_state.db)."""
    if not os.getenv("Gemini_API_Key_AAD_HW1"):
        pytest.skip("Немає Gemini_API_Key_AAD_HW1 у середовищі — пропускаємо тест з реальним LLM")

    from langgraph.checkpoint.memory import MemorySaver

    from graph.builder import build_plan_execute_graph

    graph = build_plan_execute_graph(MemorySaver())
    config = {"configurable": {"thread_id": "test-pe-basic-cycle"}}
    result = graph.invoke(
        {"input": "Постав таймер на 5 хвилин", "plan": [], "past_steps": [], "response": None},
        config=config,
    )

    assert result["response"] is not None
    assert len(result["past_steps"]) >= 1
