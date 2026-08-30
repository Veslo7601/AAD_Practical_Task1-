"""Тести ReAct-агента (Завдання 2/7): захисні механізми + базовий цикл.

max_steps/timeout-тести детерміновані і не потребують LLM-виклику (перевіряють
код ДО того, як agent_node встигає звернутись до моделі). LoopDetector і
TrajectoryLogger — чисті unit-тести компонентів. Лише test_react_basic_cycle
робить реальний виклик LLM і пропускається, якщо немає API-ключа в .env.

Запуск: python -m pytest scr/test_react.py -v
"""
import json
import os
import time

import pytest
from langchain_core.messages import HumanMessage

from graph_react.builder import build_react_graph
from graph_react.logger import TrajectoryLogger
from graph_react.safety import LoopDetector, is_timed_out


def _initial_state(goal: str, start_time: float | None = None) -> dict:
    return {
        "messages": [HumanMessage(content=goal)],
        "step_count": 0,
        "trajectory": [],
        "start_time": start_time if start_time is not None else time.monotonic(),
        "step_hashes": [],
    }


def test_loop_detector_detects_repeats():
    """LoopDetector: 3 ідентичні "сигнатури кроку" поспіль -> is_looping True."""
    detector = LoopDetector(max_repeats=3)
    repeated_call = [{"name": "set_timer", "args": {"duration_seconds": 900, "label": "Кава"}}]
    different_call = [{"name": "set_alarm", "args": {"time_str": "07:30", "label": "Підйом"}}]

    hashes = [detector.hash_step(calls) for calls in (different_call, repeated_call, repeated_call)]
    assert detector.is_looping(hashes) is False, "2 повтори з 3 не мають вважатись зацикленням"

    hashes.append(detector.hash_step(repeated_call))
    assert detector.is_looping(hashes) is True, "3 ідентичні сигнатури поспіль мають вважатись зацикленням"


def test_loop_detector_different_args_not_looping():
    """Той самий tool з РІЗНИМИ аргументами не повинен вважатись зацикленням."""
    detector = LoopDetector(max_repeats=3)
    calls = [
        [{"name": "set_timer", "args": {"duration_seconds": 60, "label": "A"}}],
        [{"name": "set_timer", "args": {"duration_seconds": 120, "label": "B"}}],
        [{"name": "set_timer", "args": {"duration_seconds": 180, "label": "C"}}],
    ]
    hashes = [detector.hash_step(c) for c in calls]
    assert detector.is_looping(hashes) is False


def test_is_timed_out():
    """is_timed_out коректно порівнює time.monotonic() зі стартом виконання."""
    now = time.monotonic()
    assert is_timed_out(now - 10, timeout_seconds=5) is True
    assert is_timed_out(now, timeout_seconds=5) is False


def test_trajectory_logger_save(tmp_path):
    """TrajectoryLogger.save() записує валідний JSON зі структурою trajectory.json."""
    logger = TrajectoryLogger()
    logger.log_step(0, "agent", "вхід", "вихід", [])
    logger.log_step(1, "tools", "set_alarm(...)", '{"status": "ok", "data": {}}', [{"name": "set_alarm"}])

    out_file = tmp_path / "trajectory.json"
    logger.save(str(out_file))

    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["total_steps"] == 2
    assert saved["trajectory"][0]["node"] == "agent"
    assert saved["trajectory"][1]["node"] == "tools"


def test_max_steps_stops_graph_without_llm_call():
    """max_steps=0 зупиняє граф ще ДО першого виклику LLM (step(0) >= max_steps(0))."""
    app = build_react_graph(max_steps=0)
    result = app.invoke(_initial_state("Постав будильник на 07:30"))

    assert result["step_count"] == 0
    assert "ліміт кроків" in result["messages"][-1].content
    assert result["trajectory"][-1]["flag"] == "max_steps_reached"


def test_timeout_stops_graph_without_llm_call():
    """timeout=0.001с зі start_time у минулому зупиняє граф ще ДО виклику LLM."""
    app = build_react_graph(timeout_seconds=0.001)
    result = app.invoke(_initial_state("Постав таймер на 5 хвилин", start_time=time.monotonic() - 5))

    assert "тайм-аут" in result["messages"][-1].content
    assert result["trajectory"][-1]["flag"] == "timeout"


def test_react_basic_cycle():
    """Smoke-тест повного циклу agent->tools->agent на простій цілі (реальний LLM-виклик)."""
    if not os.getenv("Gemini_API_Key_AAD_HW1"):
        pytest.skip("Немає Gemini_API_Key_AAD_HW1 у середовищі — пропускаємо тест з реальним LLM")

    app = build_react_graph()
    result = app.invoke(_initial_state("Постав таймер на 5 хвилин з міткою Кава"))

    assert result["step_count"] >= 1
    assert len(result["trajectory"]) >= 1

    last = result["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    finished_via_response = any(tc["name"] == "AssistantResponse" for tc in tool_calls)
    assert finished_via_response or last.content, (
        "Агент має завершитись або структурованою AssistantResponse, або текстом (safety-cutoff)"
    )
