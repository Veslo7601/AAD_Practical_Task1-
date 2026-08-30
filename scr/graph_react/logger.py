"""Логування повної траєкторії виконання ReAct-агента у структурований JSON.

Вимога завдання: "JSON-лог траєкторії виконання". Використовується в
run_react_demo.py (кожен запуск перезаписує trajectory.json у корені
репозиторію) та react_demo_safety.py.
"""
import json
import time
from datetime import datetime, timezone
from typing import Optional


class TrajectoryLogger:
    """Записує кожен крок виконання ReAct-циклу (agent/tools) для post-mortem аналізу."""

    def __init__(self):
        self.steps = []
        self.start_time = time.monotonic()

    def log_step(
        self,
        step_num: int,
        node: str,
        input_data: str,
        output_data: str,
        tool_calls: Optional[list] = None,
    ):
        """Додати один крок траєкторії.

        Args:
            step_num: порядковий номер кроку (наскрізний по всьому запуску).
            node: назва вузла графа ("agent" або "tools").
            input_data: вхідні дані кроку (обрізаються до 500 символів).
            output_data: вихідні дані кроку (обрізаються до 500 символів).
            tool_calls: список tool calls, зроблених на цьому кроці (якщо є).
        """
        self.steps.append({
            "step": step_num,
            "node": node,
            "input": str(input_data)[:500],
            "output": str(output_data)[:500],
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "elapsed_ms": int((time.monotonic() - self.start_time) * 1000),
        })

    def save(self, filepath: str):
        """Зберегти всю траєкторію у JSON-файл."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({
                "total_steps": len(self.steps),
                "total_time_ms": int((time.monotonic() - self.start_time) * 1000),
                "trajectory": self.steps,
            }, f, ensure_ascii=False, indent=2)
        print(f"Trajectory saved: {filepath} ({len(self.steps)} steps)")
