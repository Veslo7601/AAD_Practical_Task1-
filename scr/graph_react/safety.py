"""Захисні механізми ReAct-агента: детекція зациклення та перевірка тайм-ауту.

max_steps реалізовано прямо у graph_react/builder.py (agent_node/router),
оскільки він завʼязаний на step_count у стані графа. Тут — переносні,
тестовані окремо компоненти: LoopDetector та допоміжна функція is_timed_out.

(Аналог для Plan-and-Execute — MAX_ITERATIONS у graph/replanner.py; там це
Plan-and-Execute-специфічний захист від нескінченного replanning-у, тут —
класичний ReAct max_steps/timeout/loop-detection.)
"""
import hashlib
import time
from typing import Iterable


class LoopDetector:
    """Детекція зациклення agent — повторюваних викликів tool(-ів).

    Порівнює НЕ окремі tool calls, а "сигнатуру кроку" — увесь набір
    tool calls, які LLM зробила за один крок (бо агент може викликати
    кілька tools одночасно, напр. set_alarm + set_timer в одному кроці).
    Якщо остання сигнатура повторюється max_repeats разів поспіль —
    це вважається зацикленням.
    """

    def __init__(self, max_repeats: int = 3):
        self.max_repeats = max_repeats

    def hash_step(self, tool_calls: Iterable[dict]) -> str:
        """Обчислити хеш "сигнатури кроку" для списку tool calls."""
        normalized = sorted(
            (tc["name"], tuple(sorted(tc.get("args", {}).items())))
            for tc in tool_calls
        )
        return hashlib.md5(str(normalized).encode()).hexdigest()

    def is_looping(self, step_hashes: list[str]) -> bool:
        """Перевірити, чи останні max_repeats сигнатур кроків ідентичні.

        Returns:
            True, якщо виявлено зациклення.
        """
        if len(step_hashes) < self.max_repeats:
            return False
        last_n = step_hashes[-self.max_repeats:]
        return len(set(last_n)) == 1


def is_timed_out(start_time: float, timeout_seconds: float) -> bool:
    """Перевірити, чи вичерпано загальний тайм-аут виконання агента.

    Використовує time.monotonic(), щоб не залежати від системного годинника.
    """
    return (time.monotonic() - start_time) >= timeout_seconds
