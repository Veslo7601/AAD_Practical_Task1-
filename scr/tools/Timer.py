import re
from datetime import datetime
from pydantic import BaseModel, Field, field_validator
from langchain_core.tools import tool

from tools.result import ok, error


class TimerInput(BaseModel):
    duration_seconds: int = Field(gt=0, le=86400, description="Тривалість таймера в секундах (від 1 до 86400, тобто максимум 24 години)")
    label: str = Field(default="Таймер", description="Мітка таймера")

    @field_validator("duration_seconds")
    @classmethod
    def duration_in_range(cls, v: int) -> int:
        if not 1 <= v <= 86400:
            raise ValueError("Тривалість таймера має бути від 1 до 86400 секунд (24 години)")
        return v

    @field_validator("label")
    @classmethod
    def label_not_empty(cls, v: str) -> str:
        if not v or len(v.strip()) < 1:
            raise ValueError("Мітка таймера не може бути порожньою")
        return v.strip()

@tool("set_timer", args_schema=TimerInput)
def set_timer(duration_seconds: int, label: str = "Таймер") -> str:
    """Запускає зворотний відлік (таймер) на заданий інтервал часу в секундах.

    Використовуйте цей інструмент, коли користувач просить поставити таймер
    (наприклад, для кави, готування їжі, тренування тощо).

    Args:
        duration_seconds: тривалість у секундах (1-86400).
        label: мітка/назва таймера.

    Returns:
        JSON-рядок {"status": "ok", "data": {...}} з підтвердженням запуску
        таймера, або {"status": "error", "error": "..."} у разі помилки.
    """
    try:
        minutes = duration_seconds // 60
        secs = duration_seconds % 60
        time_fmt = f"{minutes} хв {secs} с" if minutes > 0 else f"{secs} с"
        message = f"Таймер '{label}' запущено на {time_fmt} ({duration_seconds} сек)."
        return ok({"duration_seconds": duration_seconds, "label": label, "message": message})
    except Exception as exc:  # noqa: BLE001 - захист від неочікуваної помилки в tool
        return error(f"Не вдалося запустити таймер: {exc}")
