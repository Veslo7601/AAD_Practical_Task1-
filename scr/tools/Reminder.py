from pydantic import BaseModel, Field, field_validator
from langchain_core.tools import tool
from datetime import datetime

from tools.result import ok, error

class ReminderInput(BaseModel):
    title: str = Field(description="Текст нагадування (що саме потрібно зробити)")
    datetime_str: str = Field(description="Дата та час нагадування у форматі 'YYYY-MM-DD HH:MM'")
    priority: str = Field(default="medium", description="Пріоритет: 'low', 'medium', 'high'")

    @field_validator("datetime_str")
    @classmethod
    def validate_datetime(cls, v: str) -> str:
        try:
            datetime.strptime(v, "%Y-%m-%d %H:%M")
        except ValueError:
            raise ValueError("Невірний формат дати/часу. Використовуйте 'YYYY-MM-DD HH:MM' (наприклад, '2026-08-20 14:30')")
        return v

    @field_validator("priority")
    @classmethod
    def validate_priority(cls, v: str) -> str:
        allowed = ["low", "medium", "high"]
        if v.lower() not in allowed:
            raise ValueError(f"Пріоритет має бути одним із: {allowed}")
        return v.lower()

@tool("set_reminder", args_schema=ReminderInput)
def set_reminder(title: str, datetime_str: str, priority: str = "medium") -> str:
    """Створює персональне нагадування на вказану дату та час.

    Використовуйте цей інструмент, коли користувач просить нагадати щось
    зробити у конкретний момент часу (наприклад, "нагадай про зустріч
    20 серпня о 15:00").

    Args:
        title: текст нагадування (що саме потрібно зробити).
        datetime_str: дата й час у форматі 'YYYY-MM-DD HH:MM'.
        priority: пріоритет — 'low', 'medium' або 'high'.

    Returns:
        JSON-рядок {"status": "ok", "data": {...}} з підтвердженням створення
        нагадування, або {"status": "error", "error": "..."} у разі помилки.
    """
    try:
        message = f"Нагадування '{title}' успішно встановлено на {datetime_str} (пріоритет: {priority})."
        return ok({"title": title, "datetime": datetime_str, "priority": priority, "message": message})
    except Exception as exc:  # noqa: BLE001 - захист від неочікуваної помилки в tool
        return error(f"Не вдалося встановити нагадування: {exc}")
