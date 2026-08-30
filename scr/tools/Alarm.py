import re
from datetime import datetime
from pydantic import BaseModel, Field, field_validator
from langchain_core.tools import tool

from tools.result import ok, error

class AlarmInput(BaseModel):
    time_str: str = Field(description="Час спрацювання будильника у 24-годинному форматі 'HH:MM'")
    label: str = Field(default="Будильник", description="Назва або мітка будильника")

    @field_validator("time_str")
    @classmethod
    def validate_time(cls, v: str) -> str:
        try:
            datetime.strptime(v, "%H:%M")
        except ValueError:
            raise ValueError("Час будильника має бути у форматі 'HH:MM' (наприклад, '07:30')")
        return v

@tool("set_alarm", args_schema=AlarmInput)
def set_alarm(time_str: str, label: str = "Будильник") -> str:
    """Встановлює будильник на певний час доби.

    Використовуйте цей інструмент, коли користувач просить розбудити його
    або нагадати про подію о конкретній годині (наприклад, "постав будильник
    на 7:30").

    Args:
        time_str: час у форматі 'HH:MM' (24-годинний формат).
        label: назва/мітка будильника.

    Returns:
        JSON-рядок {"status": "ok", "data": {...}} з підтвердженням встановлення
        будильника, або {"status": "error", "error": "..."} у разі помилки.
    """
    try:
        message = f"Будильник '{label}' встановлено на {time_str}."
        return ok({"time": time_str, "label": label, "message": message})
    except Exception as exc:  # noqa: BLE001 - захист від неочікуваної помилки в tool
        return error(f"Не вдалося встановити будильник: {exc}")