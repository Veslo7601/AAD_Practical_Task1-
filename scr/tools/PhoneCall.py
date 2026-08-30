from pydantic import BaseModel, Field, field_validator
from langchain_core.tools import tool
import re

from tools.result import ok, error

class PhoneCallInput(BaseModel):
    phone_number: str = Field(description="Номер телефону у міжнародному форматі (наприклад, '+380971234567')")
    contact_name: str | None = Field(default=None, description="Ім'я контакту з записничка, якщо відоме")

    @field_validator("phone_number")
    @classmethod
    def validate_phone(cls, v: str) -> str:
        clean_num = re.sub(r"[\s\-\(\)]", "", v)
        # E.164: код країни (1-3 цифри) + номер абонента. Реальні номери
        # мають щонайменше 8 значущих цифр — коротші рядки на кшталт "12345"
        # це не телефонні номери, тому мінімальну довжину перевіряємо явно
        # (сам по собі patern без {8,15} пропускав би й короткі "номери").
        pattern = r"^\+?[1-9]\d{7,14}$"
        if not re.match(pattern, clean_num):
            raise ValueError(
                "Невірний формат телефонного номера. Номер має відповідати E.164 "
                "(код країни + мінімум 8 цифр, наприклад, +380971234567)"
            )
        return clean_num

@tool("make_phone_call", args_schema=PhoneCallInput)
def make_phone_call(phone_number: str, contact_name: str | None = None) -> str:
    """Ініціює вихідний телефонний дзвінок за номером або контактом.

    Використовуйте цей інструмент, коли користувач просить зателефонувати
    комусь за номером телефону або відомим контактом.

    Args:
        phone_number: номер телефону у форматі E.164 (наприклад, '+380971234567').
        contact_name: імʼя контакту, якщо відоме.

    Returns:
        JSON-рядок {"status": "ok", "data": {...}} з підтвердженням ініціації
        дзвінка, або {"status": "error", "error": "..."} у разі помилки.
    """
    try:
        target = f"{contact_name} ({phone_number})" if contact_name else phone_number
        message = f"Набираю {target}..."
        return ok({"phone_number": phone_number, "contact_name": contact_name, "message": message})
    except Exception as exc:  # noqa: BLE001 - захист від неочікуваної помилки в tool
        return error(f"Не вдалося ініціювати дзвінок: {exc}")