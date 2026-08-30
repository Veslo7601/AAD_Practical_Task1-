"""Стандартний JSON-контракт результату tools: {status, data} або {status, error}.

Вимога завдання: "Результат — JSON-рядок зі стандартною структурою
{status, data/error}". Кожен tool (Alarm/Timer/Reminder/PhoneCall/knowledge)
повертає рядок через ok()/error() замість довільного людського тексту.

describe() — окремо для CLI-скриптів (run_demo.py, demo_persistence.py), щоб
показувати людині приємне повідомлення замість сирого JSON; сам агент
(executor/replanner) працює з JSON-рядком напряму, describe() йому не потрібен.
"""
import json


def ok(data: dict) -> str:
    """JSON-рядок успішного результату: {"status": "ok", "data": {...}}."""
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def error(message: str) -> str:
    """JSON-рядок помилки: {"status": "error", "error": "..."}."""
    return json.dumps({"status": "error", "error": message}, ensure_ascii=False)


def describe(result: str) -> str:
    """Людино-читабельне представлення результату tool для виводу в CLI.

    Якщо result — валідний JSON нашого контракту з полем 'message' у data,
    показує це повідомлення; для помилки — текст з поля 'error'. Якщо result
    не є JSON цього контракту (напр. executor-ові маркери 'ВІДХИЛЕНО
    ЛЮДИНОЮ'/'ПОМИЛКА ВАЛІДАЦІЇ', що не серіалізуються як JSON) — повертає
    результат без змін.
    """
    try:
        parsed = json.loads(result)
    except (TypeError, ValueError):
        return result
    if not isinstance(parsed, dict):
        return result

    if parsed.get("status") == "ok":
        data = parsed.get("data")
        if isinstance(data, dict) and "message" in data:
            return str(data["message"])
        return str(data)
    if parsed.get("status") == "error":
        return f"Помилка: {parsed.get('error')}"
    return result
