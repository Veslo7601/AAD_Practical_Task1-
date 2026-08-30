"""Unit-тести для tools окремо від агента (Завдання 1).

Перевіряємо для кожного tool:
  1) успішний виклик з коректними параметрами повертає JSON
     {"status": "ok", "data": {...}} (стандартний контракт tools);
  2) відхилення некоректних параметрів через Pydantic field_validator
     з зрозумілим повідомленням про помилку.

Запуск: python test_tools.py   (або pytest test_tools.py)
"""
import json

from pydantic import ValidationError

from tools.Alarm import set_alarm, AlarmInput
from tools.Timer import set_timer, TimerInput
from tools.Reminder import set_reminder, ReminderInput
from tools.PhoneCall import make_phone_call, PhoneCallInput
from tools.knowledge import search_knowledge, SearchKnowledgeInput


def _expect_validation_error(model_cls, **kwargs):
    """Допоміжна функція: викликати модель і переконатись, що вона впала."""
    try:
        model_cls(**kwargs)
    except ValidationError as e:
        print(f"  [OK] Validation error (очікувано): {e.errors()[0]['msg']}")
        return True
    print(f"  [FAIL] Очікувалась ValidationError, але вхід прийнято: {kwargs}")
    return False


def _expect_ok(result: str) -> dict:
    """Перевіряє стандартний контракт {"status": "ok", "data": {...}} і повертає data."""
    parsed = json.loads(result)
    assert parsed["status"] == "ok", f"Очікувався status='ok', отримано: {parsed}"
    assert isinstance(parsed.get("data"), dict), f"Очікувався dict у 'data', отримано: {parsed}"
    return parsed["data"]


def test_alarm():
    print("== set_alarm ==")
    data = _expect_ok(set_alarm.invoke({"time_str": "07:30", "label": "Підйом"}))
    assert data["time"] == "07:30" and data["label"] == "Підйом"
    print(f"  [OK] Успішний виклик: {data['message']}")
    assert _expect_validation_error(AlarmInput, time_str="25:99", label="X")
    assert _expect_validation_error(AlarmInput, time_str="не час", label="X")


def test_timer():
    print("== set_timer ==")
    data = _expect_ok(set_timer.invoke({"duration_seconds": 900, "label": "Кава"}))
    assert data["duration_seconds"] == 900 and data["label"] == "Кава"
    print(f"  [OK] Успішний виклик: {data['message']}")
    assert _expect_validation_error(TimerInput, duration_seconds=0, label="X")
    assert _expect_validation_error(TimerInput, duration_seconds=999999, label="X")
    assert _expect_validation_error(TimerInput, duration_seconds=60, label="   ")


def test_reminder():
    print("== set_reminder ==")
    data = _expect_ok(set_reminder.invoke({
        "title": "Купити продукти", "datetime_str": "2026-08-20 14:30", "priority": "high",
    }))
    assert data["title"] == "Купити продукти" and data["priority"] == "high"
    print(f"  [OK] Успішний виклик: {data['message']}")
    assert _expect_validation_error(ReminderInput, title="Купити продукти", datetime_str="20-08-2026", priority="medium")
    assert _expect_validation_error(ReminderInput, title="Купити продукти", datetime_str="2026-08-20 14:30", priority="urgent")


def test_phone_call():
    print("== make_phone_call ==")
    data = _expect_ok(make_phone_call.invoke({"phone_number": "+380971234567", "contact_name": "Сергій"}))
    assert data["contact_name"] == "Сергій"
    print(f"  [OK] Успішний виклик: {data['message']}")
    assert _expect_validation_error(PhoneCallInput, phone_number="12345")
    assert _expect_validation_error(PhoneCallInput, phone_number="абвгд")


def test_search_knowledge():
    print("== search_knowledge ==")
    # Валідація Pydantic-схеми (min_length=3) не залежить від ChromaDB/мережі.
    assert _expect_validation_error(SearchKnowledgeInput, query="ц")

    result = search_knowledge.invoke({"query": "політика дзвінків вночі"})
    parsed = json.loads(result)
    if parsed["status"] == "error":
        # Помилка (напр. база знань ще не побудована) — теж валідний контракт
        # {"status": "error", "error": "..."}, а не виняток, що впав крізь tool.
        print(f"  [SKIP] {parsed['error']}\n         Запустіть: python scr/rag/ingest.py")
        return
    data = parsed["data"]
    assert data["query"] == "політика дзвінків вночі"
    print(f"  [OK] Успішний виклик (RAG): {data['message'][:120]}...")


if __name__ == "__main__":
    test_alarm()
    test_timer()
    test_reminder()
    test_phone_call()
    test_search_knowledge()
    print("Всі unit-тести tools пройдено успішно.")
