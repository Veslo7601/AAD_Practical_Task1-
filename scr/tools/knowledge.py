from pydantic import BaseModel, Field
from langchain_core.tools import tool

from rag.retriever import get_retriever
from tools.result import ok, error


class SearchKnowledgeInput(BaseModel):
    query: str = Field(min_length=3, description="Пошуковий запит до бази знань асистента")


@tool("search_knowledge", args_schema=SearchKnowledgeInput)
def search_knowledge(query: str) -> str:
    """Шукає відповідь у базі знань асистента (ChromaDB).

    Використовуйте цей інструмент, коли крок вимагає ДОВІДКОВОЇ інформації —
    політики, обмеження, поради з використання асистента (наприклад, "яка
    політика дзвінків вночі?", "яка максимальна тривалість таймера?"). НЕ
    використовуйте цей інструмент, якщо крок вимагає ВИКОНАННЯ дії (постав
    будильник/таймер/нагадування, зателефонуй) — для дій є окремі інструменти.

    Args:
        query: пошуковий запит українською мовою.

    Returns:
        JSON-рядок {"status": "ok", "data": {...}} з топ-релевантними
        фрагментами бази знань (мітки джерела включно), або
        {"status": "error", "error": "..."}, якщо база знань недоступна чи
        сталася помилка пошуку.
    """
    try:
        retriever = get_retriever(k=3)
        docs = retriever.invoke(query)
    except FileNotFoundError as exc:
        return error(str(exc))
    except Exception as exc:  # noqa: BLE001 - мережеві/embedding-помилки ChromaDB
        return error(f"Помилка пошуку у базі знань: {exc}")

    if not docs:
        return ok({
            "query": query,
            "results": [],
            "message": "Нічого релевантного не знайдено у базі знань.",
        })

    results = [
        {"source": doc.metadata.get("source", "?"), "content": doc.page_content}
        for doc in docs
    ]
    message = "\n\n".join(f"[{r['source']}] {r['content']}" for r in results)
    return ok({"query": query, "results": results, "message": message})
