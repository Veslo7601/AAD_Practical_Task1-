"""Фабрики для LLM та embeddings-клієнтів (Google Gemini).

Централізовано в одному місці, щоб planner/executor/replanner та RAG-модулі
(ingest.py, retriever.py) використовували однакові налаштування й один API-ключ
з .env, а не дублювали конструювання клієнтів по всьому коду.
"""
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

GEMINI_API_KEY = os.getenv("Gemini_API_Key_AAD_HW1")

# Чат-модель для planner/executor/replanner. Обрано ту саму
# gemini-flash-lite-latest, що й у ДЗ1 — під час розробки ДЗ1 з'ясувалось,
# що gemini-2.5-flash/-lite недоступні новим API-ключам, а flash-latest має
# дуже низьку денну квоту на free tier (докладніше в README).
CHAT_MODEL = "gemini-flash-lite-latest"

# Модель ембеддингів Gemini для ChromaDB (agentic RAG). Перевірено викликом
# client.models.list() для цього API- key: саме ця модель (а не застаріла
# text-embedding-004/embedding-001) підтримує embedContent для цього ключа.
EMBEDDING_MODEL = "models/gemini-embedding-001"


def get_chat_llm(temperature: float = 0) -> ChatGoogleGenerativeAI:
    """Створює клієнт чат-моделі Gemini."""
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        temperature=temperature,
        google_api_key=GEMINI_API_KEY,
    )


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Створює клієнт embeddings-моделі Gemini для ChromaDB."""
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY,
    )
