"""Завантажує persisted ChromaDB і повертає retriever для search_knowledge tool."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scr/

from langchain_chroma import Chroma

from llm import get_embeddings
from rag.ingest import PERSIST_DIR, COLLECTION_NAME

_vectorstore = None


def _get_vectorstore() -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        if not os.path.isdir(PERSIST_DIR):
            raise FileNotFoundError(
                f"База знань не знайдена у '{PERSIST_DIR}'. "
                "Спочатку запустіть: python scr/rag/ingest.py"
            )
        _vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=PERSIST_DIR,
        )
    return _vectorstore


def get_retriever(k: int = 3):
    """Повертає LangChain retriever над персистентною базою знань асистента."""
    return _get_vectorstore().as_retriever(search_kwargs={"k": k})
