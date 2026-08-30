"""Побудова persisted ChromaDB-бази знань з markdown-документів (Завдання 3).

Запуск (з кореня репозиторію, scr/ додається у sys.path автоматично):
    python scr/rag/ingest.py [--rebuild]

За замовчуванням, якщо папка chroma_db/ вже існує, наповнення не повторюється
(ідемпотентність). --rebuild видаляє попередню базу і будує заново.
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scr/

from langchain_chroma import Chroma
from langchain_core.documents import Document

from llm import get_embeddings

KNOWLEDGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge")
PERSIST_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "chroma_db"
)
COLLECTION_NAME = "assistant_knowledge_base"


def load_documents() -> list[Document]:
    """Читає усі .md файли з scr/rag/knowledge/ у список Document."""
    docs = []
    for filename in sorted(os.listdir(KNOWLEDGE_DIR)):
        if not filename.endswith(".md"):
            continue
        path = os.path.join(KNOWLEDGE_DIR, filename)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        docs.append(Document(page_content=text, metadata={"source": filename}))
    return docs


def build_knowledge_base(rebuild: bool = False) -> Chroma:
    """Створює (або довантажує) persisted Chroma vector store."""
    if rebuild and os.path.isdir(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)

    embeddings = get_embeddings()
    docs = load_documents()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )

    existing = vectorstore.get()
    if not existing["ids"] or rebuild:
        vectorstore.add_documents(docs)

    return vectorstore


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Побудова бази знань асистента у ChromaDB")
    parser.add_argument("--rebuild", action="store_true", help="Перебудувати базу знань з нуля")
    args = parser.parse_args()

    store = build_knowledge_base(rebuild=args.rebuild)
    count = len(store.get()["ids"])
    docs_found = len(load_documents())
    print(f"Знайдено документів у scr/rag/knowledge/: {docs_found}")
    print(f"Записів у ChromaDB ({PERSIST_DIR}): {count}")
