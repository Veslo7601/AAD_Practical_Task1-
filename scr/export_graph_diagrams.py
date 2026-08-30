"""Експорт mermaid-діаграм обох графів (бонус: візуалізація графа).

Використовує graph.get_graph().draw_mermaid() — чистий текст, без залежності
від graphviz/mermaid-cli (draw_mermaid_png() вимагав би додаткових пакетів,
яких немає в requirements.txt). Mermaid-код рендериться нативно на GitHub
у .md-файлах і в самих .mmd-файлах через мовний тег mermaid.

Запуск: python scr/export_graph_diagrams.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scr/

from graph.builder import build_plan_execute_graph
from graph_react.builder import build_react_graph

DOCS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")


def _save_mermaid(mermaid_code: str, filename: str) -> None:
    os.makedirs(DOCS_DIR, exist_ok=True)
    path = os.path.join(DOCS_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(mermaid_code)
    print(f"Збережено: {path}")


def main():
    pe_graph = build_plan_execute_graph()
    _save_mermaid(pe_graph.get_graph().draw_mermaid(), "graph_plan_execute.mmd")

    react_graph = build_react_graph()
    _save_mermaid(react_graph.get_graph().draw_mermaid(), "graph_react.mmd")


if __name__ == "__main__":
    main()
