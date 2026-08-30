"""Збирає Plan-and-Execute граф із трьох вузлів: planner -> executor -> replanner.

    START -> planner -> executor -> replanner --(route_after_replan)--> executor
                                                                       \-> END

checkpointer передається ЗОВНІ (SqliteSaver, відкритий викликачем) — сам
builder не володіє з'єднанням з БД, це дозволяє run_demo.py/demo_persistence.py
самим керувати життєвим циклом з'єднання (та демонструвати "перезапуск
процесу" відкриттям нового з'єднання до того самого файлу agent_state.db).
"""
from langgraph.graph import StateGraph, END

from graph.state import PlanExecuteState
from graph.planner import planner_node
from graph.executor import executor_node
from graph.replanner import replanner_node, route_after_replan


def build_plan_execute_graph(checkpointer=None):
    """Будує і компілює Plan-and-Execute граф.

    Args:
        checkpointer: опційний LangGraph checkpointer (напр. SqliteSaver) для
            persistence стану між сесіями (Завдання 2) та для роботи interrupt()
            (Завдання 4) — без checkpointer-а interrupt() використовувати не можна.
    """
    workflow = StateGraph(PlanExecuteState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("replanner", replanner_node)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "replanner")
    workflow.add_conditional_edges(
        "replanner",
        route_after_replan,
        {"executor": "executor", END: END},
    )

    return workflow.compile(checkpointer=checkpointer)
