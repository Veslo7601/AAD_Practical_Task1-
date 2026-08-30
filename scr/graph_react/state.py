"""Стан ReAct-агента та Pydantic-модель фінальної структурованої відповіді.

На відміну від Plan-and-Execute (`graph/state.py`), тут немає окремого плану:
LLM сама вирішує наступний крок (tool call чи завершення) у кожній ітерації
циклу agent -> tools -> agent, дивлячись на всю історію повідомлень —
класичний ReAct-цикл. AssistantResponse використовується як "псевдо-tool"
(підключений через bind_tools поряд зі справжніми діями) — LLM викликає його,
коли ціль користувача вже повністю досягнута, і граф завершується зі
structured-результатом замість довільного вільного тексту.
"""
from typing import Annotated, Dict, List, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class AgentState(TypedDict):
    """Стан ReAct-графа: історія повідомлень + захисні лічильники (Завдання 3)."""

    messages: Annotated[List[BaseMessage], add_messages]
    step_count: int  # кількість пройдених ітерацій agent-вузла (для max_steps)
    trajectory: List[Dict]  # полегшена траєкторія кроків (дублює TrajectoryLogger, для доступу зі state)
    start_time: float  # time.monotonic() на старті — для перевірки timeout
    step_hashes: List[str]  # хеші "сигнатур кроків" — для LoopDetector


class AssistantResponse(BaseModel):
    """Фінальна структурована відповідь асистента після виконання дій."""

    action_summary: str = Field(description="Короткий звіт про виконані дії (що встановлено/викликано)")
    user_message: str = Field(description="Ввічливе повідомлення користувачеві про результат")
    status: str = Field(description="Статус виконання: 'success', 'partial_success', або 'failed'")
