# Персональний асистент побутових команд — ReAct і Plan-and-Execute агенти

## 1. Опис проєкту

Проєкт реалізує повний цикл побудови автономної LLM-агентної системи для домену
*"персональний асистент побутових команд"* (будильники, таймери, нагадування,
дзвінки) — відповідно до вимог практичного завдання. У проєкті співіснують ДВІ окремі агентні
архітектури поверх одного спільного набору tools і бази знань:

- **ReAct** (`scr/graph_react/`) — класичний цикл `LLM -> tools -> LLM`, де
  модель сама вирішує наступний крок "на льоту". Захисні механізми:
  `max_steps=10`, `timeout=120с`, детекція повторів; JSON-логування траєкторії.
- **Plan-and-Execute** (`scr/graph/`) — `planner -> executor -> replanner`, де
  план складається наперед і адаптується після кожного кроку. Тут також
  реалізовано persistence (`SqliteSaver`) і Human-in-the-Loop для ризикової дії.

П'ять tools дій/довідки (`set_alarm`, `set_timer`, `set_reminder`,
`make_phone_call`, `search_knowledge`) — СПІЛЬНІ для обох агентів, з
Pydantic-схемами валідації і стандартним JSON-контрактом результату (розділ 3).
`make_phone_call` — ризикова дія, для якої HITL реалізовано в
Plan-and-Execute-гілці (розділ 6).

## 2. Архітектура

### 2.1 ReAct-агент (`scr/graph_react/`)

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	agent(agent)
	tools(tools)
	__end__([<p>__end__</p>]):::last
	__start__ --> agent;
	agent -.-> __end__;
	agent -.-> tools;
	tools --> agent;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

- **`agent_node`** (`scr/graph_react/builder.py`) — на кожній ітерації дивиться
  на всю історію повідомлень (`state["messages"]`) і сам вирішує: викликати
  один чи кілька tools, чи — якщо ціль користувача вже ПОВНІСТЮ досягнута —
  викликати `AssistantResponse` (Pydantic-модель, підключена як псевдо-tool
  через `bind_tools` поряд зі справжніми діями) із фінальним structured-підсумком.
- **`tools_node`** — виконує tool call(и) через `ToolNode`; результат (уже
  JSON `{status, data/error}` — розділ 3) повертається назад у `agent_node`.
- **Захисні механізми (`scr/graph_react/safety.py`)**:
  - `max_steps=10` — перевіряється в `agent_node` ДО виклику LLM; при
    перевищенні граф завершується з поясненням, а не падає з помилкою.
  - `timeout_seconds=120` — `time.monotonic()` від старту виконання,
    перевіряється так само до виклику LLM.
  - `LoopDetector` — хешує "сигнатуру кроку" (весь набір tool calls за одну
    ітерацію, а не окремий виклик) і зупиняє граф, якщо остання сигнатура
    повторюється 3 рази поспіль.
- **`TrajectoryLogger`** (`scr/graph_react/logger.py`) — пише кожен крок
  (`agent`/`tools`) у JSON; `run_react_demo.py` зберігає результат у
  `trajectory.json` в корені репозиторію (обов'язковий deliverable).
- **HITL і checkpointer тут НЕ реалізовані** — свідоме архітектурне рішення
  (розділ 6.3): ReAct лишається простим циклом, обидві production-можливості
  зосереджені в Plan-and-Execute, де для `interrupt()` вже є персистентний
  checkpointer.

### 2.2 Plan-and-Execute агент (`scr/graph/`)

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	executor(executor)
	replanner(replanner)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	executor --> replanner;
	planner --> executor;
	replanner -.-> __end__;
	replanner -.-> executor;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

- **`planner`** (`scr/graph/planner.py`) — отримує ціль користувача
  (`state["input"]`) і ОДРАЗУ, ще до початку виконання, генерує повний план
  через `llm.with_structured_output(Plan)`. `Plan` — Pydantic-модель
  (`goal: str`, `steps: List[str]`). Це і є ключова відмінність від ReAct: план
  складається наперед, а не крок за кроком у відповідь на результати tools.
- **`executor`** (`scr/graph/executor.py`) — виконує РІВНО ОДИН крок плану
  (`state["plan"][0]`) за один прохід вузла: РІВНО один LLM-виклик з
  `bind_tools([set_alarm, set_timer, set_reminder, make_phone_call,
  search_knowledge])`, після чого виконуються усі tool call(и), які LLM
  повернула для цього кроку. Перед виконанням `make_phone_call` виконавець
  зупиняє граф через `interrupt()` (розділ 6). Свідомо ОДИН LLM-виклик на крок
  (без внутрішнього мультираунду) — причина пояснена в розділі 11 (ризик
  реплею `interrupt()`).
- **`replanner`** (`scr/graph/replanner.py`) — після кожного виконаного кроку
  приймає structured-рішення `ReplanDecision` (`action: "continue" | "replan" |
  "finish"`, `updated_plan`, `final_response`, `reasoning`) через
  `llm.with_structured_output(ReplanDecision)`. `continue` — продовжити з
  наступним запланованим кроком; `replan` — скласти новий список кроків
  (наприклад, після помилки валідації аргументів tool; якщо LLM не надала
  `updated_plan`, трактується як `finish`); `finish` — сформувати фінальну
  відповідь користувачу і завершити граф (якщо LLM не надала `final_response`,
  використовується запасний текст із `reasoning`). Додатково має захист
  `MAX_ITERATIONS = 10` — примусово завершує граф, якщо кількість
  executor→replanner циклів перевищує ліміт (Plan-and-Execute-специфічний
  аналог `max_steps` з ReAct).
- **`route_after_replan`** — conditional edge: якщо `response` вже встановлено
  або кроків не лишилось → `END`, інакше → назад до `executor`.

Стан графа (`PlanExecuteState`, `scr/graph/state.py`) — `TypedDict` з полями
`input`, `plan` (кроки, що лишились), `past_steps` (повний список
`(крок, результат)`), `response` і `iterations`. Усі поля перезаписуються
ЦІЛКОМ, без reducer'ів — зокрема `past_steps` повертається `executor`-ом як
повний оновлений список, а не через `operator.add`-акумуляцію: це дає
`planner`-у змогу безпечно скинути історію на `[]`, якщо той самий `thread_id`
використовується повторно для нової цілі. Саме цей стан зберігається
checkpointer-ом на кожному "супер-кроці" графа.

## 3. Стандартний контракт результату tools

Усі 5 tools (`scr/tools/Alarm.py`, `Timer.py`, `Reminder.py`, `PhoneCall.py`,
`knowledge.py`) повертають JSON-рядок через спільний хелпер
`scr/tools/result.py`:

```python
ok({"time": "07:30", "label": "Ранок", "message": "Будильник 'Ранок' встановлено на 07:30."})
# -> {"status": "ok", "data": {"time": "07:30", "label": "Ранок", "message": "..."}}

error("Не вдалося встановити будильник: ...")
# -> {"status": "error", "error": "Не вдалося встановити будильник: ..."}
```

Кожен tool сам ловить власні помилки виконання (напр. `search_knowledge` ловить
`FileNotFoundError`/мережеві помилки ChromaDB) і повертає `error(...)` замість
підняття винятку — обидва агенти (ReAct і PnE) отримують передбачувану
структуру, а не довільний людський текст чи впалий tool call. CLI-скрипти
(`run_demo.py`, `run_react_demo.py`, `demo_persistence.py`) використовують
`describe()` з того самого модуля лише для приємного виводу в термінал — сам
агент (LLM, `executor`/`replanner`) завжди бачить і читає сирий JSON.

## 4. Інструкція запуску

```powershell
cd AAD_HW4
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Створити `.env` у корені проєкту (ключ той самий, що і в попередньому ДЗ,
використовується і для чат-моделі, і для embeddings):
```
Gemini_API_Key_AAD_HW1 = <ваш ключ з https://aistudio.google.com/apikey>
```

1. Тести (усі 18, детально — розділ 9): `pytest -v` (або `python scr/test_tools.py`
   для tools окремо, без pytest).
2. Побудова бази знань ChromaDB (одноразово; `--rebuild` — перебудувати з нуля):
   ```
   python scr/rag/ingest.py
   ```
3. **ReAct-агент** (один процес, без persistence/HITL — розділ 2.1):
   ```
   python scr/run_react_demo.py "Постав будильник на 7:30 з міткою Ранок, потім дізнайся яка політика дзвінків вночі"
   ```
   Кожен запуск перезаписує `trajectory.json` в корені репозиторію.
4. **Демонстрація захисних механізмів ReAct** (свідомо занижені ліміти):
   ```
   python scr/react_demo_safety.py
   ```
   Результат — `react_demo_safety_results.json`.
5. **Plan-and-Execute, інтерактивний запуск** (одна сесія, один процес):
   ```
   python scr/run_demo.py "Постав будильник на 7:30 з міткою Ранок, потім дізнайся яка політика дзвінків вночі, а потім зателефонуй +380671112233 щоб привітати з днем народження"
   ```
   Коли граф зупиниться перед дзвінком — ввести `approve` або `reject` у консолі.
6. **Демонстрація persistence/HITL через окремі процеси** (`agent_state.db`):
   ```
   python scr/demo_persistence.py start --thread demo1 --goal "Постав таймер на 5 хвилин, а потім зателефонуй +380671112233"
   # граф зупиняється на interrupt(), процес завершується
   python scr/demo_persistence.py inspect --thread demo1
   # новий процес бачить збережений checkpoint (plan/past_steps/next)
   python scr/demo_persistence.py resume --thread demo1 --decision approve
   # ще один новий процес продовжує РІВНО з місця зупинки і завершує план
   ```
7. **Порівняння ReAct vs Plan-and-Execute** (бонус, розділ 7):
   ```
   python scr/compare_agents.py
   ```
8. **Візуалізація графів** (бонус, розділ 8):
   ```
   python scr/export_graph_diagrams.py
   ```

## 5. База знань (agentic RAG)

`scr/rag/knowledge/` містить 9 markdown-документів доменної області
("персональний асистент побутових команд"):

| Файл | Тема |
|---|---|
| `01_capabilities_overview.md` | Загальний огляд можливостей асистента |
| `02_phone_call_policy.md` | Політика телефонних дзвінків (нічний час, формат номера, підтвердження) |
| `03_privacy_and_safety.md` | Приватність і безпека ризикових дій, механізм HITL |
| `04_alarm_best_practices.md` | Поради щодо будильників |
| `05_timer_tips.md` | Поради щодо таймерів |
| `06_reminder_priority_guide.md` | Довідник пріоритетів нагадувань |
| `07_timezone_handling.md` | Обробка часових поясів |
| `08_troubleshooting_faq.md` | FAQ / тровблшутинг |
| `09_limitations.md` | Обмеження асистента |

`scr/rag/ingest.py` вантажить ці файли, ембедить через
`GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")` і зберігає
у persisted `chroma_db/` (не in-memory). `scr/tools/knowledge.py` реалізує
`search_knowledge` (Pydantic-схема `query: str`, `min_length=3`) — повертає
топ-3 релевантні фрагменти з мітками джерела через `get_retriever()`
(`scr/rag/retriever.py`), обгорнуті у стандартний JSON-контракт (розділ 3).

**Самостійність вибору RAG vs дії — підтверджено на ОБОХ агентах.** Ні
планувальнику/виконавцю в PnE, ні agent-вузлу в ReAct НЕ підказується явно,
який tool використати для якого кроку — вони обирають самі за змістом
запиту. У реальному прогоні на ціль "Дізнайся яка політика дзвінків вночі, а
потім постав будильник на 7:30 і таймер на 10 хвилин" ОБИДВА агенти самостійно
обрали `search_knowledge` для довідкової частини і `set_alarm`/`set_timer` для
дій — без жодного хардкоду відповідності "крок → tool" (докладніше — розділ 7).

## 6. Ризиковий інструмент і HITL flow

**Ризиковий інструмент:** `make_phone_call` (`scr/tools/PhoneCall.py`). Дзвінок
обрано як ризикову дію, бо він впливає на третю особу (витрачає її час),
коштує гроші і — на відміну від будильника/таймера/нагадування — його не
можна "тихо скасувати" після факту.

### 6.1 Механізм (Plan-and-Execute, `scr/graph/executor.py`)

Перед виконанням будь-якого tool call з іменем із множини
`RISKY_TOOLS = {"make_phone_call"}` виконавець будує `ApprovalRequest`
(Pydantic-модель — `tool`, `args`, `step`, `reason`) і викликає:
```python
raw_decision = interrupt(request.model_dump())
decision = ApprovalDecision.model_validate(raw_decision)  # {approved: bool, comment: str}
```
Це зупиняє граф (потрібен checkpointer — без нього `interrupt()` непридатний
до використання). CLI-скрипти (`run_demo.py`, `demo_persistence.py`) виявляють
зупинку через ключ `"__interrupt__"` у результаті `graph.invoke(...)`,
показують людині деталі (tool, аргументи, крок плану, причина ризику) і
резюмують граф через
`graph.invoke(Command(resume={"approved": bool, "comment": str}), config=config)`.
`ApprovalRequest`/`ApprovalDecision` реально валідують і payload, і резюме:
некоректне резюме (напр. не dict) трактується як явна відмова, а не мовчазний
approve.

- **approve-сценарій:** `decision.approved is True` → `tool.invoke(args)`
  виконується як зазвичай, результат потрапляє у `past_steps`, `replanner`
  продовжує/завершує план штатно.
- **reject-сценарій:** `decision.approved is False` → tool НЕ викликається; у
  `past_steps` записується `"ВІДХИЛЕНО ЛЮДИНОЮ: ..."` з причиною (якщо
  вказана); `replanner`, побачивши цей текст, коректно обирає `action="finish"`
  з поясненням користувачу, чому дію не виконано.

Реальний приклад reject-сценарію (`python scr/run_demo.py "Зателефонуй
+380671112233 і повідом що зустріч перенесено"`, відмова з причиною "Запізно,
зателефоную вранці"):
```
[DONE] make_phone_call
  -> ВІДХИЛЕНО ЛЮДИНОЮ: дію 'make_phone_call' з аргументами {...} не виконано. Причина: Запізно, зателефоную вранці

=== Фінальна відповідь ===
Дзвінок на номер +380671112233 було відхилено. Оскільки ви вирішили зателефонувати вранці, я скасував виконання цієї дії.
```

### 6.2 Чому `interrupt()`, а не `interrupt_before=[...]`

Завдання називає механізм `interrupt_before` — компільований параметр
графа, що зупиняє виконання ПЕРЕД усім вузлом. У проєкті реалізовано
**динамічний** `interrupt()` всередині `executor` (лише перед конкретним
risky tool call, а не перед усім вузлом), бо `executor` в одному проході також
може виконати не-ризикові tool calls того самого кроку — `interrupt_before`
на рівні вузла зупиняв би виконання ще до того, як стане відомо, чи цей крок
взагалі містить ризиковий tool call. Функціонально результат ідентичний
(зупинка графа перед ризиковою дією, збереження стану, approve/reject через
`Command(resume=...)`) — це свідомий, задокументований вибір, а не недогляд.

### 6.3 Чому HITL і checkpointer лише в Plan-and-Execute

`interrupt()` вимагає checkpointer (без нього граф не може "запам'ятати", де
зупинився) — і checkpointer, і HITL мають сенс саме там, де є явний,
довгоживучий план кроків, що може очікувати рішення людини. У ReAct-гілці
обидві можливості свідомо не дубльовані: `make_phone_call`, викликаний через
ReAct, виконується одразу без підтвердження. Якби завдання вимагало HITL
окремо в кожному агенті — довелось би або дублювати checkpointer-логіку в
ReAct, або вбудувати план/persistence в ReAct-цикл, що суперечило б самій ідеї
"класичного ReAct без явного плану".

## 7. Порівняння ReAct vs Plan-and-Execute (бонус)

`scr/compare_agents.py` прогнав 3 цілі зростаючої складності через обидва
агенти (уникаючи `make_phone_call` — див. docstring скрипта: ReAct виконав би
дзвінок одразу без HITL, а PnE зупинився б на `interrupt()` і зламав би
автоматичний прогін без участі людини). Результат — `comparison_results.json`.

| Ціль | ReAct: кроки / tool-виклики / час | Plan-and-Execute: кроки / tool-виклики / час |
|---|---|---|
| проста (1 дія: будильник) | 2 / 1 / 1.76с | 1 / 1 / 2.81с |
| середня (2 дії: таймер + нагадування) | 2 / 2 / 1.86с | 2 / 2 / 4.22с |
| складна (RAG + 2 дії) | 2 / 3 / 3.09с | 3 / 3 / 15.93с |

**Кроки/час.** ReAct послідовно "дешевший" за кількістю LLM-викликів і часом:
він вирішує всі tool calls одного запиту за одну ітерацію (крок = LLM-виклик +
виконання всіх tool calls, які модель повернула одразу) і завершується другою
ітерацією через `AssistantResponse`. Plan-and-Execute платить архітектурні
накладні витрати: окремий `planner`-виклик наперед плюс окремий
`replanner`-виклик ПІСЛЯ КОЖНОГО кроку — на складній цілі це 3 кроки плану ×
(executor + replanner) + 1 planner = 7 LLM-викликів проти 2 в ReAct.

**Якість.** На всіх трьох цілях обидва агенти дали коректні, повні відповіді
й самостійно (без хардкоду) обрали `search_knowledge` для довідкової частини
складної цілі. Якісної переваги жодного з підходів на цих цілях не виявлено —
відмінність суто в кількості кроків/часі, а не в правильності результату.

**Чесне застереження щодо часу.** Вимір складної цілі для Plan-and-Execute
(15.93с) частково спотворений: вільний тариф Gemini API (15 запитів/хв)
вичерпався під час прогону скрипта (кумулятивно з попередніми двома цілями),
і вбудований у `compare_agents.py` retry-with-backoff зачекав кілька секунд
УСЕРЕДИНІ цього виміру. Це не чисто архітектурна різниця, а накладення
rate-limit вільного тарифу — зазначено прямо в docstring скрипта.

**Висновок.** ReAct доцільніший для простих/середніх запитів, де ціна помилки
низька — менше LLM-викликів, швидше, простіше. Plan-and-Execute виправдовує
накладні витрати там, де потрібна явна керованість (persistence, HITL,
можливість інспектувати/скоригувати план до чи під час виконання) — саме тому
production-можливості (checkpointer, HITL) реалізовано саме тут.

## 8. Візуалізація графів (бонус)

`scr/export_graph_diagrams.py` експортує обидва графи через
`graph.get_graph().draw_mermaid()` (чистий текст, без graphviz/mermaid-cli) у
`docs/graph_react.mmd` та `docs/graph_plan_execute.mmd` — той самий mermaid-код,
що відображений у розділах 2.1 і 2.2 вище (рендериться нативно і в GitHub
Markdown, і в `.mmd`-файлах через сумісні переглядачі).

## 9. Тести (pytest)

18 тестів у 3 файлах:

| Файл | Тестів | Що перевіряє |
|---|---|---|
| `scr/test_tools.py` | 5 | Успішний виклик + Pydantic-валідація (field_validator) для кожного з 5 tools; JSON-контракт `{status, data}` |
| `scr/test_react.py` | 7 | `LoopDetector` (2), `is_timed_out`, `TrajectoryLogger.save()`, `max_steps`/`timeout` без LLM-виклику (детерміновано), повний ReAct-цикл (реальний LLM) |
| `scr/test_graph_pe.py` | 6 | `route_after_replan` (3, чиста функція), `MAX_ITERATIONS`-захист replanner-а без LLM, fallback `planner_node` при збої LLM (через `monkeypatch`), повний PnE-цикл з `MemorySaver` (реальний LLM) |

```
pytest -v
# ...
# 18 passed
```

14 з 18 тестів повністю детерміновані (захисні механізми, чисті функції,
`monkeypatch`) і не залежать від мережі/API-ключа. Лише 2 тести роблять
реальний виклик LLM (`test_react_basic_cycle`, `test_plan_execute_basic_cycle`)
і акуратно `pytest.skip(...)`, якщо в середовищі немає
`Gemini_API_Key_AAD_HW1` — так повний прогін `pytest -v` не падає навіть без
ключа.

## 10. Аналіз результатів

**Чи коректний план складав planner (PnE)?** Так, для всіх протестованих
цілей (прості одноетапні та складні 3-крокові з довідкою+дією+ризиковою дією)
`planner` генерував логічно впорядковані, атомарні кроки, кожен з яких
відповідав рівно одному tool call.

**Чи правильно обирали RAG vs дію обидва агенти?** У жодному з прогонів (ані
ReAct, ані PnE) `search_knowledge` не був викликаний замість дії чи навпаки —
крок/запит "дізнайся політику дзвінків вночі" завжди резолвився у
`search_knowledge`, дії — у відповідний action tool. Вибір повністю
самостійний в обох агентів (розділ 5).

**Чи демонструє replanner справжнє replanning (а не просто ReAct-повтор)?**
Так, і це ключова архітектурна відмінність PnE від ReAct: коли `make_phone_call`
відхилено людиною, `past_steps` містить рядок `"ВІДХИЛЕНО ЛЮДИНОЮ: ..."`, і
replanner (а не executor) вирішує, що робити далі — у спостережених прогонах
він коректно обирав `action="finish"` з поясненням, а не намагався повторити
відхилений виклик.

**Найцікавіша знахідка під час розробки PnE.** Спершу `executor` пріоритетно
брав `response.content` останнього LLM-виклику як результат кроку (навіть якщо
в цьому ж кроці вже відбувся успішний виклик tool) — для Gemini з `bind_tools`
це фінальне повідомлення іноді повертається не рядком, а списком
content-блоків, через що у `past_steps` потрапляв "сирий" repr списку замість
чистого тексту. Виправлено: пріоритет завжди на фактичному результаті
виклику(ів) tool (`tool_results`), а `response.content` — лише запасний
варіант.

**Знахідки повторного код-рев'ю PnE (після першої робочої версії).** Окремий
прохід із фокусом саме на пошук логічних помилок і мертвого коду виявив і
виправив: (1) `past_steps` з reducer'ом `operator.add` не давав `planner`-у
скинути історію при повторному використанні того самого `thread_id` для нової
цілі — прибрано reducer; (2) `Plan.steps` без `min_length=1` дозволяв
порожній план і падіння `executor`-а на `plan[0]` — додано обмеження +
резервний однокроковий план; (3) відсутність ліміту на цикл
`executor↔replanner` — додано `MAX_ITERATIONS=10`; (4) `ReplanDecision`
дозволяла `action="finish"` без `final_response` і `action="replan"` без
`updated_plan` — додано запасні тексти; (5) `ApprovalRequest`/`ApprovalDecision`
існували лише "для документації" — тепер використовуються по-справжньому для
валідації; (6) `_format_past_steps` була продубльована в `executor.py` і
`replanner.py` — винесено в спільний `graph/utils.py`; (7) внутрішній
мультираунд LLM↔tool в `executor` спрощено до одного LLM-виклику на крок
(розділ 11).

**Persistence.** Продемонстровано на трьох повністю окремих процесах (різні
PID): `start` доходить до `interrupt()` перед дзвінком і завершується;
`inspect` (новий процес) бачить точний checkpoint (`plan`, `past_steps`,
`next=('executor',)`); `resume` (ще один новий процес) продовжує рівно з місця
зупинки й завершує план. Незалежність сесій підтверджено: `demo2` з іншим
`thread_id` в тому самому файлі `agent_state.db` виконався і завершився без
жодного впливу на стан `demo1`.

**ReAct — захисні механізми (`react_demo_safety_results.json`).** Усі 3
механізми перевірено реальним прогоном: `max_steps=1` зупинив агента після 1
ітерації з поясненням (замість спроби виконати обидва tool calls з
багатокрокового запиту); `timeout_seconds=0.001` (зі `start_time` у минулому)
зупинив виконання ще ДО першого звернення до LLM; `LoopDetector(max_repeats=3)`
коректно позначив `is_looping=True` рівно на 3-му ідентичному повторі
`set_timer(duration_seconds=900, label="Кава")`, а не раніше.

## 11. Обмеження

- Усі 5 tools — mock-реалізації (без реальної інтеграції з ОС/телефонією/
  ChromaDB, окрім самої векторної бази).
- `search_knowledge` обмежений вмістом 9 документів локальної бази знань — не
  замінює загальний пошук.
- Список ризикових tools наразі — лише `make_phone_call`; додавання нових
  вимагає оновлення `RISKY_TOOLS` у `graph/executor.py`.
- При резюмі `interrupt()` вузол `executor` виконується від початку
  (стандартна поведінка LangGraph interrupt: кешується лише саме значення
  `interrupt()`, а не код/LLM-виклик до нього) — це означає повторний виклик
  LLM для кроку ДО точки зупинки. Executor свідомо обмежено одним LLM-викликом
  на крок (без внутрішнього мультираунду), щоб звести цей ризик до мінімуму,
  але за відсутності гарантованого детермінізму LLM теоретично можливе, що
  повторний LLM-виклик після resume згенерує tool call з ІНШИМИ аргументами,
  ніж ті, що бачила людина при підтвердженні.
- Цикл `executor↔replanner` обмежений `MAX_ITERATIONS=10`
  (`graph/replanner.py`) — захист від нескінченного replanning-у.
- **ReAct не має HITL і checkpointer** (розділ 6.3) — `make_phone_call` через
  ReAct виконується без підтвердження людини; стан ReAct-сесії не
  зберігається між процесами.
- Ембеддинги: модель `models/gemini-embedding-001` обрана явним викликом
  `client.models.list()` для конкретного API-ключа —
  `models/text-embedding-004`/`embedding-001` для цього ключа повертали
  `404 NOT_FOUND`.
- **Вільний тариф Gemini API** (15 запитів/хв) реально обмежує послідовні
  прогони кількох агентів поспіль (спостережено при розробці
  `compare_agents.py` — розділ 7); `compare_agents.py` має вбудований
  retry-with-backoff на `429 RESOURCE_EXHAUSTED`, інші скрипти — ні.

## 12. Відповідність критеріям оцінювання

| # | Критерій завдання | Де реалізовано |
|---|---|---|
| 1 | Код структурований, коментарі українською | усі `scr/**/*.py` |
| 2 | ≥3 tools, Pydantic v2, `field_validator`, JSON `{status, data/error}` | `scr/tools/*.py`, `scr/tools/result.py` |
| 3 | ReAct-агент, max_steps/timeout/детекція повторів, JSON-лог | `scr/graph_react/*`, `trajectory.json` |
| 4 | Plan-and-Execute, planner→executor→replanner | `scr/graph/*` |
| 5 | `with_structured_output` (`Plan`, `ReplanDecision`) | `scr/graph/planner.py`, `scr/graph/replanner.py` |
| 6 | Checkpointer `SqliteSaver`, збереження/відновлення, `get_state()` | `scr/demo_persistence.py` |
| 7 | Agentic RAG, ChromaDB, ≥8 документів | `scr/rag/*` (9 документів) |
| 8 | HITL, approve/reject | `scr/graph/executor.py` (розділ 6) |
| 9 | pytest, ≥5 тестів схем + tools + ReAct-цикл | `scr/test_tools.py`, `scr/test_react.py`, `scr/test_graph_pe.py` (18 тестів) |
| 10 | JSON-лог траєкторії | `trajectory.json` |
| 11 | README з описом та інструкцією | цей файл |
| Бонус | ReAct vs PnE порівняння | `scr/compare_agents.py`, розділ 7 |
| Бонус | Візуалізація графа | `scr/export_graph_diagrams.py`, розділи 2, 8 |

## 13. Структура файлів

```
scr/
  llm.py                       # фабрики ChatGoogleGenerativeAI / GoogleGenerativeAIEmbeddings
  graph_react/                 # ReAct-агент
    state.py                     # AgentState, AssistantResponse
    safety.py                    # LoopDetector, is_timed_out
    logger.py                    # TrajectoryLogger -> trajectory.json
    builder.py                   # build_react_graph(): agent <-> tools
  graph/                       # Plan-and-Execute агент
    state.py                     # PlanExecuteState, Plan, ReplanDecision, ApprovalRequest/Decision
    utils.py                     # спільний format_past_steps (executor + replanner)
    planner.py                   # вузол planner
    executor.py                  # вузол executor (tools + HITL interrupt)
    replanner.py                 # вузол replanner + route_after_replan + MAX_ITERATIONS
    builder.py                   # build_plan_execute_graph(): planner -> executor -> replanner
  tools/
    Alarm.py, Timer.py, Reminder.py, PhoneCall.py   # дії, СПІЛЬНІ для обох агентів
    knowledge.py                                     # search_knowledge (RAG tool)
    result.py                                        # ok()/error()/describe() — JSON-контракт tools
  rag/
    knowledge/*.md              # 9 документів бази знань
    ingest.py                     # побудова ChromaDB
    retriever.py                   # завантаження persisted ChromaDB
  run_react_demo.py             # CLI ReAct (один процес) -> trajectory.json
  react_demo_safety.py          # демонстрація захисних механізмів ReAct -> react_demo_safety_results.json
  run_demo.py                   # CLI Plan-and-Execute (один процес)
  demo_persistence.py           # демонстрація persistence/HITL PnE через окремі процеси
  compare_agents.py             # бонус: ReAct vs PnE -> comparison_results.json
  export_graph_diagrams.py      # бонус: mermaid-діаграми -> docs/*.mmd
  test_tools.py                 # 5 тестів: tools
  test_react.py                 # 7 тестів: ReAct
  test_graph_pe.py              # 6 тестів: Plan-and-Execute
docs/
  graph_react.mmd              # mermaid-діаграма ReAct-графа
  graph_plan_execute.mmd        # mermaid-діаграма Plan-and-Execute-графа
requirements.txt
trajectory.json                 # JSON-лог траєкторії ReAct (генерується run_react_demo.py)
comparison_results.json         # результати compare_agents.py
react_demo_safety_results.json  # результати react_demo_safety.py
agent_state.db    # SQLite-файл SqliteSaver PnE (генерується demo-скриптами, у .gitignore немає — навмисно видалений з робочої директорії)
chroma_db/        # persisted ChromaDB (генерується scr/rag/ingest.py, у .gitignore)
```
