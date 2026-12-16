# תיעוד אבן דרך 2 — תזמור סוכן איתור הדירות ב־LangGraph

**מגישים:** עידו אילוז ועידו שדמי  
**קורס:** סוכני AI (תשפ"ז, סמסטר א') — מרצה: מר סאלח אבו שאהין

## 1. מבנה הגרף, State ו־Reducers (`src/graph.py`)
הלוגיקה מאבן דרך 1 הומרה לגרף `StateGraph` מעל שלושת הכלים המאושרים (`filter_apartments`, `get_neighborhood_info`, `schedule_viewing`) עם הפרדה ברורה לצמתים לפי תפקיד:

- **סכמת המצב (`AgentGraphState(TypedDict)`):**
  - שדות צבירה עם Reducers: `messages` (`add_messages`), וכן `user_texts`, `results`, `done_calls`, `trace` (`operator.add`). כל צומת מחזיר עדכון חלקי בלבד (ללא שינוי המצב במקום).
  - שדות ניהול זרימה ושמירת אילוצים: `preferences` (משמר עיר, תקציב, חדרים ודרישת חניה לאורך השיחה), `pending_tool_call`, `approved_apartment_id`, `neighborhood_calls`, `step`, `max_steps` (ברירת מחדל 6), `attempts`, אינדקסי תור (`turn_results_start`, `turn_done_calls_start`, `turn_texts_start`), `question`, `answer`, `event`, `status`.
- **צמתים וקשתות מותנות:**
  - `intake_slots`: מחלץ ומשמר העדפות, מאתחל מונים בתור חדש ומנתב ל־`ask_user` אם חסרים פרטים (`NEEDS_CLARIFICATION`) או ל־`agent_llm` (`READY`).
  - `ask_user`: עוצר באמצעות `interrupt()` (ללא תופעות לוואי לפני העצירה) ומחדש עם `Command(resume=...)`.
  - `agent_llm`: לב לולאת המודל–כלים — מריץ מודל מדומה דטרמיניסטי כברירת מחדל (ללא מפתח API) או `GeminiGraphModel` כשמוגדר `GEMINI_API_KEY`. יוצר מפתח אידמפוטנטיות ייחודי (`uuid4`) לכל בקשת כלי.
  - `execute_tool`: אוכף בסדר קשיח תקציב צעדים (`max_steps`), זיהוי לולאה (`LOOP_DETECTED`), אימות קלט Pydantic וקיום דירה, מגבלת 3 קריאות שכונה, שער אישור לדירה ספציפית (`NEEDS_APPROVAL`), וניסיונות חוזרים גלויים בגרף (`STEP_RETRY`) לפי `TOOL_CONTRACTS[name].max_retries`.
  - `await_approval`: עוצר באמצעות `interrupt()` לפני `schedule_viewing` ומאשר רק עבור `decision is True`. האישור חד־פעמי ומתאפס מיד לאחר הביצוע.
  - `respond`, `stopped_budget`, `failed`, `stopped_loop`: צמתי סיום מבוקרים המחזירים סטטוס והודעה ברורה למשתמש.
- **שתי שכבות הגנה על הלולאה:** `max_steps` כתקציב מדיניות המסתיים ב־`STOPPED_BUDGET`, ו־`recursion_limit=25` ב־`config()` כרשת ביטחון של המסגרת (`GraphRecursionError`).

## 2. תרשים הגרף (Mermaid)
```mermaid
flowchart TD
    START([START]) --> intake_slots

    intake_slots -->|NEEDS_CLARIFICATION| ask_user
    intake_slots -->|READY| agent_llm
    ask_user --> intake_slots

    agent_llm -->|TOOL_CALL| execute_tool
    agent_llm -->|FINAL_ANSWER| respond
    agent_llm -->|BUDGET_EXHAUSTED| stopped_budget

    execute_tool -->|TOOL_DONE| agent_llm
    execute_tool -->|STEP_RETRY| execute_tool
    execute_tool -->|NEEDS_APPROVAL| await_approval
    execute_tool -->|STEP_FAILED| failed
    execute_tool -->|BUDGET_EXHAUSTED| stopped_budget
    execute_tool -->|LOOP_DETECTED| stopped_loop

    await_approval -->|APPROVED| execute_tool
    await_approval -->|REJECTED| agent_llm

    respond --> END([END])
    stopped_budget --> END
    failed --> END
    stopped_loop --> END
```

## 3. ארבעת המסלולים המוכחים, העקבות ושמירת המצב
כל המסלולים נבדקים אוטומטית ב־`tests/test_graph.py` (62/62 בדיקות עוברות בפקודה `pytest -v`) ומתועדים עם פלט `stream(stream_mode="updates")` בתיקיית `docs/traces/`:

| מסלול | תיאור ההרצה | קובץ עקבות | בדיקות מרכזיות ב־`tests/test_graph.py` |
| :--- | :--- | :--- | :--- |
| 1. הצלחה | נתונים קיימים (חיפה, 2 חדרים, עד 5000, חניה) ← סינון, העשרת שכונות, תשובה מבוססת (`DONE`) | `docs/traces/graph_trace_1_success.json` | `test_graph_success_path_and_reducers` |
| 2. מידע חסר | בקשה עמומה ← עצירה אמיתית ב־`interrupt()` (`ask_user`) ← חידוש ב־`Command(resume=...)` ← `DONE` | `docs/traces/graph_trace_2_clarification_resume.json` | `test_graph_clarification_pauses_and_resumes` |
| 3. כשל זמני | `timeout` בניסיון ראשון ← `EXECUTE_TOOL:STEP_RETRY` ← הצלחה (ובבדיקות נפרדות: מיצוי ניסיונות לפי חוזה וכשל קבוע ללא retry) | `docs/traces/graph_trace_3_transient_retry.json` | `test_graph_transient_error_retries_then_succeeds`, `test_graph_retry_limits_match_tool_contracts` |
| 4. מיצוי תקציב | `max_steps=2` עם כשלים חוזרים ← עצירה מבוקרת ב־`STOPPED_BUDGET` (בנוסף לבדיקת `recursion_limit`) | `docs/traces/graph_trace_4_budget_exhausted.json` | `test_graph_budget_exhaustion_stops_cleanly`, `test_graph_recursion_limit_acts_as_safety_net` |
| Checkpointer ו־`thread_id` | שתי שיחות מקבילות ב־`InMemorySaver` (שיחה A נעצרת, B מסתיימת, A מחודשת בלי ערבוב) + שער אישור צפייה (`await_approval`) | `docs/traces/graph_trace_5_checkpointer_threads_and_approval.json` | `test_graph_threads_do_not_share_state`, `test_graph_viewing_requires_approval_and_is_one_time` |

## 4. השוואה למימוש משיעור 4 / אבן דרך 1 (`src/agent.py` מול `src/graph.py`)
בהמרה מלולאת `while` ידנית ב־`src/agent.py` לגרף `StateGraph` ב־`src/graph.py` הועברו כללי הזרימה (הבהרה, הרצת כלי, ניסיון חוזר, אישור אנושי ועצירות חריגות) מהתניות מקוננות בתוך פונקציה אחת אל צמתים נפרדים ומפות ניתוב מפורשות (`AFTER_INTAKE`, `AFTER_AGENT_LLM`, `AFTER_EXECUTE_TOOL`, `AFTER_APPROVAL`).

**מה נעשה פשוט וברור יותר:** עצירה וחידוש אמיתיים באמצע ריצה (`interrupt()` + `Command(resume=...)`), שמירת נקודות ביקורת אוטומטית ובידוד שיחות דרך `InMemorySaver` ו־`thread_id`, תיעוד שקוף של כל מעבר באמצעות `stream(stream_mode="updates")`, ויכולת לאמת את מבנה הגרף ולהפיק ממנו תרשים Mermaid ישירות מהקוד.

**מה הפך מורכב יותר ודרש תשומת לב מיוחדת:** ניהול Reducers בצורה שאינה משכפלת רשימות ודורשת סימון תחילת תור (`turn_results_start`, `turn_done_calls_start`) כדי לאפשר תור שני באותו `thread_id` (למשל הרחבת תקציב); ההקפדה על אפס תופעות לוואי לפני `interrupt()` משום שהצומת מורץ מחדש בעת חידוש; והעברת לוגיקת הניסיונות החוזרים (`retries=0` בקריאה ל־`run_tool`) ומפתח האידמפוטנטיות אל תוך מצב הגרף כך שכל ניסיון חוזר יהיה גלוי בעקבות וייספר בתקציב הצעדים.
