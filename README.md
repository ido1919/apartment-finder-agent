# סוכן AI לאיתור וסינון דירות להשכרה — אבן דרך 2 (LangGraph)

**מגישים:** עידו אילוז ועידו שדמי  
**קורס:** סוכני AI (תשפ"ז, סמסטר א') — מרצה: מר סאלח אבו שאהין

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ido1919/apartment-finder-agent/blob/main/milestone2_demo.ipynb)

## סקירה
המאגר מממש את סוכן איתור וסינון הדירות בתזמור מלא של **LangGraph (`StateGraph`)** מעל שלושת הכלים המאושרים מאבן דרך 1:
- **גרף מתוזמר (`src/graph.py`):** `AgentGraphState` (`TypedDict`) עם Reducers (`add_messages`, `operator.add`), צמתים מופרדים לפי תפקיד, קשתות מותנות עם מפות ניתוב מפורשות, לולאת מודל–כלים (מודל מדומה כברירת מחדל וחיבור אופציונלי ל־Gemini דרך `GEMINI_API_KEY`), תקציב צעדים (`max_steps`) ו־`recursion_limit` כרשת ביטחון.
- **עצירה, חידוש ו־Checkpointer:** עצירה אמיתית ב־`interrupt()` לבקשת הבהרה (`ask_user`) ולאישור תיאום צפייה (`await_approval`), חידוש ב־`Command(resume=...)` עם `InMemorySaver` ובידוד שיחות באמצעות `thread_id`.
- **שמירת אכיפות אבן דרך 1:** אישור צפייה חד־פעמי המקושר ל־`apartment_id` ונאכף בקוד (`decision is True`), אימות קלט וקיום דירה לפני בקשת אישור, מפתח אידמפוטנטיות (`uuid4`) אחרי `timeout`, מגבלה קשיחה של עד 3 בדיקות שכונה, ושימור העדפות תקציב וחניה ב־`State`.

## מבנה המאגר
- `milestone2_demo.ipynb` — מחברת הרצה והדגמה יחידה ל־Google Colab
- `requirements.txt` — תלויות נעולות (כולל `langgraph` ו־`langchain-core`)
- `pytest.ini` — הגדרת נתיב הריצה לבדיקות
- `src/data.py` — מאגר דירות סינתטי ונתוני שכונות מדומים
- `src/tools.py` — חוזי 3 הכלים, אימות קלט, הרשאות, timeout ואידמפוטנטיות
- `src/state.py` — סכמת מצב, הפרדת שיחות והשוואת הקשר (אבן דרך 1)
- `src/agent.py` — לולאת הסוכן משיעור 4 / אבן דרך 1 (שמור להשוואה)
- `src/graph.py` — גרף ה־LangGraph (אבן דרך 2) והפקת קובצי העקבות
- `tests/` — בדיקות לכלים (`test_tools.py`), למצב (`test_state.py`), למימוש אבן דרך 1 (`test_agent.py`) ולגרף (`test_graph.py`)
- `docs/milestone2.md` — תיעוד אבן דרך 2, תרשים Mermaid והשוואה לשיעור 4
- `docs/progress_report.md` — דוח התקדמות (עמוד אחד), טבלת כלים וטבלת תרומה
- `docs/ai_usage.md` — נספח שימוש בכלי AI
- `docs/traces/` — קובצי העקבות של 4 המסלולים והדגמת ה־`checkpointer`

## הרצה ב־Google Colab (סביבת הבדיקה)
1. לחצו על כפתור **Open in Colab** בראש העמוד.
2. בתפריט העליון בחרו **Runtime → Run all**.
3. המחברת משכפלת את המאגר, מתקינה את `requirements.txt`, מריצה את כל 62 הבדיקות (`pytest -v`), מציגה את תרשים הגרף ומריצה את ארבעת המסלולים והדגמת ה־`checkpointer` עם המודל המדומה ללא מפתח API.

### הפעלה אופציונלית עם מודל Gemini אמיתי ב־Colab
1. בסרגל הצד של Google Colab לחצו על אייקון המפתח (**Secrets**) והוסיפו מפתח בשם `GEMINI_API_KEY`.
2. הפעילו את המתג **Notebook access** והריצו את התא האחרון במחברת.

## התקנה והרצה מקומית (Python 3.10+)
```bash
git clone https://github.com/ido1919/apartment-finder-agent.git
cd apartment-finder-agent
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
python -m src.graph
```

## אבטחה ופרטיות
- אין מפתחות API, סיסמאות או מידע אישי מזהה בקוד, בקבצי העקבות או בהיסטוריית ה־commits.
- כל הנתונים ב־`src/data.py` סינתטיים, והכלים `get_neighborhood_info` ו־`schedule_viewing` מסומנים במפורש כמדומים (`is_mock=True`).
