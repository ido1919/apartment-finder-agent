# סוכן AI לאיתור וסינון דירות להשכרה — אבן דרך 1

**מגישים:** עידו אילוז ועידו שדמי  
**קורס:** סוכני AI (תשפ"ז, סמסטר א')

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ido1919/apartment-finder-agent/blob/main/milestone1_demo.ipynb)

## סקירה
המערכת מממשת את יסודות סוכן חיפוש הדירות מתוך הצעת הפרויקט המאושרת:
- **שלושה כלים עם חוזה מפורש (`src/tools.py`):** `filter_apartments`, `get_neighborhood_info` (Mock) ו־`schedule_viewing` (Mock, דורש אישור משתמש מפורש הנאכף בקוד).
- **מצב וזיכרון (`src/state.py`):** סכמת מצב מפורשת (`AgentState`), הפרדה בין שיחות ומשתמשים (`ThreadStore`), זיכרון מינימלי ללא מידע אישי מזהה (`UserMemoryStore`), והשוואת אסטרטגיות הקשר.
- **לולאת סוכן (`src/agent.py`):** לולאה עם תקציב צעדים מקסימלי (`MAX_STEPS = 8` לתור), הגבלה קשיחה של עד 3 בדיקות שכונה, אכיפת אישור חד־פעמי וספציפי לדירה מהמצב, והפקת קובצי עקבות (`docs/traces/`).

## מבנה המאגר
- `milestone1_demo.ipynb` — מחברת הרצה והדגמה ב־Google Colab
- `requirements.txt` — תלויות עם גרסאות מדויקות
- `pytest.ini` — הגדרת נתיב הריצה לבדיקות
- `src/data.py` — מאגר דירות סינתטי ונתוני שכונות מדומים
- `src/tools.py` — חוזי הכלים, אימות קלט, הרשאות, timeout וניסיונות חוזרים
- `src/state.py` — סכמת מצב, הפרדת שיחות, זיכרון מינימלי והשוואת הקשר
- `src/agent.py` — לולאת הסוכן והפקת קובצי העקבות
- `tests/` — בדיקות לכלים (`test_tools.py`), למצב (`test_state.py`) וללולאה (`test_agent.py`)
- `docs/milestone1.md` — מסמך תיעוד
- `docs/ai_usage.md` — נספח שימוש בכלי AI
- `docs/traces/` — קובצי העקבות (`trace_success.json`, `trace_transient_failure.json`)

## הרצה ב־Google Colab (מומלץ)
1. לחצו על כפתור **Open in Colab** בראש העמוד.
2. בתפריט העליון בחרו **Runtime → Run all**.
3. המחברת מבצעת `git clone`, מתקינה את `requirements.txt`, מריצה את כל בדיקות ה־`pytest` ומדגימה את הסוכן עם המודל המדומה ללא צורך במפתח API.

### הפעלה אופציונלית עם מודל Gemini אמיתי ב־Colab
1. צרו מפתח API ב־Google AI Studio.
2. בסרגל הצד של Google Colab לחצו על אייקון המפתח (**Secrets**) והוסיפו מפתח בשם `GEMINI_API_KEY`.
3. הפעילו את המתג **Notebook access** והריצו את התא האחרון במחברת.

## התקנה והרצה מקומית
```bash
git clone [https://github.com/ido1919/apartment-finder-agent.git](https://github.com/ido1919/apartment-finder-agent.git)
cd apartment-finder-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### הרצת כל הבדיקות בפקודה אחת (ללא מפתח API)
```bash
pytest -v
```

### הפקת קובצי העקבות מחדש
```bash
python -m src.agent
```