# סוכן AI לאיתור וסינון דירות להשכרה — אבן דרך 1

**מגישים:** עידו אילוז ועידו שדמי  
**קורס:** סוכני AI (תשפ"ז, סמסטר א)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ido1919/apartment-finder-agent/blob/main/milestone1_demo.ipynb)

## סקירה
המערכת מממשת את יסודות סוכן חיפוש הדירות מתוך הצעת הפרויקט המאושרת:
- **שלושה כלים עם חוזה מפורש (`src/tools.py`):** `filter_apartments`, `get_neighborhood_info` (Mock) ו־`schedule_viewing` (Mock, דורש אישור משתמש מפורש הנאכף בקוד).
- **מצב וזיכרון (`src/state.py`):** סכמת מצב מפורשת (`AgentState`), הפרדה בין שיחות ומשתמשים (`ThreadStore`), זיכרון מינימלי ללא מידע אישי מזהה (`UserMemoryStore`), והשוואת אסטרטגיות הקשר.
- **לולאת סוכן (`src/agent.py`):** לולאה עם תקציב צעדים מקסימלי (`MAX_STEPS = 8`), הגבלה קשיחה של עד 3 בדיקות שכונה, אכיפת אישור מהמצב, והפקת קובצי עקבות (`docs/traces/`).

## מבנה המאגר
```text
apartment-finder-agent/
├── milestone1_demo.ipynb       # מחברת הרצה והדגמה ב-Google Colab
├── README.md
├── requirements.txt            # תלויות עם גרסאות מדויקות
├── pytest.ini
├── src/
│   ├── data.py                 # מאגר דירות סינתטי ונתוני שכונות מדומים
│   ├── tools.py                # חוזי הכלים, אימות, הרשאות, timeout וניסיונות חוזרים
│   ├── state.py                # סכמת מצב, הפרדת שיחות, זיכרון והשוואת הקשר
│   └── agent.py                # לולאת הסוכן והפקת קובצי העקבות
├── tests/
│   ├── test_tools.py           # בדיקות לכל 3 הכלים (תקין, שגוי, כשל זמני, הרשאות ואידמפוטנטיות)
│   ├── test_state.py           # בדיקות מצב, הפרדת שיחות והשוואת הקשר
│   └── test_agent.py           # בדיקות לולאת הסוכן, מגבלות ואכיפות בקוד
└── docs/
    ├── milestone1.md           # מסמך תיעוד (עד 2 עמודים)
    ├── ai_usage.md             # נספח שימוש ב-AI
    └── traces/
        ├── trace_success.json
        └── trace_transient_failure.json