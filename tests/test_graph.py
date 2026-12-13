import pytest
from langchain_core.messages import AIMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from src.graph import (
    AFTER_AGENT_LLM,
    AFTER_APPROVAL,
    AFTER_EXECUTE_TOOL,
    AFTER_INTAKE,
    MAX_NEIGHBORHOOD_CHECKS,
    _parse_user_request,
    config,
    fresh_graph,
    make_execute_tool_node,
    new_input,
    question_of,
)
from src.tools import TOOL_CONTRACTS, TransientToolError, ViewingCalendar


# 1. מסלול הצלחה: נתונים קיימים, צבירת reducers ושימור אילוצי תקציב וחניה
def test_graph_success_path_and_reducers():
    g = fresh_graph()
    out = g.invoke(
        new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000 ש״ח עם חניה"),
        config("t-success"),
    )

    assert out["status"] == "DONE"
    assert out["step"] >= 2
    assert len(out["results"]) == out["step"]
    assert out["preferences"]["city"] == "חיפה"
    assert out["preferences"]["max_budget"] == 5000
    assert out["preferences"]["parking"] is True
    assert out["trace"][0] == "INTAKE_SLOTS:READY"
    assert out["trace"][-1] == "RESPOND:ANSWER_SENT"
    assert "חניה" in out["answer"]


# 2. מסלול מידע חסר: עצירה ב-interrupt וחידוש עם Command(resume=...)
def test_graph_clarification_pauses_and_resumes():
    g = fresh_graph()
    cfg = config("t-clarify")

    paused = g.invoke(new_input("אני מחפש דירה להשכרה"), cfg)
    assert question_of(paused) is not None
    assert "עיר" in question_of(paused)
    assert paused["step"] == 0
    assert g.get_state(cfg).next == ("ask_user",)

    done = g.invoke(Command(resume="בחיפה עד 5000 ש״ח"), cfg)
    assert done["status"] == "DONE"
    assert "ASK_USER:USER_REPLIED" in done["trace"]
    assert done["user_texts"] == ["אני מחפש דירה להשכרה", "בחיפה עד 5000 ש״ח"]
    assert done["preferences"]["city"] == "חיפה"
    assert done["preferences"]["max_budget"] == 5000


# 3א. כשל זמני ב-filter_apartments: ניסיון חוזר אחד (לפי החוזה) ואז הצלחה
def test_graph_transient_error_retries_then_succeeds():
    def fail_once(tool_name, attempt):
        if tool_name == "filter_apartments" and attempt == 1:
            raise TransientToolError("timeout", "temporary network timeout")

    g = fresh_graph(fault_injector=fail_once)
    out = g.invoke(
        new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000", max_steps=8),
        config("t-retry-ok"),
    )

    assert out["status"] == "DONE"
    assert out["trace"].count("EXECUTE_TOOL:STEP_RETRY") == 1


# 3ב. כשל זמני מתמשך ב-filter_apartments: מכבד את max_retries בחוזה ועוצר ב-FAILED
def test_graph_transient_error_bounded_retries_fails_cleanly():
    def always_fail(tool_name, attempt):
        raise TransientToolError("timeout", "service unavailable")

    expected_attempts = TOOL_CONTRACTS["filter_apartments"].max_retries + 1
    g = fresh_graph(fault_injector=always_fail)
    out = g.invoke(
        new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000", max_steps=10),
        config("t-retry-fail"),
    )

    assert out["status"] == "FAILED"
    assert out["step"] == expected_attempts
    assert out["trace"].count("EXECUTE_TOOL:STEP_RETRY") == expected_attempts - 1
    assert out["trace"][-2:] == ["EXECUTE_TOOL:STEP_FAILED", "FAILED"]


# 3ג. בדיקת מגבלת ניסיונות לפי חוזה: schedule_viewing מוגבל ל-2, ו-get_neighborhood_info ל-3
def test_graph_retry_limits_match_tool_contracts():
    def always_timeout(tool_name, attempt):
        if tool_name == "schedule_viewing":
            raise TransientToolError("timeout", "calendar down")

    g_view = fresh_graph(fault_injector=always_timeout)
    cfg = config("t-contract-view")
    g_view.invoke(new_input("תקבע לי צפייה ל-apt_1 ב-2026-12-25 17:00"), cfg)
    out_view = g_view.invoke(Command(resume=True), cfg)

    view_attempts = TOOL_CONTRACTS["schedule_viewing"].max_retries + 1
    assert view_attempts == 2
    assert out_view["status"] == "FAILED"
    assert out_view["step"] == 2
    assert out_view["trace"].count("EXECUTE_TOOL:STEP_RETRY") == 1

    # get_neighborhood_info מותר עד 3 ניסיונות (max_retries=2)
    def nb_fail_twice(tool_name, attempt):
        if tool_name == "get_neighborhood_info" and attempt <= 2:
            raise TransientToolError("timeout", "nb service slow")

    g_nb = fresh_graph(fault_injector=nb_fail_twice)
    out_nb = g_nb.invoke(
        new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000", max_steps=10),
        config("t-contract-nb"),
    )
    assert out_nb["status"] == "DONE"
    assert out_nb["trace"].count("EXECUTE_TOOL:STEP_RETRY") >= 2


# 3ד. כשל קבוע: עוצר מיד ללא ניסיון חוזר
def test_graph_permanent_error_fails_without_retry():
    cal = ViewingCalendar()

    g1 = fresh_graph(calendar=cal)
    cfg1 = config("t-book-1")
    g1.invoke(new_input("תקבע לי צפייה ל-apt_1 ב-2026-12-20 17:00"), cfg1)
    first = g1.invoke(Command(resume=True), cfg1)
    assert first["status"] == "DONE"

    cfg2 = config("t-book-2")
    g1.invoke(new_input("תקבע לי צפייה ל-apt_1 ב-2026-12-20 17:00"), cfg2)
    second = g1.invoke(Command(resume=True), cfg2)

    assert second["status"] == "FAILED"
    assert second["step"] == 1
    assert "EXECUTE_TOOL:STEP_RETRY" not in second["trace"]


# 3ה. כשל בכלי לא-קריטי (get_neighborhood_info) לא מפיל את הריצה ומציג מידע חלקי
def test_graph_neighborhood_failure_does_not_terminate_run():
    def nb_always_fail(tool_name, attempt):
        if tool_name == "get_neighborhood_info":
            raise TransientToolError("timeout", "neighborhood API down")

    g = fresh_graph(fault_injector=nb_always_fail)
    out = g.invoke(
        new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000", max_steps=12),
        config("t-nb-degrade"),
    )

    assert out["status"] == "DONE"
    assert "נתוני שכונה לא זמינים" in out["answer"]
    assert "apt_1" in out["answer"]


# 4א. מיצוי תקציב צעדים: עצירה מבוקרת ב-STOPPED_BUDGET
def test_graph_budget_exhaustion_stops_cleanly():
    def always_fail(tool_name, attempt):
        raise TransientToolError("timeout", "service unavailable")

    g = fresh_graph(fault_injector=always_fail)
    out = g.invoke(
        new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000", max_steps=1),
        config("t-budget"),
    )

    assert out["status"] == "STOPPED_BUDGET"
    assert out["step"] == 1
    assert out["trace"][-2:] == ["EXECUTE_TOOL:BUDGET_EXHAUSTED", "STOPPED_BUDGET"]
    assert "תקציב" in out["answer"]


# 4ב. רשת ביטחון של המסגרת: recursion_limit
def test_graph_recursion_limit_acts_as_safety_net():
    g = fresh_graph()
    try:
        g.invoke(
            new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000"),
            config("t-rec-limit", recursion_limit=3),
        )
        raise AssertionError("expected GraphRecursionError")
    except GraphRecursionError:
        pass


# 5. בידוד שיחות ב-checkpointer: שתי שיחות עם thread_id נפרד לא מתערבבות
def test_graph_threads_do_not_share_state():
    g = fresh_graph()
    cfg_a = config("thread-a")
    cfg_b = config("thread-b")

    g.invoke(new_input("מחפש דירה להשכרה"), cfg_a)
    assert g.get_state(cfg_a).next == ("ask_user",)

    out_b = g.invoke(new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000"), cfg_b)
    assert out_b["status"] == "DONE"
    assert out_b["preferences"]["city"] == "חיפה"

    out_a = g.invoke(Command(resume="בתל אביב עד 8500"), cfg_a)
    assert out_a["status"] == "DONE"
    assert out_a["preferences"]["city"] == "תל אביב"
    assert out_a["preferences"]["max_budget"] == 8500
    assert out_a["user_texts"] == ["מחפש דירה להשכרה", "בתל אביב עד 8500"]
    assert out_b["user_texts"] == ["אני מחפש דירת 2 חדרים בחיפה עד 5000"]


# 5ב. תור שני באותו thread_id: הרחבת תקציב מריצה חיפוש חדש
def test_graph_second_turn_same_thread_expands_budget():
    g = fresh_graph()
    cfg = config("t-multi-turn")

    turn1 = g.invoke(new_input("אני מחפש דירה בחיפה עד 3000"), cfg)
    assert turn1["status"] == "DONE"
    assert "לא נמצאו דירות" in turn1["answer"]

    turn2 = g.invoke(new_input("עד 5000"), cfg)
    assert turn2["status"] == "DONE"
    assert turn2["step"] >= 2
    assert turn2["preferences"]["city"] == "חיפה"
    assert turn2["preferences"]["max_budget"] == 5000
    assert "apt_1" in turn2["answer"]


# 6א. שער אישור אנושי: לא מבצע לפני אישור ומאפס לאחר ביצוע
def test_graph_viewing_requires_approval_and_is_one_time():
    cal = ViewingCalendar()
    g = fresh_graph(calendar=cal)
    cfg = config("t-approve")

    paused = g.invoke(new_input("תקבע לי צפייה ל-apt_1 ב-2026-12-22 18:00"), cfg)
    assert "apt_1" in question_of(paused)
    assert g.get_state(cfg).next == ("await_approval",)
    assert cal.is_booked("apt_1", "2026-12-22 18:00") is False

    done = g.invoke(Command(resume=True), cfg)
    assert done["status"] == "DONE"
    assert done["approved_apartment_id"] is None
    assert cal.is_booked("apt_1", "2026-12-22 18:00") is True


# 6ב. דחיית אישור: כל ערך שאינו True מפורש ("no", "לא", None, False, 1) לא יוצר הזמנה
@pytest.mark.parametrize("rejection_value", [False, "", "no", "לא", 1, "yes"])
def test_graph_viewing_non_true_resume_does_not_book(rejection_value):
    cal = ViewingCalendar()
    g = fresh_graph(calendar=cal)
    cfg = config(f"t-reject-{rejection_value}")

    g.invoke(new_input("תקבע לי צפייה ל-apt_1 ב-2026-12-23 19:00"), cfg)
    done = g.invoke(Command(resume=rejection_value), cfg)

    assert done["status"] == "DONE"
    assert "AWAIT_APPROVAL:REJECTED" in done["trace"]
    assert cal.is_booked("apt_1", "2026-12-23 19:00") is False
    assert "בוטל" in done["answer"]


# 6ג. אימות קלט וקיום דירה לפני בקשת אישור (לא מגיעים ל-await_approval)
@pytest.mark.parametrize(
    "bad_request",
    [
        "תקבע לי צפייה ל-apt_1 ב-2026-13-45 99:99",
        "תקבע לי צפייה ל-apt_99 ב-2026-12-22 17:00",
    ],
)
def test_graph_invalid_viewing_fails_before_approval(bad_request):
    g = fresh_graph()
    cfg = config(f"t-invalid-{hash(bad_request)}")

    out = g.invoke(new_input(bad_request), cfg)
    assert out["status"] == "FAILED"
    assert g.get_state(cfg).next == ()
    assert "AWAIT_APPROVAL" not in " ".join(out["trace"])


# 6ד. אישור לדירה apt_1 אינו מאפשר הזמנה לדירה apt_2
def test_graph_approval_for_apt1_does_not_allow_apt2():
    cal = ViewingCalendar()
    exec_node = make_execute_tool_node(cal)
    state = new_input("תקבע לי צפייה ל-apt_2 ב-2026-12-26 17:00")
    state["approved_apartment_id"] = "apt_1"
    state["pending_tool_call"] = {
        "id": "call_apt2",
        "name": "schedule_viewing",
        "args": {"apartment_id": "apt_2", "date_time": "2026-12-26 17:00"},
        "idempotency_key": "idem-test-apt2",
    }

    upd = exec_node(state)
    assert upd["event"] == "NEEDS_APPROVAL"
    assert cal.is_booked("apt_2", "2026-12-26 17:00") is False


# 6ה. אידמפוטנטיות אמיתית אחרי timeout: שמירה אחת ביומן ואותו מפתח בשני הניסיונות
def test_graph_viewing_idempotent_after_post_commit_timeout():
    cal = ViewingCalendar()
    initial_booked_count = len(cal._booked)
    cfg = config("t-view-idem")

    def timeout_after_commit(tool_name, attempt):
        if tool_name == "schedule_viewing" and attempt == 1:
            pending_key = g.get_state(cfg).values["pending_tool_call"]["idempotency_key"]
            cal.book_idempotent("apt_1", "2026-12-24 16:00", idempotency_key=pending_key)
            raise TransientToolError("timeout", "response lost after commit")

    g = fresh_graph(calendar=cal, fault_injector=timeout_after_commit)
    g.invoke(new_input("תקבע לי צפייה ל-apt_1 ב-2026-12-24 16:00"), cfg)
    done = g.invoke(Command(resume=True), cfg)

    assert done["status"] == "DONE"
    assert done["trace"].count("EXECUTE_TOOL:STEP_RETRY") == 1
    assert done["approved_apartment_id"] is None
    assert len(cal._booked) == initial_booked_count + 1
    assert len(cal._by_key) == 1

    view_results = [r for r in done["results"] if r["tool"] == "schedule_viewing"]
    assert len(view_results) == 2
    assert view_results[0]["idempotency_key"] == view_results[1]["idempotency_key"]


# 7. זיהוי לולאה: אותה קריאה מוצלחת פעמיים נעצרת ב-STOPPED_LOOP
def test_graph_repeated_call_triggers_loop_detection():
    def repeating_model(state):
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"loop_{state['step'] + 1}",
                    "name": "filter_apartments",
                    "args": {"city": "חיפה", "max_budget": 5000},
                }
            ],
        )

    g = fresh_graph(model=repeating_model)
    out = g.invoke(
        new_input("אני מחפש דירה בחיפה עד 5000", max_steps=10),
        config("t-loop"),
    )

    assert out["status"] == "STOPPED_LOOP"
    assert out["step"] == 1
    assert out["trace"][-2:] == ["EXECUTE_TOOL:LOOP_DETECTED", "STOPPED_LOOP"]


# 8. אכיפת מגבלת 3 קריאות שכונה בקוד
def test_graph_neighborhood_cap_enforced():
    def greedy_nb_model(state):
        results = state["results"]
        if not results:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "f1",
                        "name": "filter_apartments",
                        "args": {"city": "חיפה", "max_budget": 6000},
                    }
                ],
            )
        nb_results = [r for r in results if r["tool"] == "get_neighborhood_info"]
        apts = results[0]["observation"]["data"]["apartments"]
        if len(nb_results) < MAX_NEIGHBORHOOD_CHECKS:
            apt = apts[len(nb_results)]
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"nb_{len(nb_results) + 1}",
                        "name": "get_neighborhood_info",
                        "args": {"city": apt["city"], "neighborhood": apt["neighborhood"]},
                    }
                ],
            )
        if len(nb_results) == MAX_NEIGHBORHOOD_CHECKS:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "nb_over_cap",
                        "name": "get_neighborhood_info",
                        "args": {"city": "חיפה", "neighborhood": "שכונה_רביעית"},
                    }
                ],
            )
        return AIMessage(content="סיימתי.")

    g = fresh_graph(model=greedy_nb_model)
    out = g.invoke(
        new_input("אני מחפש דירה בחיפה עד 6000", max_steps=8),
        config("t-nb-cap"),
    )

    assert out["status"] == "DONE"
    assert out["neighborhood_calls"] == MAX_NEIGHBORHOOD_CHECKS
    nb_obs = [r["observation"] for r in out["results"] if r["tool"] == "get_neighborhood_info"]
    assert nb_obs[-1]["status"] == "error"
    assert nb_obs[-1]["error"]["type"] == "neighborhood_limit_exceeded"


# 9. פרסור נקי: תאריך לא נתפס כתקציב, טקסט ריק לא ממציא פרטים, ותקציב לא מזדהם בצפייה
def test_parse_user_request_and_no_budget_pollution():
    empty = _parse_user_request("תמצא לי דירה נחמדה")
    assert all(v is None for v in empty.values())

    viewing = _parse_user_request("תקבע לי צפייה ל-apt_1 ב-2026-12-22 17:00")
    assert viewing["apartment_id"] == "apt_1"
    assert viewing["date_time"] == "2026-12-22 17:00"
    assert viewing["max_budget"] is None

    # חיפוש ואז בקשת צפייה באותו thread לא דורסים את max_budget
    g = fresh_graph()
    cfg = config("t-no-pollution")
    g.invoke(new_input("אני מחפש דירה בחיפה עד 5000"), cfg)
    g.invoke(new_input("תקבע לי צפייה ל-apt_1 ב-2026-12-22 17:00"), cfg)
    done = g.invoke(Command(resume=True), cfg)

    assert done["status"] == "DONE"
    assert done["preferences"]["max_budget"] == 5000


# 10. הרצה נקייה ללא מפתח GEMINI_API_KEY
def test_graph_runs_without_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    g = fresh_graph()
    out = g.invoke(new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000"), config("t-no-key"))
    assert out["status"] == "DONE"


# 11. בדיקת מבנה הגרף, תקינות מפות הניתוב ויצירת תרשים Mermaid
def test_graph_structure_and_mermaid_diagram():
    g = fresh_graph()
    nodes = set(g.get_graph().nodes.keys())

    for path_map in (AFTER_INTAKE, AFTER_AGENT_LLM, AFTER_EXECUTE_TOOL, AFTER_APPROVAL):
        for target in path_map.values():
            assert target in nodes

    mermaid = g.get_graph().draw_mermaid()
    assert "intake_slots" in mermaid
    assert "ask_user" in mermaid
    assert "agent_llm" in mermaid
    assert "execute_tool" in mermaid
    assert "await_approval" in mermaid