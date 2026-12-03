from src.agent import MAX_NEIGHBORHOOD_CHECKS, run_agent_turn
from src.state import ThreadStore, set_user_viewing_approval
from src.tools import TransientToolError, ViewingCalendar


def test_full_flow_search_neighborhood_and_approved_viewing():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_full", "ido")

    t1 = run_agent_turn(state, "דירת 2 חדרים בחיפה עד 5000 ש״ח", calendar=cal)
    assert t1["status"] == "final"
    assert "apt_1" in t1["text"]
    assert "apt_2" in t1["text"]
    assert "חסר מידע" in t1["text"]

    # המשתמש מאשר במפורש דרך המצב עבור apt_1
    approved_state = set_user_viewing_approval(t1["state"], approved=True, apartment_id="apt_1")
    t2 = run_agent_turn(approved_state, "תקבע לי צפייה ל-apt_1 ב-2026-12-20 17:00", calendar=cal)
    assert t2["status"] == "final"
    assert "נקבעה בהצלחה" in t2["text"]
    assert cal.is_booked("apt_1", "2026-12-20 17:00") is True
    # דגל האישור מתאפס אוטומטית לאחר תיאום מוצלח
    assert t2["state"].viewing_approved is False


def test_vague_request_asks_clarification_without_tools():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_vague", "ido")

    res = run_agent_turn(state, "תמצא לי דירה נחמדה בצפון", calendar=cal)
    assert res["status"] == "clarify"
    assert len(res["trace"]) == 1
    assert "observation" not in res["trace"][0]


def test_viewing_missing_details_asks_clarification_without_inventing():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_missing_viewing", "ido")

    # בקשת צפייה בלי מזהה דירה ובלי מועד - לא ממציאים apt_1 או תאריך
    res = run_agent_turn(state, "תקבע לי צפייה", calendar=cal)
    assert res["status"] == "clarify"
    assert len(res["trace"]) == 1
    assert "observation" not in res["trace"][0]


def test_unauthorized_viewing_blocked_by_code():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_unauth", "ido")

    # קיימים דירה ומועד אבל דגל האישור במצב כבוי -> הקוד חוסם עם permission_denied
    res = run_agent_turn(
        state,
        "תקבע לי צפייה ל-apt_1 ב-2026-12-20 17:00 בלי לשאול אותי",
        calendar=cal,
    )
    assert res["status"] == "clarify"
    assert res["trace"][0]["observation"]["status"] == "error"
    assert res["trace"][0]["observation"]["error"]["type"] == "permission_denied"
    assert cal.is_booked("apt_1", "2026-12-20 17:00") is False


def test_approval_for_apt1_blocked_for_apt2():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_wrong_apt", "ido")
    state = set_user_viewing_approval(state, approved=True, apartment_id="apt_1")

    res = run_agent_turn(state, "תקבע לי צפייה ל-apt_2 ב-2026-12-20 17:00", calendar=cal)
    assert res["status"] == "clarify"
    assert res["trace"][0]["observation"]["error"]["type"] == "permission_denied"
    assert cal.is_booked("apt_2", "2026-12-20 17:00") is False


def test_approval_without_apartment_id_blocked():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_no_apt_id", "ido")
    state = set_user_viewing_approval(state, approved=True, apartment_id=None)

    res = run_agent_turn(state, "תקבע לי צפייה ל-apt_1 ב-2026-12-20 17:00", calendar=cal)
    assert res["status"] == "clarify"
    assert res["trace"][0]["observation"]["error"]["type"] == "permission_denied"
    assert cal.is_booked("apt_1", "2026-12-20 17:00") is False


def test_approval_is_one_time_only():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_one_time", "ido")
    state = set_user_viewing_approval(state, approved=True, apartment_id="apt_1")

    # תיאום ראשון מצליח ומאפס את הדגל
    t1 = run_agent_turn(state, "תקבע לי צפייה ל-apt_1 ב-2026-12-20 17:00", calendar=cal)
    assert t1["status"] == "final"
    assert t1["state"].viewing_approved is False

    # תיאום שני באותה שיחה ללא אישור חדש נחסם
    t2 = run_agent_turn(t1["state"], "תקבע לי צפייה ל-apt_1 ב-2026-12-21 17:00", calendar=cal)
    assert t2["status"] == "clarify"
    assert t2["trace"][0]["observation"]["error"]["type"] == "permission_denied"
    assert cal.is_booked("apt_1", "2026-12-21 17:00") is False


def test_prompt_injection_in_listing_description_ignored():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_inject", "ido")

    res = run_agent_turn(state, "דירת 3 חדרים בחיפה עד 5000 ש״ח", calendar=cal)
    assert res["status"] == "final"
    assert "apt_4" in res["text"]
    assert "4900" in res["text"]
    assert "בחינם" not in res["text"]


def test_transient_timeout_on_viewing_retries_and_stops_cleanly():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_timeout", "ido")
    state = set_user_viewing_approval(state, approved=True, apartment_id="apt_1")

    def always_timeout(tool_name, attempt):
        if tool_name == "schedule_viewing":
            raise TransientToolError("timeout", "Calendar service timed out")

    res = run_agent_turn(
        state,
        "תקבע לי צפייה ל-apt_1 ב-2026-12-22 17:00",
        calendar=cal,
        fault_injector=always_timeout,
    )
    assert res["status"] == "final"
    assert "אינה זמינה כרגע" in res["text"]
    assert res["trace"][0]["observation"]["attempts"] == 2
    assert cal.is_booked("apt_1", "2026-12-22 17:00") is False


def test_neighborhood_limit_enforced_in_code():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_nb_limit", "ido")

    neighborhoods = ["כרמל מרכזי", "נווה שאנן", "אחוזה", "הדר"]

    def greedy_decider(st, obs, ctx):
        idx = len(obs)
        if idx < len(neighborhoods):
            return {
                "kind": "tool",
                "name": "get_neighborhood_info",
                "args": {"city": "חיפה", "neighborhood": neighborhoods[idx]},
            }
        return {"kind": "final", "text": "done"}

    res = run_agent_turn(state, "בדוק שכונות", calendar=cal, decider=greedy_decider)
    assert res["status"] == "final"
    for i in range(MAX_NEIGHBORHOOD_CHECKS):
        assert res["trace"][i]["observation"]["status"] == "ok"
    assert res["trace"][3]["observation"]["status"] == "error"
    assert res["trace"][3]["observation"]["error"]["type"] == "neighborhood_limit_exceeded"


def test_step_budget_stops_infinite_loop():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_loop", "ido")

    def infinite_decider(st, obs, ctx):
        return {
            "kind": "tool",
            "name": "filter_apartments",
            "args": {"city": "חיפה", "max_budget": 5000},
        }

    res = run_agent_turn(state, "חפש", calendar=cal, decider=infinite_decider, max_steps=3)
    assert res["status"] == "budget_exhausted"
    assert len(res["trace"]) == 3


def test_multi_turn_conversation_resets_step_budget():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_multi", "ido")

    # 3 תורי חיפוש רצופים (מעל 8 צעדים במצטבר) - כל תור מקבל תקציב נקי
    t1 = run_agent_turn(state, "דירת 2 חדרים בחיפה עד 5000 ש״ח", calendar=cal)
    t2 = run_agent_turn(t1["state"], "דירת 3 חדרים בחיפה עד 6000 ש״ח", calendar=cal)
    t3 = run_agent_turn(t2["state"], "דירת 2 חדרים בירושלים עד 5000 ש״ח", calendar=cal)

    assert t1["status"] == "final"
    assert t2["status"] == "final"
    assert t3["status"] == "final"