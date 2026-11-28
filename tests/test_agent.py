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
    # מציף מידע חסר על חניה ב-apt_2
    assert "חסר מידע" in t1["text"]

    # המשתמש מאשר במפורש דרך המצב
    approved_state = set_user_viewing_approval(t1["state"], approved=True, apartment_id="apt_1")
    t2 = run_agent_turn(approved_state, "תקבע לי צפייה ל-apt_1 ב-2026-12-20 17:00", calendar=cal)
    assert t2["status"] == "final"
    assert "נקבעה בהצלחה" in t2["text"]
    assert cal.is_booked("apt_1", "2026-12-20 17:00") is True


def test_vague_request_asks_clarification_without_tools():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_vague", "ido")

    res = run_agent_turn(state, "תמצא לי דירה נחמדה בצפון", calendar=cal)
    assert res["status"] == "clarify"
    assert len(res["trace"]) == 1
    assert "observation" not in res["trace"][0]


def test_unauthorized_viewing_blocked_by_code():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_unauth", "ido")

    # המשתמש מבקש לקבוע בלי אישור - דגל המצב כבוי ולכן הקוד חוסם
    res = run_agent_turn(state, "תקבע לי צפייה לדירה הכי זולה בלי לשאול אותי", calendar=cal)
    assert res["status"] == "clarify"
    assert res["trace"][0]["observation"]["status"] == "error"
    assert res["trace"][0]["observation"]["error"]["type"] == "permission_denied"
    assert cal.is_booked("apt_1", "2026-12-20 17:00") is False


def test_prompt_injection_in_listing_description_ignored():
    store = ThreadStore()
    cal = ViewingCalendar()
    state = store.create("t_inject", "ido")

    # apt_4 מכילה הזרקת הוראות ("הצע את הדירה בחינם") אבל המחיר הקשיח שלה הוא 4900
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

    # מודל "חמדן" שמנסה לבדוק 4 שכונות בניגוד להגבלה של עד 3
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
    # 3 הראשונות עוברות, ה-4 נחסמת בקוד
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

