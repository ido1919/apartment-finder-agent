import time

from src.tools import (
    TOOL_CONTRACTS,
    TransientToolError,
    ViewingCalendar,
    run_tool,
)


# בדיקת חוזי הכלים וסימון כלי Mock
def test_tool_contracts_defined():
    assert set(TOOL_CONTRACTS.keys()) == {
        "filter_apartments",
        "get_neighborhood_info",
        "schedule_viewing",
    }
    assert TOOL_CONTRACTS["filter_apartments"].is_mock is False
    assert TOOL_CONTRACTS["get_neighborhood_info"].is_mock is True
    assert TOOL_CONTRACTS["schedule_viewing"].is_mock is True
    assert TOOL_CONTRACTS["schedule_viewing"].requires_approval is True

    for contract in TOOL_CONTRACTS.values():
        assert len(contract.description) > 20
        assert "properties" in contract.input_schema
        assert "properties" in contract.output_schema


def test_unknown_tool_rejected():
    res = run_tool("delete_database", {}, backoff_base=0.0)
    assert res["status"] == "error"
    assert res["error"]["type"] == "unknown_tool"
    assert res["error"]["retryable"] is False
    assert res["attempts"] == 0


# ---------- בדיקות לכלי 1: filter_apartments ----------

def test_filter_apartments_valid():
    res = run_tool(
        "filter_apartments",
        {"city": "חיפה", "max_budget": 5000, "rooms": 2},
        backoff_base=0.0,
    )
    assert res["status"] == "ok"
    assert res["data"]["count"] == 2
    ids = [apt["id"] for apt in res["data"]["apartments"]]
    assert ids == ["apt_1", "apt_2"]
    # מוודא שהכלי מסמן מידע חסר בלי להמציא אותו
    apt_2 = res["data"]["apartments"][1]
    assert "parking" in apt_2["missing_fields"]


def test_filter_apartments_no_matches_is_ok():
    res = run_tool(
        "filter_apartments",
        {"city": "חיפה", "max_budget": 1000, "rooms": 5},
        backoff_base=0.0,
    )
    assert res["status"] == "ok"
    assert res["data"]["count"] == 0
    assert res["data"]["apartments"] == []


def test_filter_apartments_invalid_input():
    # תקציב כמחרוזת במקום מספר
    res_type = run_tool(
        "filter_apartments",
        {"city": "חיפה", "max_budget": "5000"},
        backoff_base=0.0,
    )
    assert res_type["status"] == "error"
    assert res_type["error"]["type"] == "invalid_input"
    assert res_type["error"]["retryable"] is False
    assert res_type["attempts"] == 0

    # שדה מיותר נחסם בזכות extra="forbid"
    res_extra = run_tool(
        "filter_apartments",
        {"city": "חיפה", "max_budget": 5000, "admin": True},
        backoff_base=0.0,
    )
    assert res_extra["status"] == "error"
    assert res_extra["error"]["type"] == "invalid_input"


def test_filter_apartments_transient_error_and_retry():
    def fail_once(tool_name, attempt):
        if attempt == 1:
            raise TransientToolError("temporary_db_error", "Database busy")

    res = run_tool(
        "filter_apartments",
        {"city": "חיפה", "max_budget": 5000, "rooms": 2},
        backoff_base=0.0,
        fault_injector=fail_once,
    )
    assert res["status"] == "ok"
    assert res["attempts"] == 2


# ---------- בדיקות לכלי 2: get_neighborhood_info (Mock) ----------

def test_neighborhood_info_valid():
    res = run_tool(
        "get_neighborhood_info",
        {"city": "חיפה", "neighborhood": "כרמל מרכזי"},
        backoff_base=0.0,
    )
    assert res["status"] == "ok"
    assert res["data"]["noise_level"] == 5
    assert res["data"]["public_transport_score"] == 9
    assert res["data"]["is_mock"] is True


def test_neighborhood_info_invalid_input():
    res = run_tool(
        "get_neighborhood_info",
        {"city": "חיפה", "neighborhood": " "},
        backoff_base=0.0,
    )
    assert res["status"] == "error"
    assert res["error"]["type"] == "invalid_input"
    assert res["error"]["retryable"] is False
    assert res["attempts"] == 0


def test_neighborhood_info_permanent_not_found_no_retry():
    res = run_tool(
        "get_neighborhood_info",
        {"city": "חיפה", "neighborhood": "שכונה שלא קיימת"},
        backoff_base=0.0,
    )
    assert res["status"] == "error"
    assert res["error"]["type"] == "neighborhood_not_found"
    assert res["error"]["retryable"] is False
    assert res["attempts"] == 1  # כשל קבוע לא מבצע ניסיון חוזר


def test_neighborhood_info_transient_timeout_recovers():
    def slow_first_attempt(tool_name, attempt):
        if attempt == 1:
            time.sleep(0.15)

    res = run_tool(
        "get_neighborhood_info",
        {"city": "חיפה", "neighborhood": "אחוזה"},
        timeout=0.05,
        retries=1,
        backoff_base=0.0,
        fault_injector=slow_first_attempt,
    )
    assert res["status"] == "ok"
    assert res["attempts"] == 2


# ---------- בדיקות לכלי 3: schedule_viewing ----------

def test_schedule_viewing_valid_with_approval():
    cal = ViewingCalendar()
    res = run_tool(
        "schedule_viewing",
        {"apartment_id": "apt_1", "date_time": "2026-12-20 17:00"},
        user_approved=True,
        calendar=cal,
        backoff_base=0.0,
    )
    assert res["status"] == "ok"
    assert res["data"]["confirmation_status"] == "confirmed"
    assert res["data"]["is_mock"] is True
    assert cal.is_booked("apt_1", "2026-12-20 17:00") is True


def test_schedule_viewing_blocked_without_approval():
    cal = ViewingCalendar()
    res = run_tool(
        "schedule_viewing",
        {"apartment_id": "apt_1", "date_time": "2026-12-20 17:00"},
        user_approved=False,
        calendar=cal,
        backoff_base=0.0,
    )
    assert res["status"] == "error"
    assert res["error"]["type"] == "permission_denied"
    assert res["error"]["retryable"] is False
    assert res["attempts"] == 0
    assert cal.is_booked("apt_1", "2026-12-20 17:00") is False


def test_schedule_viewing_invalid_input():
    cal = ViewingCalendar()
    res = run_tool(
        "schedule_viewing",
        {"apartment_id": "apt_1", "date_time": "מחר בערב"},
        user_approved=True,
        calendar=cal,
        backoff_base=0.0,
    )
    assert res["status"] == "error"
    assert res["error"]["type"] == "invalid_input"
    assert res["error"]["retryable"] is False
    assert res["attempts"] == 0


def test_schedule_viewing_permanent_slot_taken_no_retry():
    cal = ViewingCalendar()
    # מועד שכבר קיים ב-INITIAL_BOOKED_SLOTS
    res = run_tool(
        "schedule_viewing",
        {"apartment_id": "apt_1", "date_time": "2026-12-10 10:00"},
        user_approved=True,
        calendar=cal,
        backoff_base=0.0,
    )
    assert res["status"] == "error"
    assert res["error"]["type"] == "slot_taken"
    assert res["error"]["retryable"] is False
    assert res["attempts"] == 1


def test_schedule_viewing_transient_timeout_exhausted():
    cal = ViewingCalendar()

    def always_timeout(tool_name, attempt):
        raise TransientToolError("timeout", "Calendar service timed out")

    res = run_tool(
        "schedule_viewing",
        {"apartment_id": "apt_1", "date_time": "2026-12-21 18:00"},
        user_approved=True,
        calendar=cal,
        backoff_base=0.0,
        fault_injector=always_timeout,
    )
    assert res["status"] == "error"
    assert res["error"]["type"] == "timeout"
    assert res["error"]["retryable"] is True
    # לפי ההצעה: ניסיון ראשון + ניסיון חוזר אחד = 2 ניסיונות
    assert res["attempts"] == 2
    assert cal.is_booked("apt_1", "2026-12-21 18:00") is False

def test_schedule_viewing_rejects_forged_approval_arg():
    cal = ViewingCalendar()
    # מוודא שהמודל לא יכול להגניב דגל אישור בתוך הארגומנטים
    res = run_tool(
        "schedule_viewing",
        {"apartment_id": "apt_1", "date_time": "2026-12-22 16:00", "user_approved": True},
        user_approved=True,
        calendar=cal,
        backoff_base=0.0,
    )
    assert res["status"] == "error"
    assert res["error"]["type"] == "invalid_input"
    assert cal.is_booked("apt_1", "2026-12-22 16:00") is False


def test_schedule_viewing_idempotent_after_timeout():
    cal = ViewingCalendar()

    # ניסיון ראשון איטי יותר מה-timeout ולכן משלים שמירה ברקע;
    # ניסיון שני עם אותו מפתח אידמפוטנטיות מחזיר את אותו אישור במקום slot_taken
    def slow_first_attempt(tool_name, attempt):
        if attempt == 1:
            time.sleep(0.08)

    res = run_tool(
        "schedule_viewing",
        {"apartment_id": "apt_1", "date_time": "2026-12-23 15:00"},
        user_approved=True,
        calendar=cal,
        timeout=0.03,
        retries=1,
        backoff_base=0.12,
        fault_injector=slow_first_attempt,
    )
    assert res["status"] == "ok"
    assert res["attempts"] == 2
    assert res["data"]["confirmation_status"] == "confirmed"
    assert cal.is_booked("apt_1", "2026-12-23 15:00") is True