import pytest
from pydantic import ValidationError

from src.state import (
    MAX_STEPS,
    ThreadStore,
    UserMemoryStore,
    UserPreferences,
    apply_event,
    build_context,
    record_apartments,
    run_context_comparison,
    set_user_viewing_approval,
    update_constraints,
)


def test_apply_event_returns_new_state_and_counts_steps():
    store = ThreadStore()
    s0 = store.create("t1", "user_a")
    s1 = apply_event(s0, "user", "מחפש דירה בחיפה")
    s2 = apply_event(s1, "assistant", "בודק דירות")

    # מוודא שהמצב המקורי לא השתנה במקום
    assert len(s0.messages) == 0
    assert len(s1.messages) == 1
    assert s1.step == 0
    assert len(s2.messages) == 2
    assert s2.step == 1


def test_step_budget_enforced():
    store = ThreadStore()
    state = store.create("t_budget", "user_a")
    for i in range(MAX_STEPS):
        state = apply_event(state, "assistant", f"step {i + 1}")

    with pytest.raises(RuntimeError, match="step budget exhausted"):
        apply_event(state, "assistant", "step over budget")


# הוכחה בבדיקה ששתי שיחות נפרדות לא מתערבבות
def test_two_conversations_do_not_mix():
    store = ThreadStore()

    s1 = store.create("conv_haifa", "ido_1")
    s2 = store.create("conv_tlv", "ido_2")

    s1 = apply_event(s1, "user", "דירה בחיפה עד 5000")
    s1 = update_constraints(s1, city="חיפה", max_budget=5000, rooms=2)
    s1 = record_apartments(s1, [{"id": "apt_1", "city": "חיפה"}])
    s1 = set_user_viewing_approval(s1, approved=True, apartment_id="apt_1")
    store.save(s1)

    s2 = apply_event(s2, "user", "דירה בתל אביב עד 8000")
    s2 = update_constraints(s2, city="תל אביב", max_budget=8000, rooms=3)
    s2 = record_apartments(s2, [{"id": "apt_8", "city": "תל אביב"}])
    store.save(s2)

    loaded_1 = store.get("conv_haifa", "ido_1")
    loaded_2 = store.get("conv_tlv", "ido_2")

    assert loaded_1.constraints.city == "חיפה"
    assert loaded_2.constraints.city == "תל אביב"
    assert loaded_1.viewing_approved is True
    assert loaded_2.viewing_approved is False
    assert loaded_1.last_apartments[0]["id"] == "apt_1"
    assert loaded_2.last_apartments[0]["id"] == "apt_8"
    assert "תל אביב" not in loaded_1.messages[0].content
    assert "חיפה" not in loaded_2.messages[0].content


def test_thread_store_blocks_cross_user_access():
    store = ThreadStore()
    s1 = store.create("private_thread", "ido_1")
    store.save(s1)

    with pytest.raises(PermissionError):
        store.get("private_thread", "ido_2")


def test_user_memory_isolation_and_no_pii():
    memory = UserMemoryStore()
    memory.save("user_a", preferred_city="חיפה", max_budget=5000, preferred_rooms=2)
    memory.save("user_b", preferred_city="ירושלים", max_budget=6500, preferred_rooms=3)

    assert memory.get("user_a").preferred_city == "חיפה"
    assert memory.get("user_b").preferred_city == "ירושלים"
    assert memory.get("user_c") is None

    # מוודא שלא ניתן לשמור שדות אישיים שלא הוגדרו בסכמה
    with pytest.raises(ValidationError):
        UserPreferences(preferred_city="חיפה", phone="050-1234567")


def test_context_comparison_full_vs_reduced():
    rows = run_context_comparison()
    assert len(rows) == 3

    full_row, reduced_row, memory_row = rows
    # הקשר מצומצם קטן יותר מההיסטוריה המלאה
    assert reduced_row["chars"] < full_row["chars"]
    assert reduced_row["messages"] < full_row["messages"]

    # בהיסטוריה המלאה כל העובדות קיימות, בהקשר המצומצם אובדים אילוצים מההתחלה
    assert full_row["answer_accurate"] is True
    assert reduced_row["answer_accurate"] is False
    assert "תקציב" in reduced_row["lost_info"]

    # בזיכרון מינימלי + 4 אחרונות נשמרים עיר ותקציב אבל אובד תנאי החניה שלא נשמר בזיכרון
    assert memory_row["chars"] < full_row["chars"]
    assert "תקציב" not in memory_row["lost_info"]
    assert "חניה" in memory_row["lost_info"]