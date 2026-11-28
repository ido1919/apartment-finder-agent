import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

MAX_STEPS = 8

SYSTEM_PROMPT = (
    "אתה סוכן לאיתור וסינון דירות להשכרה. "
    "התבסס רק על נתוני הכלים והשיחה, הצף פרטים חסרים ואל תמציא מידע."
)


class Message(BaseModel):
    role: Literal["user", "assistant", "tool"]
    content: str


class SearchConstraints(BaseModel):
    city: Optional[str] = None
    max_budget: Optional[int] = None
    rooms: Optional[int] = None
    requires_parking: Optional[bool] = None


# זיכרון מינימלי בין שיחות (רק 3 שדות מותרים, ללא מידע אישי מזהה)
class UserPreferences(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preferred_city: Optional[str] = None
    max_budget: Optional[int] = None
    preferred_rooms: Optional[int] = None


# סכמת המצב המלאה של שיחה אחת
class AgentState(BaseModel):
    thread_id: str
    user_id: str
    step: int = 0
    messages: list[Message] = Field(default_factory=list)
    constraints: SearchConstraints = Field(default_factory=SearchConstraints)
    last_apartments: list[dict[str, Any]] = Field(default_factory=list)
    viewing_approved: bool = False
    approved_apartment_id: Optional[str] = None
    summary: str = ""


# עדכון מצב מפורש שמחזיר עותק חדש ואוכף תקציב צעדים
def apply_event(
    state: AgentState,
    role: Literal["user", "assistant", "tool"],
    content: str,
    max_steps: int = MAX_STEPS,
) -> AgentState:
    if role == "assistant" and state.step >= max_steps:
        raise RuntimeError("step budget exhausted")
    new_messages = state.messages + [Message(role=role, content=content)]
    new_step = state.step + (1 if role == "assistant" else 0)
    return state.model_copy(update={"messages": new_messages, "step": new_step})


def update_constraints(
    state: AgentState,
    city: Optional[str] = None,
    max_budget: Optional[int] = None,
    rooms: Optional[int] = None,
    requires_parking: Optional[bool] = None,
) -> AgentState:
    updates = {}
    if city is not None:
        updates["city"] = city
    if max_budget is not None:
        updates["max_budget"] = max_budget
    if rooms is not None:
        updates["rooms"] = rooms
    if requires_parking is not None:
        updates["requires_parking"] = requires_parking
    new_constraints = state.constraints.model_copy(update=updates)
    return state.model_copy(update={"constraints": new_constraints})


def record_apartments(state: AgentState, apartments: list[dict[str, Any]]) -> AgentState:
    return state.model_copy(update={"last_apartments": list(apartments)})


# עדכון דגל אישור צפייה - מופעל רק ע"י קוד היישום מקלט ישיר של המשתמש
def set_user_viewing_approval(
    state: AgentState,
    approved: bool,
    apartment_id: Optional[str] = None,
) -> AgentState:
    return state.model_copy(
        update={
            "viewing_approved": bool(approved),
            "approved_apartment_id": apartment_id if approved else None,
        }
    )


# ניהול שיחות נפרדות עם הפרדה לפי thread_id ו-user_id
class ThreadStore:
    def __init__(self):
        self._threads: dict[str, AgentState] = {}

    def create(self, thread_id: str, user_id: str) -> AgentState:
        if thread_id in self._threads:
            raise ValueError(f"thread '{thread_id}' already exists")
        state = AgentState(thread_id=thread_id, user_id=user_id)
        self._threads[thread_id] = state
        return state

    def get(self, thread_id: str, user_id: str) -> AgentState:
        if thread_id not in self._threads:
            raise KeyError(f"thread '{thread_id}' not found")
        state = self._threads[thread_id]
        if state.user_id != user_id:
            raise PermissionError("thread belongs to another user")
        return state

    def save(self, state: AgentState) -> None:
        self.get(state.thread_id, state.user_id)
        self._threads[state.thread_id] = state


# מחסן זיכרון מינימלי בין שיחות, מופרד לפי user_id
class UserMemoryStore:
    def __init__(self):
        self._prefs: dict[str, UserPreferences] = {}

    def save(
        self,
        user_id: str,
        preferred_city: Optional[str] = None,
        max_budget: Optional[int] = None,
        preferred_rooms: Optional[int] = None,
    ) -> UserPreferences:
        current = self._prefs.get(user_id, UserPreferences())
        updated = current.model_copy(
            update={
                "preferred_city": preferred_city if preferred_city is not None else current.preferred_city,
                "max_budget": max_budget if max_budget is not None else current.max_budget,
                "preferred_rooms": preferred_rooms if preferred_rooms is not None else current.preferred_rooms,
            }
        )
        self._prefs[user_id] = updated
        return updated

    def get(self, user_id: str) -> Optional[UserPreferences]:
        return self._prefs.get(user_id)


# בניית הקשר לשליחה למודל והשוואת אסטרטגיות
def approx_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def build_context(
    state: AgentState,
    memory: Optional[UserMemoryStore] = None,
    strategy: str = "full",
    last_n: int = 4,
) -> list[str]:
    ctx = [SYSTEM_PROMPT]

    if strategy == "full":
        chosen = state.messages
    elif strategy == "last_n":
        chosen = state.messages[-last_n:]
    elif strategy == "memory_last_n":
        prefs = memory.get(state.user_id) if memory else None
        if prefs is not None:
            parts = []
            if prefs.preferred_city:
                parts.append(f"עיר={prefs.preferred_city}")
            if prefs.max_budget:
                parts.append(f"תקציב עד {prefs.max_budget}")
            if prefs.preferred_rooms:
                parts.append(f"חדרים={prefs.preferred_rooms}")
            if parts:
                ctx.append("[זיכרון משתמש] " + ", ".join(parts))
        chosen = state.messages[-last_n:]
    else:
        raise ValueError(f"unknown strategy: {strategy}")

    ctx.extend(f"{m.role}: {m.content}" for m in chosen)
    return ctx


def context_stats(ctx: list[str]) -> dict[str, int]:
    full_text = "\n".join(ctx)
    return {
        "messages": len(ctx),
        "chars": len(full_text),
        "approx_tokens": approx_tokens(full_text),
    }


# השוואת הקשר מלא מול מצומצם על אותה שיחה ושאלה
def run_context_comparison() -> list[dict[str, Any]]:
    threads = ThreadStore()
    memory = UserMemoryStore()
    state = threads.create("cmp-1", "ido")
    memory.save("ido", preferred_city="חיפה", max_budget=5000, preferred_rooms=2)

    tool_filter_obs = (
        '{"status": "ok", "data": {"count": 2, "apartments": ['
        '{"id": "apt_1", "city": "חיפה", "neighborhood": "כרמל מרכזי", "price": 4600, "rooms": 2, "parking": true, "missing_fields": []}, '
        '{"id": "apt_2", "city": "חיפה", "neighborhood": "נווה שאנן", "price": 4700, "rooms": 2, "parking": null, "missing_fields": ["parking"]}'
        "]}}"
    )
    tool_nb1_obs = '{"status": "ok", "data": {"city": "חיפה", "neighborhood": "כרמל מרכזי", "noise_level": 5, "public_transport_score": 9}}'
    tool_nb2_obs = '{"status": "ok", "data": {"city": "חיפה", "neighborhood": "נווה שאנן", "noise_level": 4, "public_transport_score": 8}}'

    conversation = [
        ("user", "היי, אני מחפש דירת 2 חדרים בחיפה עד 5000 ש״ח, וחשוב לי מאוד שתהיה חניה."),
        ("tool", tool_filter_obs),
        ("assistant", "מצאתי שתי דירות מתאימות בתקציב: apt_1 בכרמל מרכזי (4600 ש״ח, עם חניה) ו-apt_2 בנווה שאנן (4700 ש״ח, חסר מידע על חניה)."),
        ("user", "איך השכונה של apt_1 מבחינת רעש ותחבורה?"),
        ("tool", tool_nb1_obs),
        ("assistant", "בכרמל מרכזי ציון הרעש הוא 5/10 ותחבורה ציבורית 9/10."),
        ("user", "ומה לגבי השכונה של apt_2?"),
        ("tool", tool_nb2_obs),
        ("assistant", "בנווה שאנן ציון הרעש הוא 4/10 (שקט יותר) ותחבורה ציבורית 8/10."),
        ("user", "אז איזו דירה משתי הדירות עומדת בוודאות בכל הדרישות שביקשתי בהתחלה (תקציב, חדרים וחניה)?"),
    ]

    for role, content in conversation:
        state = apply_event(state, role, content, max_steps=10)

    # עובדות שצריכות להישמר בהקשר כדי לענות נכון על השאלה האחרונה
    required_facts = {
        "עיר (חיפה)": "חיפה",
        "תקציב (5000)": "5000",
        "דרישת חניה ופרטיה (apt_1 עם חניה)": "parking\": true",
    }

    rows = []
    for label, strategy in [
        ("היסטוריה מלאה (full)", "full"),
        ("הקשר מצומצם (last_n=4)", "last_n"),
        ("זיכרון מינימלי + 4 אחרונות", "memory_last_n"),
    ]:
        ctx = build_context(state, memory=memory, strategy=strategy, last_n=4)
        stats = context_stats(ctx)
        joined = "\n".join(ctx)
        missing = [name for name, token in required_facts.items() if token not in joined]
        answer_accurate = len(missing) == 0
        rows.append(
            {
                "strategy": label,
                "messages": stats["messages"],
                "chars": stats["chars"],
                "approx_tokens": stats["approx_tokens"],
                "answer_accurate": answer_accurate,
                "lost_info": "אין איבוד מידע" if not missing else ", ".join(missing),
            }
        )
    return rows