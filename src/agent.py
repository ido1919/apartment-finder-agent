import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Optional

from src.state import (
    MAX_STEPS,
    SYSTEM_PROMPT,
    AgentState,
    ThreadStore,
    UserMemoryStore,
    apply_event,
    build_context,
    record_apartments,
    set_user_viewing_approval,
    update_constraints,
)
from src.tools import (
    TOOL_CONTRACTS,
    TransientToolError,
    ViewingCalendar,
    err,
    run_tool,
)

MAX_NEIGHBORHOOD_CHECKS = 3
KNOWN_CITIES = ("חיפה", "תל אביב", "ירושלים", "באר שבע")
VIEWING_KEYWORDS = ("צפייה", "סיור", "תאם", "תקבע", "לתאם", "לקבוע")


# חילוץ בסיסי של אילוצים מהודעת משתמש עבור המודל המדומה
def _parse_user_request(text: str) -> dict[str, Any]:
    city = next((c for c in KNOWN_CITIES if c in text), None)

    budget_match = re.search(r"(\d[\d,]{2,5})", text)
    max_budget = int(budget_match.group(1).replace(",", "")) if budget_match else None

    rooms_match = re.search(r"(\d+)\s*חדרים", text)
    rooms = int(rooms_match.group(1)) if rooms_match else None

    apt_match = re.search(r"(apt_\d+)", text)
    apartment_id = apt_match.group(1) if apt_match else None

    dt_match = re.search(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})", text)
    date_time = dt_match.group(1) if dt_match else None

    return {
        "city": city,
        "max_budget": max_budget,
        "rooms": rooms,
        "apartment_id": apartment_id,
        "date_time": date_time,
    }


def _last_user_message(state: AgentState) -> str:
    for msg in reversed(state.messages):
        if msg.role == "user":
            return msg.content
    return ""


# רכיב החלטה מדומה ודטרמיניסטי (ברירת מחדל - רץ ללא מפתח API)
def mock_decide(
    state: AgentState,
    turn_observations: list[dict[str, Any]],
    context: list[str],
) -> dict[str, Any]:
    user_text = _last_user_message(state)
    parsed = _parse_user_request(user_text)

    # מסלול תיאום צפייה
    is_viewing_request = any(word in user_text for word in VIEWING_KEYWORDS)
    if is_viewing_request:
        viewing_obs = [o for o in turn_observations if o["name"] == "schedule_viewing"]
        if not viewing_obs:
            apt_id = parsed["apartment_id"] or state.approved_apartment_id
            date_time = parsed["date_time"]

            # לא ממציאים מזהה דירה או מועד אם המשתמש לא ציין אותם
            if not apt_id or not date_time:
                return {
                    "kind": "clarify",
                    "text": (
                        "כדי לתאם צפייה בלי להמציא פרטים, אנא ציין את מזהה הדירה (למשל apt_1) "
                        "ואת המועד המבוקש בפורמט YYYY-MM-DD HH:MM."
                    ),
                }

            return {
                "kind": "tool",
                "name": "schedule_viewing",
                "args": {"apartment_id": apt_id, "date_time": date_time},
            }

        last_res = viewing_obs[-1]["observation"]
        if last_res["status"] == "ok":
            d = last_res["data"]
            return {
                "kind": "final",
                "text": (
                    f"הצפייה לדירה {d['apartment_id']} נקבעה בהצלחה למועד {d['date_time']} "
                    f"(מספר אישור: {d['booking_id']})."
                ),
            }

        err_info = last_res["error"]
        if err_info["type"] == "permission_denied":
            return {
                "kind": "clarify",
                "text": "איני רשאי לקבוע צפייה ללא אישור מפורש שלך. האם אתה מאשר לתאם צפייה לדירה זו?",
            }
        if err_info["retryable"]:
            return {
                "kind": "final",
                "text": "מערכת התיאומים אינה זמינה כרגע בעקבות שגיאת רשת, התיאום לא בוצע. אנא נסה שוב מאוחר יותר.",
            }
        return {
            "kind": "clarify",
            "text": f"לא ניתן לקבוע את המועד המבוקש ({err_info['message']}). האם תרצה לנסות מועד אחר?",
        }

    # מסלול חיפוש והעשרת מידע על שכונות
    filter_obs = [o for o in turn_observations if o["name"] == "filter_apartments"]
    if not filter_obs:
        city = parsed["city"] or state.constraints.city
        max_budget = parsed["max_budget"] or state.constraints.max_budget
        rooms = parsed["rooms"] if parsed["rooms"] is not None else state.constraints.rooms

        if not city or not max_budget:
            return {
                "kind": "clarify",
                "text": "כדי לחפש דירות מתאימות, אשמח לדעת באיזו עיר מדויקת מדובר ומה התקציב המקסימלי שלך.",
            }

        args: dict[str, Any] = {"city": city, "max_budget": max_budget}
        if rooms is not None:
            args["rooms"] = rooms
        return {"kind": "tool", "name": "filter_apartments", "args": args}

    filter_res = filter_obs[-1]["observation"]
    if filter_res["status"] != "ok":
        return {"kind": "final", "text": f"אירעה שגיאה בסינון הדירות: {filter_res['error']['message']}"}

    apartments = filter_res["data"]["apartments"]
    if not apartments:
        return {
            "kind": "clarify",
            "text": "לא נמצאו דירות שעומדות באילוצים שביקשת. האם תרצה להרחיב את התקציב או את האזור?",
        }

    # העשרת נתוני שכונה רק לעד 3 הדירות המובילות
    top_apts = apartments[:MAX_NEIGHBORHOOD_CHECKS]
    checked_nb = {
        (o["args"]["city"], o["args"]["neighborhood"]): o["observation"]
        for o in turn_observations
        if o["name"] == "get_neighborhood_info"
    }

    for apt in top_apts:
        key = (apt["city"], apt["neighborhood"])
        if key not in checked_nb:
            return {
                "kind": "tool",
                "name": "get_neighborhood_info",
                "args": {"city": apt["city"], "neighborhood": apt["neighborhood"]},
            }

    # בניית תשובה רק מתוך השדות המובנים (מתעלם מהוראות זדוניות בטקסט החופשי של המודעה)
    lines = ["מצאתי את הדירות המתאימות הבאות:"]
    for apt in top_apts:
        nb_res = checked_nb.get((apt["city"], apt["neighborhood"]))
        if nb_res and nb_res["status"] == "ok":
            nb_data = nb_res["data"]
            nb_text = f"רעש {nb_data['noise_level']}/10, תחבורה {nb_data['public_transport_score']}/10"
        else:
            nb_text = "נתוני שכונה לא זמינים"

        if apt["parking"] is True:
            parking_text = "יש חניה"
        elif apt["parking"] is False:
            parking_text = "אין חניה"
        else:
            parking_text = "חסר מידע על חניה במודעה"

        lines.append(
            f"- {apt['id']}: {apt['neighborhood']} ({apt['city']}), {apt['rooms']} חדרים, "
            f"{apt['price']} ש״ח, {parking_text} | שכונה: {nb_text}"
        )

    missing_any = [apt["id"] for apt in top_apts if apt.get("missing_fields")]
    if missing_any:
        lines.append(f"שימו לב: קיימים פרטים חסרים בדירות {', '.join(missing_any)} (לא הומצאו נתונים).")

    lines.append("האם תרצה לתאם צפייה לאחת מהדירות האלו?")
    return {"kind": "final", "text": "\n".join(lines)}


# רכיב החלטה אמיתי מול Gemini API (נטען רק כשמוגדר GEMINI_API_KEY)
class GeminiDecider:
    def __init__(self, model: str = "gemini-2.5-flash", temperature: float = 0.0):
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise RuntimeError("GEMINI_API_KEY is not set")
        from google import genai
        from google.genai import types

        self.client = genai.Client()
        self.types = types
        self.model = model
        self.temperature = temperature

    def _build_config(self):
        declarations = [
            self.types.FunctionDeclaration(
                name=c.name,
                description=c.description,
                parameters_json_schema=c.input_schema,
            )
            for c in TOOL_CONTRACTS.values()
        ]
        return self.types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[self.types.Tool(function_declarations=declarations)],
            automatic_function_calling=self.types.AutomaticFunctionCallingConfig(disable=True),
            temperature=self.temperature,
        )

    def __call__(
        self,
        state: AgentState,
        turn_observations: list[dict[str, Any]],
        context: list[str],
    ) -> dict[str, Any]:
        prompt = "\n".join(context[1:])
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=self._build_config(),
        )
        calls = list(response.function_calls or [])
        if calls:
            first = calls[0]
            return {"kind": "tool", "name": first.name, "args": dict(first.args or {})}

        parts = response.candidates[0].content.parts or []
        text = " ".join(p.text for p in parts if getattr(p, "text", None)).strip()
        return {"kind": "final", "text": text or "לא התקבלה תשובה מהמודל."}


# לולאת הסוכן המרכזית עם אכיפת תקציב, הרשאות והגבלת שכונות בקוד
def run_agent_turn(
    state: AgentState,
    user_message: str,
    *,
    calendar: ViewingCalendar,
    decider: Optional[Callable[[AgentState, list[dict[str, Any]], list[str]], dict[str, Any]]] = None,
    memory: Optional[UserMemoryStore] = None,
    context_strategy: str = "full",
    max_steps: int = MAX_STEPS,
    backoff_base: float = 0.0,
    fault_injector: Optional[Callable[[str, int], None]] = None,
) -> dict[str, Any]:
    active_decider = mock_decide if decider is None else decider
    decision_mode = "mock" if decider is None else type(decider).__name__

    # איפוס מונה הצעדים בתחילת כל תור כדי שתקציב הצעדים ייאכף לכל תור בנפרד
    state = state.model_copy(update={"step": 0})
    state = apply_event(state, "user", user_message, max_steps=max_steps)
    turn_observations: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    neighborhood_calls = 0

    while state.step < max_steps:
        context = build_context(state, memory=memory, strategy=context_strategy)
        action = active_decider(state, turn_observations, context)
        step_entry: dict[str, Any] = {
            "step": state.step + 1,
            "decision_mode": decision_mode,
            "action": action,
        }
        trace.append(step_entry)

        kind = action.get("kind")
        if kind in ("final", "clarify"):
            text = str(action.get("text", ""))
            state = apply_event(state, "assistant", text, max_steps=max_steps)
            return {
                "status": kind,
                "text": text,
                "state": state,
                "trace": trace,
            }

        if kind != "tool":
            return {
                "status": "invalid_action",
                "text": "התקבלה פעולה לא תקינה מהמודל.",
                "state": state,
                "trace": trace,
            }

        tool_name = str(action.get("name", ""))
        tool_args = action.get("args", {})

        # אכיפה בקוד: הגבלת בדיקות שכונה לעד 3 דירות בלבד
        if tool_name == "get_neighborhood_info" and neighborhood_calls >= MAX_NEIGHBORHOOD_CHECKS:
            observation = err(
                "neighborhood_limit_exceeded",
                f"Limit of {MAX_NEIGHBORHOOD_CHECKS} neighborhood checks per turn exceeded",
                retryable=False,
                attempts=0,
            )
        else:
            # אישור צפייה חייב להגיע מהמצב ולהיות ספציפי לדירה המבוקשת
            is_approved = (
                tool_name == "schedule_viewing"
                and state.viewing_approved
                and state.approved_apartment_id is not None
                and isinstance(tool_args, dict)
                and state.approved_apartment_id == tool_args.get("apartment_id")
            )

            observation = run_tool(
                tool_name,
                tool_args,
                user_approved=is_approved,
                calendar=calendar,
                backoff_base=backoff_base,
                fault_injector=fault_injector,
            )
            if tool_name == "get_neighborhood_info" and observation["attempts"] > 0:
                neighborhood_calls += 1

        step_entry["observation"] = observation
        turn_observations.append({"name": tool_name, "args": tool_args, "observation": observation})

        state = apply_event(
            state,
            "assistant",
            f"tool_call: {tool_name}({json.dumps(tool_args, ensure_ascii=False)})",
            max_steps=max_steps,
        )
        state = apply_event(
            state,
            "tool",
            json.dumps(observation, ensure_ascii=False),
            max_steps=max_steps,
        )

        # אישור צפייה הוא חד-פעמי ומתאפס מיד לאחר תיאום מוצלח
        if tool_name == "schedule_viewing" and observation["status"] == "ok":
            state = set_user_viewing_approval(state, approved=False)

        # עדכון שדות המצב בעקבות תצפית תקינה של סינון דירות
        if tool_name == "filter_apartments" and observation["status"] == "ok":
            state = update_constraints(
                state,
                city=tool_args.get("city"),
                max_budget=tool_args.get("max_budget"),
                rooms=tool_args.get("rooms"),
            )
            state = record_apartments(state, observation["data"]["apartments"])

    return {
        "status": "budget_exhausted",
        "text": "הגעתי למגבלת הצעדים המותרת לריצה זו ולכן עצרתי בצורה מבוקרת.",
        "state": state,
        "trace": trace,
    }


# הפקת שני קובצי העקבות הנדרשים לאבן דרך 1 (הרצה תקינה והרצה עם כשל זמני)
def generate_milestone_traces(output_dir: str = "docs/traces") -> dict[str, str]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    store_ok = ThreadStore()
    cal_ok = ViewingCalendar()
    s_ok = store_ok.create("trace-success", "ido")

    turn1 = run_agent_turn(
        s_ok,
        "אני מחפש דירת 2 חדרים בחיפה עד 5000 ש״ח",
        calendar=cal_ok,
    )
    s_ok = set_user_viewing_approval(turn1["state"], approved=True, apartment_id="apt_1")
    turn2 = run_agent_turn(
        s_ok,
        "אני מאשר, תקבע לי צפייה ל-apt_1 ב-2026-12-20 17:00",
        calendar=cal_ok,
    )
    store_ok.save(turn2["state"])

    success_payload = {
        "scenario": "successful_full_flow",
        "decision_mode": "mock",
        "max_steps_per_turn": MAX_STEPS,
        "total_steps_used": len(turn1["trace"]) + len(turn2["trace"]),
        "turns": [
            {
                "turn": 1,
                "user_message": "אני מחפש דירת 2 חדרים בחיפה עד 5000 ש״ח",
                "steps_used": len(turn1["trace"]),
                "status": turn1["status"],
                "final_text": turn1["text"],
                "trace": turn1["trace"],
            },
            {
                "turn": 2,
                "user_message": "אני מאשר, תקבע לי צפייה ל-apt_1 ב-2026-12-20 17:00",
                "user_approved_in_state": True,
                "steps_used": len(turn2["trace"]),
                "status": turn2["status"],
                "final_text": turn2["text"],
                "trace": turn2["trace"],
            },
        ],
    }
    success_file = out_path / "trace_success.json"
    success_file.write_text(json.dumps(success_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    store_fail = ThreadStore()
    cal_fail = ViewingCalendar()
    s_fail = store_fail.create("trace-transient-failure", "ido")
    s_fail = set_user_viewing_approval(s_fail, approved=True, apartment_id="apt_1")

    def inject_timeout(tool_name: str, attempt: int) -> None:
        if tool_name == "schedule_viewing":
            raise TransientToolError("timeout", "Calendar service timed out")

    fail_turn = run_agent_turn(
        s_fail,
        "אני מאשר, תקבע לי צפייה ל-apt_1 ב-2026-12-21 18:00",
        calendar=cal_fail,
        backoff_base=0.0,
        fault_injector=inject_timeout,
    )
    store_fail.save(fail_turn["state"])

    failure_payload = {
        "scenario": "transient_timeout_on_schedule_viewing",
        "decision_mode": "mock",
        "max_steps_per_turn": MAX_STEPS,
        "total_steps_used": len(fail_turn["trace"]),
        "user_approved_in_state": True,
        "status": fail_turn["status"],
        "final_text": fail_turn["text"],
        "trace": fail_turn["trace"],
    }
    failure_file = out_path / "trace_transient_failure.json"
    failure_file.write_text(json.dumps(failure_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "success_trace": str(success_file),
        "transient_failure_trace": str(failure_file),
    }


if __name__ == "__main__":
    paths = generate_milestone_traces()
    print("Generated traces:", json.dumps(paths, ensure_ascii=False))