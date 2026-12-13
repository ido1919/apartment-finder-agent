from __future__ import annotations

import functools
import inspect
import json
import operator
import os
import re
import uuid
from typing import Annotated, Any, Callable
from typing_extensions import TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import ValidationError

from src.data import APARTMENTS
from src.state import SYSTEM_PROMPT
from src.tools import INPUT_MODELS, TOOL_CONTRACTS, ViewingCalendar, err, run_tool

MAX_STEPS_DEFAULT = 6
MAX_NEIGHBORHOOD_CHECKS = 3
DEFAULT_RECURSION_LIMIT = 25
KNOWN_CITIES = ("חיפה", "תל אביב", "ירושלים", "באר שבע")
VIEWING_KEYWORDS = ("צפייה", "סיור", "תאם", "תקבע", "לתאם", "לקבוע")


# סכמת המצב של הגרף עם reducers לשדות שצוברים מידע
class AgentGraphState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_texts: Annotated[list[str], operator.add]
    preferences: dict[str, Any]
    pending_tool_call: dict[str, Any] | None
    approved_apartment_id: str | None
    neighborhood_calls: int
    step: int
    max_steps: int
    attempts: int
    turn_results_start: int
    turn_done_calls_start: int
    turn_texts_start: int
    question: str
    answer: str
    event: str
    status: str
    results: Annotated[list[dict[str, Any]], operator.add]
    done_calls: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]


def new_input(text: str, max_steps: int = MAX_STEPS_DEFAULT) -> AgentGraphState:
    return {
        "messages": [HumanMessage(content=text)],
        "user_texts": [text],
        "preferences": {},
        "pending_tool_call": None,
        "approved_apartment_id": None,
        "neighborhood_calls": 0,
        "step": 0,
        "max_steps": max_steps,
        "attempts": 0,
        "turn_results_start": 0,
        "turn_done_calls_start": 0,
        "turn_texts_start": 0,
        "question": "",
        "answer": "",
        "event": "",
        "status": "",
        "results": [],
        "done_calls": [],
        "trace": [],
    }


def config(
    thread_id: str,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
        **extra,
    }


def question_of(out: dict[str, Any]) -> str | None:
    pending = out.get("__interrupt__")
    if not pending:
        return None
    val = pending[0].value
    return val.get("question") if isinstance(val, dict) else str(val)


# רישום אוטומטי של כל צומת ואירוע לתוך trace
def _traced(name: str):
    def deco(fn: Callable[[AgentGraphState], dict[str, Any]]):
        @functools.wraps(fn)
        def wrapper(state: AgentGraphState) -> dict[str, Any]:
            upd = fn(state)
            label = f"{name}:{upd['event']}" if "event" in upd else name
            return {**upd, "trace": [label]}

        return wrapper

    return deco


def _parse_user_request(text: str) -> dict[str, Any]:
    city = next((c for c in KNOWN_CITIES if c in text), None)

    rooms_match = re.search(r"(\d+)\s*חדרים", text)
    rooms = int(rooms_match.group(1)) if rooms_match else None

    parking: bool | None = None
    if "בלי חניה" in text or "ללא חניה" in text:
        parking = False
    elif "חניה" in text:
        parking = True

    apt_match = re.search(r"(apt_\d+)", text)
    apartment_id = apt_match.group(1) if apt_match else None

    dt_match = re.search(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})", text)
    date_time = dt_match.group(1) if dt_match else None

    # הסרת תאריכים, שעות ומזהי דירה לפני חילוץ תקציב כדי למנוע תפיסת שנה כתקציב
    cleaned = re.sub(r"\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?", " ", text)
    cleaned = re.sub(r"\b\d{1,2}:\d{2}\b", " ", cleaned)
    cleaned = re.sub(r"apt_\d+", " ", cleaned)
    budget_match = re.search(r"(\d[\d,]{2,5})", cleaned)
    max_budget = int(budget_match.group(1).replace(",", "")) if budget_match else None

    return {
        "city": city,
        "max_budget": max_budget,
        "rooms": rooms,
        "parking": parking,
        "apartment_id": apartment_id,
        "date_time": date_time,
    }


def _call_signature(name: str, args: dict[str, Any]) -> str:
    ordered = ",".join(f"{k}={args[k]}" for k in sorted(args))
    return f"{name}:{ordered}"


def _is_viewing_intent(texts: list[str]) -> bool:
    combined = " ".join(texts)
    return any(word in combined for word in VIEWING_KEYWORDS)


# מודל מדומה כברירת מחדל (רץ ללא מפתח API)
def mock_graph_model(state: AgentGraphState) -> AIMessage:
    prefs = state["preferences"]
    turn_results = state["results"][state["turn_results_start"] :]
    turn_texts = state["user_texts"][state["turn_texts_start"] :]

    if _is_viewing_intent(turn_texts):
        viewing_results = [r for r in turn_results if r["tool"] == "schedule_viewing"]
        if not viewing_results:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"call_view_{state['step'] + 1}",
                        "name": "schedule_viewing",
                        "args": {
                            "apartment_id": prefs["apartment_id"],
                            "date_time": prefs["date_time"],
                        },
                    }
                ],
            )

        last_obs = viewing_results[-1]["observation"]
        if last_obs["status"] == "ok":
            d = last_obs["data"]
            return AIMessage(
                content=(
                    f"הצפייה לדירה {d['apartment_id']} נקבעה בהצלחה למועד {d['date_time']} "
                    f"(מספר אישור: {d['booking_id']})."
                )
            )
        err_info = last_obs["error"]
        if err_info["type"] == "user_rejected":
            return AIMessage(content="הבנתי — תיאום הצפייה בוטל ולא נקבעה פגישה מול בעל הדירה.")
        return AIMessage(content=f"לא ניתן היה לתאם צפייה: {err_info['message']}")

    filter_results = [r for r in turn_results if r["tool"] == "filter_apartments"]
    if not filter_results:
        args: dict[str, Any] = {
            "city": prefs["city"],
            "max_budget": prefs["max_budget"],
        }
        if prefs.get("rooms") is not None:
            args["rooms"] = prefs["rooms"]
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"call_filter_{state['step'] + 1}",
                    "name": "filter_apartments",
                    "args": args,
                }
            ],
        )

    filter_obs = filter_results[-1]["observation"]
    if filter_obs["status"] != "ok":
        return AIMessage(content=f"אירעה שגיאה בסינון הדירות: {filter_obs['error']['message']}")

    apartments = filter_obs["data"]["apartments"]
    if not apartments:
        return AIMessage(
            content="לא נמצאו דירות שעומדות באילוצים שביקשת. האם תרצה להרחיב את התקציב או את האזור?"
        )

    top_apts = apartments[:MAX_NEIGHBORHOOD_CHECKS]
    checked_nb = {
        (r["args"]["city"], r["args"]["neighborhood"]): r["observation"]
        for r in turn_results
        if r["tool"] == "get_neighborhood_info"
    }

    for apt in top_apts:
        key = (apt["city"], apt["neighborhood"])
        if key not in checked_nb and state["neighborhood_calls"] < MAX_NEIGHBORHOOD_CHECKS:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"call_nb_{state['step'] + 1}",
                        "name": "get_neighborhood_info",
                        "args": {"city": apt["city"], "neighborhood": apt["neighborhood"]},
                    }
                ],
            )

    wants_parking = prefs.get("parking") is True
    lines = ["מצאתי את הדירות המתאימות הבאות:"]
    if wants_parking:
        lines.append(f"(נשמרו העדפותיך: תקציב עד {prefs['max_budget']} ש״ח ודרישת חניה)")
    for apt in top_apts:
        nb_obs = checked_nb.get((apt["city"], apt["neighborhood"]))
        if nb_obs and nb_obs["status"] == "ok":
            nb = nb_obs["data"]
            nb_text = f"רעש {nb['noise_level']}/10, תחבורה {nb['public_transport_score']}/10"
        else:
            nb_text = "נתוני שכונה לא זמינים"

        if apt["parking"] is True:
            parking_text = "יש חניה"
        elif apt["parking"] is False:
            parking_text = "אין חניה (אינו תואם לדרישת החניה)" if wants_parking else "אין חניה"
        else:
            parking_text = (
                "חסר מידע על חניה במודעה (לא אושרה התאמה לדרישת החניה)"
                if wants_parking
                else "חסר מידע על חניה במודעה"
            )

        lines.append(
            f"- {apt['id']}: {apt['neighborhood']} ({apt['city']}), {apt['rooms']} חדרים, "
            f"{apt['price']} ש״ח, {parking_text} | שכונה: {nb_text}"
        )

    missing_any = [apt["id"] for apt in top_apts if apt.get("missing_fields")]
    if missing_any:
        lines.append(f"שימו לב: קיימים פרטים חסרים בדירות {', '.join(missing_any)} (לא הומצאו נתונים).")

    lines.append("האם תרצה לתאם צפייה לאחת מהדירות האלו?")
    return AIMessage(content="\n".join(lines))


# חיבור אופציונלי למודל Gemini כשמוגדר GEMINI_API_KEY
class GeminiGraphModel:
    def __init__(self, model: str = "gemini-2.5-flash", temperature: float = 0.0) -> None:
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

    def __call__(self, state: AgentGraphState) -> AIMessage:
        transcript = []
        if state["preferences"]:
            transcript.append(f"preserved_preferences: {json.dumps(state['preferences'], ensure_ascii=False)}")
        for msg in state["messages"]:
            role = "user" if isinstance(msg, HumanMessage) else ("tool" if isinstance(msg, ToolMessage) else "assistant")
            transcript.append(f"{role}: {msg.content}")

        response = self.client.models.generate_content(
            model=self.model,
            contents="\n".join(transcript),
            config=self._build_config(),
        )
        calls = list(response.function_calls or [])
        if calls:
            first = calls[0]
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"gemini_call_{state['step'] + 1}",
                        "name": first.name,
                        "args": dict(first.args or {}),
                    }
                ],
            )
        parts = response.candidates[0].content.parts or []
        text = " ".join(p.text for p in parts if getattr(p, "text", None)).strip()
        return AIMessage(content=text or "לא התקבלה תשובה מהמודל.")


# צומת קליטת פרטים, אתחול תור חדש ובדיקת חסרים
@_traced("INTAKE_SLOTS")
def intake_slots_node(state: AgentGraphState) -> dict[str, Any]:
    is_new_turn = state.get("event") != "USER_REPLIED"
    turn_updates: dict[str, Any] = {}
    if is_new_turn:
        turn_texts_start = max(0, len(state["user_texts"]) - 1)
        turn_updates = {
            "step": 0,
            "attempts": 0,
            "neighborhood_calls": 0,
            "pending_tool_call": None,
            "approved_apartment_id": None,
            "status": "",
            "answer": "",
            "turn_results_start": len(state["results"]),
            "turn_done_calls_start": len(state["done_calls"]),
            "turn_texts_start": turn_texts_start,
        }
    else:
        turn_texts_start = state["turn_texts_start"]

    turn_texts = state["user_texts"][turn_texts_start:]

    # העדפות חיפוש נשמרות לאורך השיחה; פרטי צפייה נשאבים רק מהתור הנוכחי
    prefs = dict(state["preferences"])
    for text in state["user_texts"]:
        parsed = _parse_user_request(text)
        for key in ("city", "max_budget", "rooms", "parking"):
            if parsed[key] is not None:
                prefs[key] = parsed[key]

    prefs.pop("apartment_id", None)
    prefs.pop("date_time", None)
    for text in turn_texts:
        parsed = _parse_user_request(text)
        for key in ("apartment_id", "date_time"):
            if parsed[key] is not None:
                prefs[key] = parsed[key]

    if _is_viewing_intent(turn_texts):
        missing = []
        if not prefs.get("apartment_id"):
            missing.append("מזהה הדירה (למשל apt_1)")
        if not prefs.get("date_time"):
            missing.append("תאריך ושעה (בפורמט YYYY-MM-DD HH:MM)")
        if missing:
            return {
                **turn_updates,
                "preferences": prefs,
                "question": f"כדי לתאם צפייה, אנא ציין: {', '.join(missing)}.",
                "event": "NEEDS_CLARIFICATION",
            }
        return {**turn_updates, "preferences": prefs, "question": "", "event": "READY"}

    missing_search = []
    if not prefs.get("city"):
        missing_search.append("עיר מבוקשת")
    if not prefs.get("max_budget"):
        missing_search.append("תקציב מקסימלי בש״ח")
    if missing_search:
        return {
            **turn_updates,
            "preferences": prefs,
            "question": f"כדי לחפש דירות מתאימות, אנא ציין: {', '.join(missing_search)}.",
            "event": "NEEDS_CLARIFICATION",
        }
    return {**turn_updates, "preferences": prefs, "question": "", "event": "READY"}


# עצירה לבקשת הבהרה מהמשתמש (ללא תופעות לוואי לפני interrupt)
@_traced("ASK_USER")
def ask_user_node(state: AgentGraphState) -> dict[str, Any]:
    reply = interrupt({"type": "clarification", "question": state["question"]})
    reply_text = str(reply)
    return {
        "user_texts": [reply_text],
        "messages": [HumanMessage(content=reply_text)],
        "question": "",
        "event": "USER_REPLIED",
    }


def make_agent_llm_node(model: Callable[[AgentGraphState], AIMessage]):
    @_traced("AGENT_LLM")
    def agent_llm_node(state: AgentGraphState) -> dict[str, Any]:
        if state["step"] >= state["max_steps"]:
            return {"event": "BUDGET_EXHAUSTED"}

        ai_msg = model(state)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if tool_calls:
            first = tool_calls[0]
            call_id = first.get("id") or f"call_{state['step'] + 1}"
            name = first["name"]
            args = dict(first.get("args") or {})
            idem_key = f"idem-{name}-{uuid.uuid4().hex[:12]}"
            return {
                "messages": [ai_msg],
                "pending_tool_call": {
                    "id": call_id,
                    "name": name,
                    "args": args,
                    "idempotency_key": idem_key,
                },
                "event": "TOOL_CALL",
            }
        return {
            "messages": [ai_msg],
            "answer": str(ai_msg.content),
            "event": "FINAL_ANSWER",
        }

    return agent_llm_node


# צומת הרצת כלים: תקציב -> לולאה -> אימות קלט -> מגבלת שכונות -> שער אישור -> הרצה
def make_execute_tool_node(
    calendar: ViewingCalendar,
    fault_injector: Callable[[str, int], None] | None = None,
    timeout: float | None = None,
):
    assert "idempotency_key" in inspect.signature(run_tool).parameters, (
        "run_tool must support idempotency_key"
    )
    apt_ids = {apt["id"] for apt in APARTMENTS}

    @_traced("EXECUTE_TOOL")
    def execute_tool_node(state: AgentGraphState) -> dict[str, Any]:
        if state["step"] >= state["max_steps"]:
            return {"event": "BUDGET_EXHAUSTED"}

        pending = state["pending_tool_call"]
        if not pending:
            return {"event": "STEP_FAILED"}

        tool_name = pending["name"]
        tool_args = pending["args"]
        call_id = pending["id"]
        sig = _call_signature(tool_name, tool_args) if isinstance(tool_args, dict) else tool_name

        turn_done_calls = state["done_calls"][state["turn_done_calls_start"] :]
        if sig in turn_done_calls:
            return {"event": "LOOP_DETECTED"}

        # אימות שם כלי, סכמת קלט וקיום דירה לפני בקשת אישור אנושי
        if tool_name not in TOOL_CONTRACTS:
            invalid_obs = err("unknown_tool", f"Tool '{tool_name}' is not allowed", retryable=False, attempts=0)
            return {
                "step": state["step"] + 1,
                "pending_tool_call": None,
                "results": [{"tool": tool_name, "args": tool_args, "observation": invalid_obs}],
                "messages": [ToolMessage(content=json.dumps(invalid_obs, ensure_ascii=False), tool_call_id=call_id)],
                "event": "STEP_FAILED",
            }

        if not isinstance(tool_args, dict):
            invalid_obs = err("invalid_input", "Arguments must be a JSON object", retryable=False, attempts=0)
            return {
                "step": state["step"] + 1,
                "pending_tool_call": None,
                "results": [{"tool": tool_name, "args": tool_args, "observation": invalid_obs}],
                "messages": [ToolMessage(content=json.dumps(invalid_obs, ensure_ascii=False), tool_call_id=call_id)],
                "event": "STEP_FAILED",
            }

        try:
            INPUT_MODELS[tool_name](**tool_args)
        except ValidationError as exc:
            msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            invalid_obs = err("invalid_input", msg, retryable=False, attempts=0)
            event = "TOOL_DONE" if tool_name == "get_neighborhood_info" else "STEP_FAILED"
            return {
                "step": state["step"] + 1,
                "pending_tool_call": None,
                "results": [{"tool": tool_name, "args": tool_args, "observation": invalid_obs}],
                "messages": [ToolMessage(content=json.dumps(invalid_obs, ensure_ascii=False), tool_call_id=call_id)],
                "event": event,
            }

        if tool_name == "schedule_viewing" and tool_args.get("apartment_id") not in apt_ids:
            not_found_obs = err(
                "apartment_not_found",
                f"Apartment '{tool_args.get('apartment_id')}' does not exist",
                retryable=False,
                attempts=0,
            )
            return {
                "step": state["step"] + 1,
                "pending_tool_call": None,
                "results": [{"tool": tool_name, "args": tool_args, "observation": not_found_obs}],
                "messages": [ToolMessage(content=json.dumps(not_found_obs, ensure_ascii=False), tool_call_id=call_id)],
                "event": "STEP_FAILED",
            }

        if tool_name == "get_neighborhood_info" and state["neighborhood_calls"] >= MAX_NEIGHBORHOOD_CHECKS:
            cap_obs = err(
                "neighborhood_limit_exceeded",
                f"Limit of {MAX_NEIGHBORHOOD_CHECKS} neighborhood checks per run exceeded.",
                retryable=False,
                attempts=0,
            )
            return {
                "step": state["step"] + 1,
                "pending_tool_call": None,
                "results": [{"tool": tool_name, "args": tool_args, "observation": cap_obs}],
                "messages": [ToolMessage(content=json.dumps(cap_obs, ensure_ascii=False), tool_call_id=call_id)],
                "event": "TOOL_DONE",
            }

        is_approved = False
        if tool_name == "schedule_viewing":
            req_apt = tool_args.get("apartment_id")
            if not req_apt or state["approved_apartment_id"] != req_apt:
                return {
                    "question": (
                        f"האם אתה מאשר לתאם צפייה לדירה {req_apt} "
                        f"במועד {tool_args.get('date_time')}?"
                    ),
                    "event": "NEEDS_APPROVAL",
                }
            is_approved = True

        attempt_num = state["attempts"] + 1
        max_attempts = TOOL_CONTRACTS[tool_name].max_retries + 1

        def _wrapped_injector(name: str, _inner_attempt: int) -> None:
            if fault_injector is not None:
                fault_injector(name, attempt_num)

        idem_key = pending.get("idempotency_key") if tool_name == "schedule_viewing" else None

        # retries=0 כדי שניסיונות חוזרים ינוהלו בגלוי בקשתות הגרף
        observation = run_tool(
            tool_name,
            tool_args,
            user_approved=is_approved,
            calendar=calendar,
            idempotency_key=idem_key,
            retries=0,
            timeout=timeout,
            backoff_base=0.0,
            fault_injector=_wrapped_injector if fault_injector is not None else None,
        )

        new_step = state["step"] + 1
        result_entry: dict[str, Any] = {
            "tool": tool_name,
            "args": tool_args,
            "attempt": attempt_num,
            "observation": observation,
        }
        if idem_key is not None:
            result_entry["idempotency_key"] = idem_key

        if observation["status"] == "error":
            retryable = bool(observation["error"].get("retryable", False))
            if retryable and attempt_num < max_attempts:
                return {
                    "step": new_step,
                    "attempts": attempt_num,
                    "results": [result_entry],
                    "event": "STEP_RETRY",
                }
            # כשל בכלי שכונה לא-קריטי חוזר למודל כתצפית; כשל בסינון או בצפייה עוצר בצורה מבוקרת
            event = "TOOL_DONE" if tool_name == "get_neighborhood_info" else "STEP_FAILED"
            return {
                "step": new_step,
                "attempts": 0,
                "pending_tool_call": None,
                "results": [result_entry],
                "messages": [ToolMessage(content=json.dumps(observation, ensure_ascii=False), tool_call_id=call_id)],
                "event": event,
            }

        updates: dict[str, Any] = {
            "step": new_step,
            "attempts": 0,
            "pending_tool_call": None,
            "results": [result_entry],
            "done_calls": [sig],
            "messages": [ToolMessage(content=json.dumps(observation, ensure_ascii=False), tool_call_id=call_id)],
            "event": "TOOL_DONE",
        }
        if tool_name == "schedule_viewing":
            updates["approved_apartment_id"] = None
        if tool_name == "get_neighborhood_info":
            updates["neighborhood_calls"] = state["neighborhood_calls"] + 1
        return updates

    return execute_tool_node


# שער אישור אנושי לפני תיאום צפייה (מקבל אישור רק ב-True מפורש)
@_traced("AWAIT_APPROVAL")
def await_approval_node(state: AgentGraphState) -> dict[str, Any]:
    pending = state["pending_tool_call"] or {}
    apt_id = (pending.get("args") or {}).get("apartment_id")
    decision = interrupt(
        {
            "type": "approval",
            "question": state["question"],
            "apartment_id": apt_id,
            "tool_call": pending,
        }
    )
    if decision is True:
        return {
            "approved_apartment_id": apt_id,
            "question": "",
            "event": "APPROVED",
        }

    call_id = pending.get("id", "call_rejected")
    rejected_obs = err("user_rejected", "המשתמש דחה את הבקשה לתיאום צפייה.", retryable=False, attempts=0)
    return {
        "approved_apartment_id": None,
        "pending_tool_call": None,
        "question": "",
        "results": [{"tool": "schedule_viewing", "args": pending.get("args", {}), "observation": rejected_obs}],
        "messages": [ToolMessage(content=json.dumps(rejected_obs, ensure_ascii=False), tool_call_id=call_id)],
        "event": "REJECTED",
    }


@_traced("RESPOND")
def respond_node(state: AgentGraphState) -> dict[str, Any]:
    return {"status": "DONE", "event": "ANSWER_SENT"}


def make_terminal_node(name: str, message: str):
    @_traced(name)
    def terminal_node(state: AgentGraphState) -> dict[str, Any]:
        return {"status": name, "answer": message}

    return terminal_node


# מפות ניתוב לקשתות המותנות
AFTER_INTAKE = {
    "NEEDS_CLARIFICATION": "ask_user",
    "READY": "agent_llm",
}

AFTER_AGENT_LLM = {
    "TOOL_CALL": "execute_tool",
    "FINAL_ANSWER": "respond",
    "BUDGET_EXHAUSTED": "stopped_budget",
}

AFTER_EXECUTE_TOOL = {
    "TOOL_DONE": "agent_llm",
    "STEP_RETRY": "execute_tool",
    "NEEDS_APPROVAL": "await_approval",
    "STEP_FAILED": "failed",
    "BUDGET_EXHAUSTED": "stopped_budget",
    "LOOP_DETECTED": "stopped_loop",
}

AFTER_APPROVAL = {
    "APPROVED": "execute_tool",
    "REJECTED": "agent_llm",
}


def by_event(state: AgentGraphState) -> str:
    return state["event"]


def build_graph(
    *,
    model: Callable[[AgentGraphState], AIMessage] | None = None,
    calendar: ViewingCalendar | None = None,
    checkpointer: Any = None,
    fault_injector: Callable[[str, int], None] | None = None,
    timeout: float | None = None,
):
    active_model = mock_graph_model if model is None else model
    active_calendar = ViewingCalendar() if calendar is None else calendar

    b = StateGraph(AgentGraphState)
    b.add_node("intake_slots", intake_slots_node)
    b.add_node("ask_user", ask_user_node)
    b.add_node("agent_llm", make_agent_llm_node(active_model))
    b.add_node("execute_tool", make_execute_tool_node(active_calendar, fault_injector=fault_injector, timeout=timeout))
    b.add_node("await_approval", await_approval_node)
    b.add_node("respond", respond_node)
    b.add_node(
        "failed",
        make_terminal_node("FAILED", "הריצה נעצרה בצורה מבוקרת עקב כשל בכלי (לאחר מיצוי הניסיונות או שגיאה קבועה)."),
    )
    b.add_node(
        "stopped_budget",
        make_terminal_node("STOPPED_BUDGET", "הריצה נעצרה בצורה מבוקרת עקב מיצוי תקציב הצעדים."),
    )
    b.add_node(
        "stopped_loop",
        make_terminal_node("STOPPED_LOOP", "הריצה נעצרה בצורה מבוקרת עקב זיהוי לולאה חוזרת של אותה קריאת כלי."),
    )

    b.add_edge(START, "intake_slots")
    b.add_conditional_edges("intake_slots", by_event, AFTER_INTAKE)
    b.add_edge("ask_user", "intake_slots")
    b.add_conditional_edges("agent_llm", by_event, AFTER_AGENT_LLM)
    b.add_conditional_edges("execute_tool", by_event, AFTER_EXECUTE_TOOL)
    b.add_conditional_edges("await_approval", by_event, AFTER_APPROVAL)
    b.add_edge("respond", END)
    for terminal in ("failed", "stopped_budget", "stopped_loop"):
        b.add_edge(terminal, END)

    return b.compile(checkpointer=checkpointer)


def fresh_graph(
    *,
    model: Callable[[AgentGraphState], AIMessage] | None = None,
    calendar: ViewingCalendar | None = None,
    fault_injector: Callable[[str, int], None] | None = None,
    timeout: float | None = None,
):
    return build_graph(
        model=model,
        calendar=calendar,
        checkpointer=InMemorySaver(),
        fault_injector=fault_injector,
        timeout=timeout,
    )

# המרה בטוחה של פלט stream (הודעות ו-interrupt) לפורמט JSON נקי
def _serialize_value(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _serialize_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize_value(v) for v in obj]
    if hasattr(obj, "type") and hasattr(obj, "content"):
        data: dict[str, Any] = {"type": obj.type, "content": obj.content}
        tool_calls = getattr(obj, "tool_calls", None)
        if tool_calls:
            data["tool_calls"] = tool_calls
        return data
    if hasattr(obj, "value"):
        return {"interrupt_value": _serialize_value(obj.value)}
    return str(obj)


def _stream_run(graph: Any, payload: Any, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    events = []
    for idx, chunk in enumerate(graph.stream(payload, cfg, stream_mode="updates"), start=1):
        for node_name, update in chunk.items():
            events.append(
                {
                    "seq": idx,
                    "node": node_name,
                    "update": _serialize_value(update),
                }
            )
    return events


# הפקת 5 קובצי העקבות הנדרשים לאבן דרך 2 (4 מסלולים + הדגמת checkpointer ו-thread_id)
def generate_milestone2_traces(output_dir: str = "docs/traces") -> dict[str, str]:
    from pathlib import Path
    from langgraph.types import Command
    from src.tools import TransientToolError

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}

    def _write(filename: str, payload: dict[str, Any]) -> str:
        target = out_path / filename
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(target)

    # 1. מסלול הצלחה
    g1 = fresh_graph()
    cfg1 = config("trace-m2-success")
    s1_events = _stream_run(g1, new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000 ש״ח עם חניה"), cfg1)
    st1 = g1.get_state(cfg1).values
    generated["success"] = _write(
        "graph_trace_1_success.json",
        {
            "scenario": "path_1_success",
            "thread_id": "trace-m2-success",
            "status": st1["status"],
            "steps_used": st1["step"],
            "max_steps": st1["max_steps"],
            "preserved_preferences": st1["preferences"],
            "trace": st1["trace"],
            "final_answer": st1["answer"],
            "stream_updates": s1_events,
        },
    )

    # 2. מסלול מידע חסר: עצירה ב-interrupt וחידוש עם Command(resume=...)
    g2 = fresh_graph()
    cfg2 = config("trace-m2-clarify")
    s2_pause_events = _stream_run(g2, new_input("אני מחפש דירה להשכרה"), cfg2)
    paused_snap = g2.get_state(cfg2)
    s2_resume_events = _stream_run(g2, Command(resume="בחיפה עד 5000 ש״ח"), cfg2)
    st2 = g2.get_state(cfg2).values
    generated["clarification"] = _write(
        "graph_trace_2_clarification_resume.json",
        {
            "scenario": "path_2_missing_info_interrupt_and_resume",
            "thread_id": "trace-m2-clarify",
            "paused_at_next": list(paused_snap.next),
            "paused_question": paused_snap.values["question"],
            "resumed_with": "בחיפה עד 5000 ש״ח",
            "status": st2["status"],
            "steps_used": st2["step"],
            "preserved_preferences": st2["preferences"],
            "trace": st2["trace"],
            "final_answer": st2["answer"],
            "phase_1_before_interrupt": s2_pause_events,
            "phase_2_after_resume": s2_resume_events,
        },
    )

    # 3. מסלול כשל זמני: timeout בניסיון ראשון -> STEP_RETRY -> הצלחה
    def fail_once(tool_name: str, attempt: int) -> None:
        if tool_name == "filter_apartments" and attempt == 1:
            raise TransientToolError("timeout", "temporary network timeout")

    g3 = fresh_graph(fault_injector=fail_once)
    cfg3 = config("trace-m2-retry")
    s3_events = _stream_run(g3, new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000", max_steps=8), cfg3)
    st3 = g3.get_state(cfg3).values
    generated["transient_retry"] = _write(
        "graph_trace_3_transient_retry.json",
        {
            "scenario": "path_3_transient_failure_retry_then_success",
            "thread_id": "trace-m2-retry",
            "status": st3["status"],
            "steps_used": st3["step"],
            "retries_count": st3["trace"].count("EXECUTE_TOOL:STEP_RETRY"),
            "trace": st3["trace"],
            "final_answer": st3["answer"],
            "stream_updates": s3_events,
        },
    )

    # 4. מסלול מיצוי תקציב צעדים (max_steps=2 -> STOPPED_BUDGET)
    def nb_always_timeout(tool_name: str, attempt: int) -> None:
        if tool_name == "get_neighborhood_info":
            raise TransientToolError("timeout", "neighborhood service unavailable")

    g4 = fresh_graph(fault_injector=nb_always_timeout)
    cfg4 = config("trace-m2-budget")
    s4_events = _stream_run(g4, new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000", max_steps=2), cfg4)
    st4 = g4.get_state(cfg4).values
    generated["budget_exhausted"] = _write(
        "graph_trace_4_budget_exhausted.json",
        {
            "scenario": "path_4_step_budget_exhausted",
            "thread_id": "trace-m2-budget",
            "status": st4["status"],
            "steps_used": st4["step"],
            "max_steps": st4["max_steps"],
            "trace": st4["trace"],
            "final_answer": st4["answer"],
            "stream_updates": s4_events,
        },
    )

    # 5. הדגמת checkpointer: שתי שיחות נפרדות (thread_id) + אישור צפייה ב-interrupt
    cal = ViewingCalendar()
    g5 = fresh_graph(calendar=cal)
    cfg_a = config("thread-demo-a")
    cfg_b = config("thread-demo-b")
    cfg_app = config("thread-demo-approval")

    a_pause = _stream_run(g5, new_input("מחפש דירה להשכרה"), cfg_a)
    a_next = list(g5.get_state(cfg_a).next)
    b_run = _stream_run(g5, new_input("אני מחפש דירת 2 חדרים בחיפה עד 5000"), cfg_b)
    a_resume = _stream_run(g5, Command(resume="בתל אביב עד 8500"), cfg_a)

    app_pause = _stream_run(g5, new_input("תקבע לי צפייה ל-apt_1 ב-2026-12-22 18:00"), cfg_app)
    app_booked_before = cal.is_booked("apt_1", "2026-12-22 18:00")
    app_resume = _stream_run(g5, Command(resume=True), cfg_app)
    app_booked_after = cal.is_booked("apt_1", "2026-12-22 18:00")

    st_a = g5.get_state(cfg_a).values
    st_b = g5.get_state(cfg_b).values
    st_app = g5.get_state(cfg_app).values

    generated["checkpointer_and_approval"] = _write(
        "graph_trace_5_checkpointer_threads_and_approval.json",
        {
            "scenario": "checkpointer_two_threads_isolation_and_viewing_approval",
            "two_threads_isolation": {
                "thread_a_id": "thread-demo-a",
                "thread_a_paused_at": a_next,
                "thread_a_final_preferences": st_a["preferences"],
                "thread_a_user_texts": st_a["user_texts"],
                "thread_a_status": st_a["status"],
                "thread_b_id": "thread-demo-b",
                "thread_b_final_preferences": st_b["preferences"],
                "thread_b_user_texts": st_b["user_texts"],
                "thread_b_status": st_b["status"],
                "thread_a_phase_1_pause": a_pause,
                "thread_b_interleaved_run": b_run,
                "thread_a_phase_2_resume": a_resume,
            },
            "viewing_approval_gate": {
                "thread_id": "thread-demo-approval",
                "booked_before_approval": app_booked_before,
                "booked_after_approval": app_booked_after,
                "approved_apartment_id_after_run": st_app["approved_apartment_id"],
                "status": st_app["status"],
                "trace": st_app["trace"],
                "final_answer": st_app["answer"],
                "phase_1_before_approval": app_pause,
                "phase_2_after_approval": app_resume,
            },
        },
    )

    return generated


if __name__ == "__main__":
    paths = generate_milestone2_traces()
    print("Generated Milestone 2 traces:", json.dumps(paths, ensure_ascii=False, indent=2))