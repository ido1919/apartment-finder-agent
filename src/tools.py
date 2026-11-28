from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime
import threading
import time
from typing import Any, Callable, Literal, Optional
import uuid

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, ValidationError, field_validator

from src.data import APARTMENTS, INITIAL_BOOKED_SLOTS, NEIGHBORHOODS


# שגיאות זמניות (אפשר לנסות שוב) מול שגיאות קבועות (לא מנסים שוב)
class TransientToolError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


class PermanentToolError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


def ok(data: dict[str, Any], attempts: int = 1) -> dict[str, Any]:
    return {"status": "ok", "data": data, "attempts": attempts}


def err(kind: str, message: str, retryable: bool = False, attempts: int = 1) -> dict[str, Any]:
    return {
        "status": "error",
        "error": {"type": kind, "message": message, "retryable": retryable},
        "attempts": attempts,
    }


# סכמות קלט ופלט של שלושת הכלים
class FilterApartmentsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city: StrictStr = Field(min_length=2, max_length=50)
    max_budget: StrictInt = Field(gt=0, le=50000)
    rooms: Optional[StrictInt] = Field(default=None, ge=1, le=10)

    @field_validator("city")
    @classmethod
    def check_city(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("city must be at least 2 characters")
        return cleaned


class ApartmentItem(BaseModel):
    id: str
    city: str
    neighborhood: str
    price: int
    rooms: int
    parking: Optional[bool]
    move_in_month: Optional[str]
    description: str
    missing_fields: list[str] = Field(default_factory=list)


class FilterApartmentsOutput(BaseModel):
    apartments: list[ApartmentItem]
    count: int
    is_mock: bool = False


class GetNeighborhoodInfoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city: StrictStr = Field(min_length=2, max_length=50)
    neighborhood: StrictStr = Field(min_length=2, max_length=80)

    @field_validator("city", "neighborhood")
    @classmethod
    def check_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("field must be at least 2 characters")
        return cleaned


class GetNeighborhoodInfoOutput(BaseModel):
    city: str
    neighborhood: str
    noise_level: int = Field(ge=1, le=10)
    public_transport_score: int = Field(ge=1, le=10)
    is_mock: bool = True


class ScheduleViewingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    apartment_id: StrictStr = Field(min_length=2, max_length=30)
    date_time: StrictStr

    @field_validator("date_time")
    @classmethod
    def check_datetime(cls, value: str) -> str:
        cleaned = value.strip()
        try:
            datetime.strptime(cleaned, "%Y-%m-%d %H:%M")
        except ValueError as exc:
            raise ValueError("date_time must be in format YYYY-MM-DD HH:MM") from exc
        return cleaned


class ScheduleViewingOutput(BaseModel):
    apartment_id: str
    date_time: str
    confirmation_status: Literal["confirmed"]
    booking_id: str
    is_mock: bool = True


# חוזי הכלים (מה שהמודל והמערכת רואים)
class ToolContract(BaseModel):
    name: str
    description: str
    access_type: Literal["read", "write"]
    requires_approval: bool
    is_mock: bool
    timeout_seconds: float
    max_retries: int
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


TOOL_CONTRACTS: dict[str, ToolContract] = {
    "filter_apartments": ToolContract(
        name="filter_apartments",
        description=(
            "Filter rental apartments from the local database by city, max_budget (ILS), and optional rooms. "
            "Use only for apartment search, not for legal or real-estate advice."
        ),
        access_type="read",
        requires_approval=False,
        is_mock=False,
        timeout_seconds=3.0,
        max_retries=1,
        input_schema=FilterApartmentsInput.model_json_schema(),
        output_schema=FilterApartmentsOutput.model_json_schema(),
    ),
    "get_neighborhood_info": ToolContract(
        name="get_neighborhood_info",
        description=(
            "[MOCK] Get noise level (1-10) and public transport score (1-10) for a city and neighborhood. "
            "Use only for up to 3 top apartments that passed filter_apartments."
        ),
        access_type="read",
        requires_approval=False,
        is_mock=True,
        timeout_seconds=3.0,
        max_retries=2,
        input_schema=GetNeighborhoodInfoInput.model_json_schema(),
        output_schema=GetNeighborhoodInfoOutput.model_json_schema(),
    ),
    "schedule_viewing": ToolContract(
        name="schedule_viewing",
        description=(
            "[MOCK] Schedule a viewing for an apartment_id at date_time (YYYY-MM-DD HH:MM). "
            "Requires explicit user approval before running."
        ),
        access_type="write",
        requires_approval=True,
        is_mock=True,
        timeout_seconds=3.0,
        max_retries=1,
        input_schema=ScheduleViewingInput.model_json_schema(),
        output_schema=ScheduleViewingOutput.model_json_schema(),
    ),
}

INPUT_MODELS: dict[str, type[BaseModel]] = {
    "filter_apartments": FilterApartmentsInput,
    "get_neighborhood_info": GetNeighborhoodInfoInput,
    "schedule_viewing": ScheduleViewingInput,
}


# יומן מדומה עם תמיכה במפתח אידמפוטנטיות (מועבר במפורש, ללא מצב גלובלי)
class ViewingCalendar:
    def __init__(self, initial_slots: Optional[set[tuple[str, str]]] = None):
        slots = INITIAL_BOOKED_SLOTS if initial_slots is None else initial_slots
        self._booked = set(slots)
        self._by_key: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def is_booked(self, apartment_id: str, date_time: str) -> bool:
        with self._lock:
            return (apartment_id, date_time) in self._booked

    def book_idempotent(
        self,
        apartment_id: str,
        date_time: str,
        idempotency_key: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if idempotency_key and idempotency_key in self._by_key:
                return self._by_key[idempotency_key]
            if (apartment_id, date_time) in self._booked:
                raise PermanentToolError("slot_taken", f"Slot '{date_time}' is already booked")

            self._booked.add((apartment_id, date_time))
            clean_dt = date_time.replace(" ", "_").replace(":", "")
            result = ScheduleViewingOutput(
                apartment_id=apartment_id,
                date_time=date_time,
                confirmation_status="confirmed",
                booking_id=f"BOOK-{apartment_id}-{clean_dt}",
                is_mock=True,
            ).model_dump()
            if idempotency_key:
                self._by_key[idempotency_key] = result
            return result


# מימוש הפעולות של הכלים
def _filter_apartments(args: FilterApartmentsInput) -> dict[str, Any]:
    matched = []
    for apt in APARTMENTS:
        if apt["city"] != args.city or apt["price"] > args.max_budget:
            continue
        if args.rooms is not None and apt["rooms"] != args.rooms:
            continue
        missing = [field for field in ("parking", "move_in_month") if apt.get(field) is None]
        matched.append(ApartmentItem(**apt, missing_fields=missing))

    matched.sort(key=lambda item: item.price)
    return FilterApartmentsOutput(apartments=matched, count=len(matched), is_mock=False).model_dump()


def _get_neighborhood_info(args: GetNeighborhoodInfoInput) -> dict[str, Any]:
    key = (args.city, args.neighborhood)
    if key not in NEIGHBORHOODS:
        raise PermanentToolError("neighborhood_not_found", f"Neighborhood '{args.neighborhood}' not found")
    info = NEIGHBORHOODS[key]
    return GetNeighborhoodInfoOutput(
        city=args.city,
        neighborhood=args.neighborhood,
        noise_level=info["noise_level"],
        public_transport_score=info["public_transport_score"],
        is_mock=True,
    ).model_dump()


def _schedule_viewing(
    args: ScheduleViewingInput,
    calendar: ViewingCalendar,
    idempotency_key: Optional[str] = None,
) -> dict[str, Any]:
    if not any(apt["id"] == args.apartment_id for apt in APARTMENTS):
        raise PermanentToolError("apartment_not_found", f"Apartment '{args.apartment_id}' does not exist")
    return calendar.book_idempotent(args.apartment_id, args.date_time, idempotency_key=idempotency_key)


def _run_with_timeout(
    fn: Callable[..., dict[str, Any]],
    timeout_seconds: float,
    tool_name: str,
    *args: Any,
) -> dict[str, Any]:
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn, *args)
    try:
        return future.result(timeout=timeout_seconds)
    except FuturesTimeoutError as exc:
        raise TransientToolError("timeout", f"Tool '{tool_name}' timed out after {timeout_seconds}s") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


# עטיפה מרכזית: בדיקת הרשאה, אימות קלט, timeout וניסיונות חוזרים
def run_tool(
    name: str,
    raw_args: dict[str, Any],
    *,
    user_approved: bool = False,
    calendar: Optional[ViewingCalendar] = None,
    idempotency_key: Optional[str] = None,
    retries: Optional[int] = None,
    timeout: Optional[float] = None,
    backoff_base: float = 0.2,
    fault_injector: Optional[Callable[[str, int], None]] = None,
) -> dict[str, Any]:
    if name not in TOOL_CONTRACTS:
        return err("unknown_tool", f"Tool '{name}' is not allowed", retryable=False, attempts=0)

    contract = TOOL_CONTRACTS[name]

    # אכיפת אישור משתמש בקוד לפני הרצה
    if contract.requires_approval and not user_approved:
        return err("permission_denied", f"Tool '{name}' requires user approval", retryable=False, attempts=0)

    if not isinstance(raw_args, dict):
        return err("invalid_input", "Arguments must be a JSON object", retryable=False, attempts=0)

    try:
        validated = INPUT_MODELS[name](**raw_args)
    except ValidationError as exc:
        msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return err("invalid_input", msg, retryable=False, attempts=0)

    active_calendar = ViewingCalendar() if calendar is None else calendar
    max_retries = contract.max_retries if retries is None else retries
    timeout_seconds = contract.timeout_seconds if timeout is None else timeout
    # מפתח אידמפוטנטיות אחיד לכל הניסיונות של אותה פעולת כתיבה
    write_key = (idempotency_key or str(uuid.uuid4())) if name == "schedule_viewing" else None

    def invoke(attempt_num: int) -> dict[str, Any]:
        if fault_injector is not None:
            fault_injector(name, attempt_num)
        if name == "filter_apartments":
            return _filter_apartments(validated)
        if name == "get_neighborhood_info":
            return _get_neighborhood_info(validated)
        return _schedule_viewing(validated, active_calendar, idempotency_key=write_key)

    for attempt in range(1, max_retries + 2):
        try:
            data = _run_with_timeout(invoke, timeout_seconds, name, attempt)
            return ok(data, attempts=attempt)
        except PermanentToolError as exc:
            return err(exc.kind, exc.message, retryable=False, attempts=attempt)
        except TransientToolError as exc:
            if attempt <= max_retries:
                if backoff_base > 0:
                    time.sleep(backoff_base * (2 ** (attempt - 1)))
                continue
            return err(exc.kind, f"{exc.message} (after {attempt} attempts)", retryable=True, attempts=attempt)

    return err("service_unavailable", "Tool execution failed", retryable=True, attempts=max_retries + 1)