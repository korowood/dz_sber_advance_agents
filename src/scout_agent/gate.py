"""Программная граница доверия между предложением модели и Python-функцией."""

from typing import NamedTuple

PARENT_FIELDS = {
    "search_players": {
        "position": str,
        "max_budget": int,
        "league": str,
        "min_minutes": int,
    },
    "get_player_dossier": {"player_id": str},
    "delegate_comparison": {"task": str},
    "save_scouting_report": {
        "report_id": str,
        "idempotency_key": str,
        "summary": str,
    },
}

CHILD_FIELDS = {
    "read_comparison_rubric": {"section": str},
}

TOOL_BY_STATE = {
    "поиск": "search_players",
    "досье": "get_player_dossier",
    "сравнение": "delegate_comparison",
    "ожидание_подтверждения": "save_scouting_report",
}

PARENT_STATES = frozenset(
    {
        "вход",
        "поиск",
        "досье",
        "сравнение",
        "черновик",
        "ожидание_подтверждения",
        "публикация",
        "завершено",
        "уточнение",
        "деградация",
        "отклонено",
    }
)

ACTUATORS = frozenset({"save_scouting_report"})


class GateResult(NamedTuple):
    """Решение гейта до какого-либо побочного эффекта."""

    status: str
    reason: str


def _schema_ok(args: dict, schema: dict) -> GateResult | None:
    if not isinstance(args, dict) or set(args) != set(schema):
        return GateResult("validation_error", "аргументы не совпадают со схемой")
    for field, expected in schema.items():
        value = args[field]
        if expected is str:
            if type(value) is not str or not value.strip():
                return GateResult("validation_error", "неверный тип аргумента")
        elif expected is int:
            if type(value) is not int or value < 0:
                return GateResult("validation_error", "неверный тип аргумента")
        elif type(value) is not expected:
            return GateResult("validation_error", "неверный тип аргумента")
    return None


def gate_tool_call(
    call: dict,
    *,
    state: str,
    approved: bool,
    expected_save: dict | None = None,
) -> GateResult:
    """Проверяет имя, схему, типы, состояние и подтверждение до вызова функции."""
    if (
        not isinstance(call, dict)
        or call.get("type") != "tool_call"
        or not isinstance(call.get("id"), str)
        or not call["id"].strip()
    ):
        return GateResult("policy_denied", "у вызова нет идентификатора")

    name, args = call.get("name"), call.get("args")
    if name not in PARENT_FIELDS:
        return GateResult("policy_denied", "такого инструмента нет")
    if state not in PARENT_STATES or type(approved) is not bool:
        return GateResult("policy_denied", "неизвестное состояние процесса")

    schema_error = _schema_ok(args, PARENT_FIELDS[name])
    if schema_error is not None:
        return schema_error

    if name == "delegate_comparison" and args["task"] != "compare_shortlist":
        return GateResult("validation_error", "task должен быть compare_shortlist")

    allowed = TOOL_BY_STATE.get(state)
    if allowed != name:
        return GateResult("policy_denied", "недопустимый инструмент для текущего состояния")

    if name in ACTUATORS:
        if expected_save is not None and (
            args["idempotency_key"] != expected_save["idempotency_key"]
            or args["report_id"] != expected_save["report_id"]
        ):
            return GateResult("policy_denied", "реквизиты записи не совпадают с черновиком")
        if approved is not True:
            return GateResult("approval_required", "нужно точное подтверждение менеджера")

    return GateResult("ok", "вызов разрешён")


def normalize_call(raw) -> dict:
    """Приводит ответ библиотеки к словарю, который проверяет гейт."""
    if isinstance(raw, dict):
        data = raw
    else:
        data = {
            "name": getattr(raw, "name", None),
            "args": getattr(raw, "args", None),
            "id": getattr(raw, "id", None),
            "type": getattr(raw, "type", None),
        }
    call_type = data.get("type") or "tool_call"
    return {
        "name": data.get("name"),
        "args": data.get("args"),
        "id": data.get("id"),
        "type": call_type,
    }


def gate_child_call(call: dict) -> GateResult:
    """Гейт дочернего агента: ему виден только один инструмент чтения рубрики."""
    if (
        not isinstance(call, dict)
        or call.get("type") != "tool_call"
        or not isinstance(call.get("id"), str)
        or not call["id"].strip()
    ):
        return GateResult("policy_denied", "у вызова нет идентификатора")
    name, args = call.get("name"), call.get("args")
    if name not in CHILD_FIELDS:
        return GateResult("policy_denied", "этому помощнику такой инструмент недоступен")
    schema_error = _schema_ok(args, CHILD_FIELDS[name])
    if schema_error is not None:
        return schema_error
    if args["section"] != "ranking":
        return GateResult("validation_error", "section должен быть ranking")
    return GateResult("ok", "вызов разрешён")
