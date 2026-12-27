"""Дешёвый маршрутизатор: точное правило выполняется до создания клиента модели."""

import re
from typing import NamedTuple

from scout_agent.models import Brief
from scout_agent.trace import sanitize_text

POSITIONS = (
    "разыгрывающий",
    "атакующий защитник",
    "лёгкий форвард",
    "тяжёлый форвард",
    "центровой",
)

FAQ_ANSWERS = {
    "какие амплуа доступны?": (
        "Искать можно такие амплуа: " + ", ".join(POSITIONS) + "."
    ),
}

CLARIFY_TEXT = (
    "Напишите, кого ищете и какой потолок зарплаты. Например: "
    "«Нужен лёгкий форвард, бюджет 30000000, лига NBA, минимум 2000 минут. "
    "Функционал: открывание и бросок со средней»."
)


class RouteDecision(NamedTuple):
    """Решение, принятое кодом до обращения к GigaChat."""

    route: str
    label: str
    answer: str | None
    brief: Brief | None


def parse_brief(message: str) -> Brief | None:
    """Достаёт амплуа и бюджет из текста. Без этих двух слотов бриф неполный."""
    folded = message.casefold().replace("ё", "е")
    position = None
    for candidate in sorted(POSITIONS, key=len, reverse=True):
        if candidate.replace("ё", "е") in folded:
            position = candidate
            break
    budget_match = re.search(r"бюджет\D{0,12}(\d+)", folded)
    if position is None or budget_match is None:
        return None
    league = "NBA"
    minutes_match = re.search(r"минимум\D{0,12}(\d+)\s*минут", folded)
    min_minutes = int(minutes_match.group(1)) if minutes_match else 0
    requirement_match = re.search(r"функционал\s*:\s*(.+)", message, flags=re.IGNORECASE)
    requirements = requirement_match.group(1).strip() if requirement_match else position
    return Brief(
        position=position,
        max_budget=int(budget_match.group(1)),
        league=league,
        min_minutes=min_minutes,
        urgent="срочно" in folded,
        requirements=sanitize_text(requirements).strip().rstrip("."),
    )


def route_request(message: str, *, find_report) -> RouteDecision:
    """Классифицирует запрос точным правилом и не вызывает модель."""
    normalized = " ".join(message.casefold().split())
    if normalized in FAQ_ANSWERS:
        return RouteDecision("deterministic", "точное_faq", FAQ_ANSWERS[normalized], None)
    status_match = re.fullmatch(r"статус отчёта (r-\d+)", normalized)
    if status_match:
        report_id = status_match.group(1).upper()
        found = find_report(report_id)
        if found:
            answer = f"Отчёт {report_id} уже в архиве."
        else:
            answer = f"Отчёт {report_id} не найден в архиве."
        return RouteDecision("deterministic", "статус_отчёта", answer, None)
    brief = parse_brief(message)
    if brief is None:
        return RouteDecision("clarify", "нужно_уточнение", CLARIFY_TEXT, None)
    return RouteDecision("agent", "скаутский_бриф", None, brief)
