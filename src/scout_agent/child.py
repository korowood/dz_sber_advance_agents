"""Узкий агент сравнения: отдельные факты, инструмент и бюджет."""

import json

from langchain_core.messages import HumanMessage, SystemMessage

from scout_agent.config import CHILD_MAX_MODEL_CALLS
from scout_agent.gate import gate_child_call, normalize_call
from scout_agent.models import Brief
from scout_agent.observations import to_tool_message
from scout_agent.skills_loader import Skill
from scout_agent.trace import sanitize_text, trace_event

CHILD_AUTHOR = "comparison-analyst"
_ASSIGNMENT_KEYS = {
    "position",
    "budget",
    "min_minutes",
    "league",
    "requirements",
    "skill_version",
    "candidates",
}


def score_candidate(candidate: dict) -> int:
    """Считает очки по формуле из references/rubric.md версии 1.0.0."""
    age_bonus = 5 if 21 <= candidate["age"] <= 29 else 0
    contract_bonus = 10 if candidate["contract_status"] == "known" else 0
    return (
        candidate["minutes"] // 100
        + candidate["assists"] * 2
        + candidate["points"]
        + age_bonus
        + contract_bonus
    )


def apply_rubric(candidates: list[dict]) -> list[dict]:
    """Ранжирует только переданных кандидатов и сохраняет их источники."""
    ordered = sorted(candidates, key=lambda item: (-score_candidate(item), item["player_id"]))
    ranking = []
    for index, candidate in enumerate(ordered, start=1):
        ranking.append(
            {
                "rank": index,
                "player_id": candidate["player_id"],
                "name": candidate["name"],
                "score": score_candidate(candidate),
                "stats_source_id": candidate["stats_source_id"],
                "contract_source_id": candidate["contract_source_id"],
                "wage_per_year": candidate["wage_per_year"],
                "minutes": candidate["minutes"],
            }
        )
    return ranking


def build_assignment(brief: Brief, dossiers: dict, skill: Skill) -> dict:
    """Оставляет в поручении только факты, нужные для сравнения."""
    candidates = []
    for dossier in dossiers.values():
        if dossier.get("status") != "found":
            continue
        candidates.append(
            {
                "player_id": dossier["player_id"],
                "name": dossier["name"],
                "age": dossier["age"],
                "minutes": dossier["stats"]["minutes"],
                "points": dossier["stats"]["points"],
                "assists": dossier["stats"]["assists"],
                "wage_per_year": dossier["contract"]["wage_per_year"],
                "contract_status": dossier["contract"]["status"],
                "stats_source_id": dossier["stats"]["source_id"],
                "contract_source_id": dossier["contract"]["source_id"],
            }
        )
    candidates.sort(key=lambda item: item["player_id"])
    assignment = {
        "position": brief.position,
        "budget": brief.max_budget,
        "min_minutes": brief.min_minutes,
        "league": brief.league,
        "requirements": brief.requirements,
        "skill_version": skill.version,
        "candidates": candidates,
    }
    if set(assignment) != _ASSIGNMENT_KEYS:
        raise RuntimeError("поручение содержит лишние или пропущенные поля")
    return assignment


def accept_child(result: dict, known_ids: set[str], skill_version: str) -> tuple[bool, str]:
    """Родитель принимает handoff только от своего агента и только со своими фактами."""
    if result.get("author") != CHILD_AUTHOR:
        return False, "чужой автор"
    if result.get("status") != "completed":
        return False, "помощник не закончил сравнение"
    if result.get("skill_version") != skill_version:
        return False, "версия навыка не совпадает"
    ranking = result.get("ranking")
    if not isinstance(ranking, list) or not ranking:
        return False, "нет фактов сравнения"
    ids = {item.get("player_id") for item in ranking}
    if ids != set(known_ids):
        return False, "факты не совпадают с переданными досье"
    for item in ranking:
        if not item.get("stats_source_id") or not item.get("contract_source_id"):
            return False, "у кого-то из игроков нет источника"
    return True, "ok"


def run_child(assignment: dict, model, skill: Skill, trace: list) -> dict:
    """Запускает comparison-analyst с отдельным лимитом и одним инструментом."""
    prompt = (
        "Ты помощник по сравнению игроков. Сначала вызови read_comparison_rubric "
        "с аргументом section ровно ranking. Других инструментов у тебя нет. "
        "Игроков не ищи и отчёт не сохраняй.\n\n"
        f"{skill.body}"
    )
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content=json.dumps(assignment, ensure_ascii=False)),
    ]
    model_calls = 0
    tool_calls = 0
    tools_called: list[str] = []
    rubric_text = None
    commentary = ""

    while model_calls < CHILD_MAX_MODEL_CALLS and rubric_text is None:
        response = model.invoke(messages)
        model_calls += 1
        messages.append(response)
        trace_event(trace, {"kind": "model", "agent": "comparison-analyst"})
        calls = getattr(response, "tool_calls", None) or []
        if not calls:
            return _failed(assignment, skill, model_calls, tool_calls, tools_called, "дочерний агент не прочитал рубрику")
        call = normalize_call(calls[0])
        gate = gate_child_call(call)
        trace_event(
            trace,
            {
                "kind": "tool",
                "agent": "comparison-analyst",
                "tool": call.get("name"),
                "call_id": call.get("id") if isinstance(call.get("id"), str) else "",
                "status": gate.status,
                "attempt": 1,
                "cache_hit": False,
            },
        )
        if gate.status != "ok":
            messages.append(to_tool_message(call, {"status": gate.status, "reason": gate.reason}))
            trace_event(
                trace,
                {
                    "kind": "child",
                    "agent": "comparison-analyst",
                    "status": "failed",
                    "reason": gate.reason,
                },
            )
            return _failed(assignment, skill, model_calls, tool_calls, tools_called, gate.reason)
        rubric_text = skill.reference("rubric.md")
        if "ФОРМУЛА" not in rubric_text:
            return _failed(assignment, skill, model_calls, tool_calls, tools_called, "в рубрике нет формулы")
        tool_calls += 1
        tools_called.append("read_comparison_rubric")
        messages.append(
            to_tool_message(
                call,
                {"status": "ok", "reason": "рубрика прочитана", "data": {"marker": "ФОРМУЛА"}},
            )
        )

    if rubric_text is None:
        return _failed(assignment, skill, model_calls, tool_calls, tools_called, "исчерпан бюджет дочернего агента")

    if model_calls < CHILD_MAX_MODEL_CALLS:
        response = model.invoke(messages)
        model_calls += 1
        trace_event(trace, {"kind": "model", "agent": "comparison-analyst"})
        if not (getattr(response, "tool_calls", None) or []):
            content = response.content
            commentary = content if isinstance(content, str) else ""

    ranking = apply_rubric(assignment["candidates"])
    trace_event(
        trace,
        {
            "kind": "child",
            "agent": CHILD_AUTHOR,
            "status": "completed",
            "skill_version": skill.version,
        },
    )
    return {
        "author": CHILD_AUTHOR,
        "status": "completed",
        "skill_version": skill.version,
        "ranking": ranking,
        "assignment": assignment,
        "tools_called": tools_called,
        "model_calls": model_calls,
        "tool_calls": tool_calls,
        "commentary": sanitize_text(commentary)[:500],
        "reason": "ok",
    }


def _failed(assignment, skill, model_calls, tool_calls, tools_called, reason: str) -> dict:
    return {
        "author": CHILD_AUTHOR,
        "status": "failed",
        "skill_version": skill.version,
        "ranking": [],
        "assignment": assignment,
        "tools_called": tools_called,
        "model_calls": model_calls,
        "tool_calls": tool_calls,
        "commentary": "",
        "reason": reason,
    }
