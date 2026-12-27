"""Управляемый цикл: модель предлагает шаг, код проверяет его и выбирает маршрут."""

import hashlib
import json
import time

from langchain_core.messages import HumanMessage, SystemMessage

from scout_agent.child import accept_child
from scout_agent.config import PARENT_MAX_MODEL_CALLS, PARENT_MAX_STEPS
from scout_agent.errors import PolicyError, TransientError
from scout_agent.fsm import transition_state
from scout_agent.gate import TOOL_BY_STATE, gate_tool_call, normalize_call
from scout_agent.models import Brief, RunResult
from scout_agent.observations import to_tool_message
from scout_agent.router import route_request
from scout_agent.runtime import ScoutRuntime
from scout_agent.trace import trace_event


def run_scout(
    request: str,
    *,
    model,
    child_model,
    registry,
    queue,
    skill,
    cache: dict | None = None,
    sleep_fn=time.sleep,
    max_model_calls: int = PARENT_MAX_MODEL_CALLS,
    max_steps: int = PARENT_MAX_STEPS,
) -> RunResult:
    """Принимает запрос менеджера и возвращает черновик, короткий ответ или причину остановки."""
    if type(max_model_calls) is not int or max_model_calls < 1:
        raise ValueError("max_model_calls должен быть положительным целым числом")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps должен быть положительным целым числом")

    trace: list = []
    metrics = {
        "model_calls": 0,
        "tool_calls": 0,
        "parent_model_calls": 0,
        "child_model_calls": 0,
    }
    decision = route_request(request, find_report=queue.find_report)
    trace_event(trace, {"kind": "route", "route": decision.route, "label": decision.label})
    if decision.route != "agent":
        state_to = "уточнение" if decision.route == "clarify" else "завершено"
        trace_event(trace, {"kind": "state", "state_from": "вход", "state_to": state_to, "event": decision.label})
        reason = "точный маршрут без модели" if decision.route == "deterministic" else "не хватает амплуа или бюджета"
        trace_event(trace, {"kind": "stop", "stop_reason": reason})
        return RunResult(
            status="уточнение" if decision.route == "clarify" else "success",
            answer=decision.answer or "",
            route=decision.route,
            metrics=metrics,
            trace=trace,
            stop_reason=reason,
        )

    brief = decision.brief
    assert brief is not None
    state = transition_state("вход", "бриф_принят")
    trace_event(trace, {"kind": "state", "state_from": "вход", "state_to": state, "event": "бриф_принят"})
    cache = {} if cache is None else cache
    runtime = ScoutRuntime(
        registry=registry,
        queue=queue,
        skill=skill,
        child_model=child_model,
        cache=cache,
        trace=trace,
        metrics=metrics,
        sleep_fn=sleep_fn,
    )
    context = {"brief": brief, "dossiers": {}, "pending": [], "search": None}
    messages = [SystemMessage(content=_prompt(brief, state, context)), HumanMessage(content=request)]
    steps = 0

    while True:
        if metrics["parent_model_calls"] >= max_model_calls:
            return _finish(
                status="лимит_обращений_к_модели",
                answer="Я остановился: лимит обращений к модели исчерпан.",
                route="agent",
                metrics=metrics,
                trace=trace,
                stop_reason="исчерпан лимит обращений к модели",
                executed=runtime.executed,
            )
        if steps >= max_steps:
            return _finish(
                status="лимит_шагов",
                answer="Я остановился: лимит шагов исчерпан.",
                route="agent",
                metrics=metrics,
                trace=trace,
                stop_reason="исчерпан лимит шагов",
                executed=runtime.executed,
            )
        steps += 1
        messages[0] = SystemMessage(content=_prompt(brief, state, context))
        response = model.invoke(messages)
        metrics["parent_model_calls"] += 1
        metrics["model_calls"] += 1
        messages.append(response)
        trace_event(trace, {"kind": "model", "agent": "parent"})
        calls = getattr(response, "tool_calls", None) or []
        if not calls:
            return _finish(
                status="отклонено",
                answer="Модель закончила, не собрав факты по игрокам.",
                route="agent",
                metrics=metrics,
                trace=trace,
                stop_reason="модель завершила цикл без инструмента",
                executed=runtime.executed,
            )

        for raw in calls:
            call = normalize_call(raw)
            gate = gate_tool_call(call, state=state, approved=False)
            if gate.status != "ok":
                messages.append(to_tool_message(call, {"status": gate.status, "reason": gate.reason}))
                _trace_tool(trace, call, gate.status, 0, False)
                return _finish(
                    status=gate.status,
                    answer=f"Этот шаг я не выполнил: {gate.reason}.",
                    route="agent",
                    metrics=metrics,
                    trace=trace,
                    stop_reason=gate.reason,
                    executed=runtime.executed,
                )
            try:
                outcome = runtime.execute(call["name"], call["args"], context)
            except TransientError:
                messages.append(
                    to_tool_message(
                        call,
                        {"status": "degraded", "reason": "исчерпаны попытки безопасного чтения"},
                    )
                )
                _trace_tool(trace, call, "degraded", READ_ATTEMPTS_EXHAUSTED, False)
                state = _move(state, "чтение_сорвалось", trace)
                return _finish(
                    status="деградация",
                    answer="Реестр сейчас не отвечает. Черновик я не собрал и в архив ничего не писал.",
                    route="agent",
                    metrics=metrics,
                    trace=trace,
                    stop_reason="исчерпаны попытки безопасного чтения",
                    executed=runtime.executed,
                )
            messages.append(
                to_tool_message(
                    call,
                    {"status": "ok", "reason": "вызов разрешён", "data": _observation_data(call["name"], outcome.data)},
                )
            )
            metrics["tool_calls"] += 1
            _trace_tool(trace, call, "ok", outcome.attempts, outcome.cache_hit)
            halted, state = _consume(
                call["name"],
                outcome.data,
                state,
                context,
                brief,
                skill,
                metrics,
                trace,
                runtime.executed,
            )
            if halted is not None:
                return halted


def confirm_draft(result: RunResult, phrase: str, *, queue, sleep_fn=time.sleep) -> RunResult:
    """Проводит внешний эффект через гейт и очередь только при точной фразе."""
    if result.status != "awaiting_confirmation" or result.report is None:
        raise ValueError("подтверждать можно только готовый черновик")
    report = result.report
    call = {
        "name": "save_scouting_report",
        "args": {
            "report_id": report["report_id"],
            "idempotency_key": report["idempotency_key"],
            "summary": report["summary"],
        },
        "id": "confirm-save",
        "type": "tool_call",
    }
    approved = phrase == result.confirmation_phrase
    gate = gate_tool_call(
        call,
        state="ожидание_подтверждения",
        approved=approved,
        expected_save={
            "report_id": report["report_id"],
            "idempotency_key": report["idempotency_key"],
        },
    )
    trace = list(result.trace)
    metrics = dict(result.metrics)
    if gate.status != "ok":
        _trace_tool(trace, call, gate.status, 0, False)
        state = _move("ожидание_подтверждения", "не_подтверждено", trace)
        return _finish(
            status=gate.status,
            answer="Я не записал отчёт: фраза не совпала с той, что в черновике.",
            route=result.route,
            metrics=metrics,
            trace=trace,
            stop_reason=gate.reason,
            executed=list(result.executed_tools),
            report=report,
            idempotency_key=result.idempotency_key,
        )

    runtime = ScoutRuntime(
        registry=None,
        queue=queue,
        skill=None,
        child_model=None,
        cache={},
        trace=trace,
        metrics=metrics,
        sleep_fn=sleep_fn,
    )
    outcome = runtime.execute(call["name"], call["args"], {"report": report})
    metrics["tool_calls"] += 1
    _trace_tool(trace, call, "ok", 1, False)
    for kind in outcome.data["journal"]:
        trace_event(trace, {"kind": "queue", "queue_event": kind, "message_id": outcome.data["message_id"]})
    state = _move("ожидание_подтверждения", "подтверждено", trace)
    _move(state, "сохранено", trace)
    saved = outcome.data["report_id"]
    replayed = bool(outcome.data["replayed"])
    answer = f"Я сохранил отчёт {saved} в архиве."
    if replayed:
        answer = f"Отчёт {saved} уже лежал в архиве, второй раз я его не записал."
    return _finish(
        status="success",
        answer=answer,
        route=result.route,
        metrics=metrics,
        trace=trace,
        stop_reason="отчёт сохранён",
        executed=list(result.executed_tools) + runtime.executed,
        report=report,
        idempotency_key=result.idempotency_key,
        message_id=outcome.data["message_id"],
        save_executed=True,
        replayed=replayed,
    )


def _consume(name, data, state, context, brief, skill, metrics, trace, executed):
    if name == "search_players":
        players = data["players"]
        context["search"] = data
        context["pending"] = [item["player_id"] for item in players]
        event = "кандидаты_найдены" if players else "кандидатов_нет"
        state = _move(state, event, trace)
        if event == "кандидатов_нет":
            budget = f"{brief.max_budget:,}".replace(",", " ")
            minutes = f"{brief.min_minutes:,}".replace(",", " ")
            answer = (
                f"В реестре {data['registry_version']} нет игроков "
                f"на амплуа «{brief.position}» в NBA "
                f"с зарплатой до {budget} долларов и минимум {minutes} минут. "
                "Сравнивать и сохранять отчёт я не стал."
            )
            return (
                _finish(
                    status="success",
                    answer=answer,
                    route="agent",
                    metrics=metrics,
                    trace=trace,
                    stop_reason="наблюдение: кандидатов нет",
                    executed=executed,
                ),
                state,
            )
        return None, state

    if name == "get_player_dossier":
        context["dossiers"][data.get("player_id")] = data
        player_id = data.get("player_id")
        if player_id in context["pending"]:
            context["pending"].remove(player_id)
        if context["pending"]:
            state = _move(state, "нужно_ещё_досье", trace)
            return None, state
        known = [
            item
            for item in context["dossiers"].values()
            if item.get("status") == "found" and item.get("contract", {}).get("status") == "known"
        ]
        event = "контракт_известен" if known else "контракт_неизвестен"
        state = _move(state, event, trace)
        if event == "контракт_неизвестен":
            return (
                _finish(
                    status="success",
                    answer=_unknown_contract_answer(context["dossiers"]),
                    route="agent",
                    metrics=metrics,
                    trace=trace,
                    stop_reason="наблюдение: нет оценённого контракта",
                    executed=executed,
                ),
                state,
            )
        return None, state

    if name == "delegate_comparison":
        known_ids = {
            item["player_id"]
            for item in data.get("assignment", {}).get("candidates", [])
        }
        accepted, reason = accept_child(data, known_ids, skill.version)
        trace_event(
            trace,
            {
                "kind": "child",
                "agent": "parent",
                "status": "accepted" if accepted else "rejected",
                "reason": reason,
            },
        )
        if not accepted:
            state = _move(state, "сравнение_отклонено", trace)
            return (
                _finish(
                    status="отклонено",
                    answer=f"Сравнение не принял: {reason}.",
                    route="agent",
                    metrics=metrics,
                    trace=trace,
                    stop_reason=reason,
                    executed=executed,
                ),
                state,
            )
        state = _move(state, "сравнение_принято", trace)
        state = _move(state, "черновик_готов", trace)
        registry_version = next(
            (
                item["registry_version"]
                for item in context["dossiers"].values()
                if item.get("status") == "found"
            ),
            "unknown",
        )
        report = _build_report(brief, data, skill.version, registry_version)
        phrase = f"ПОДТВЕРЖДАЮ {report['idempotency_key']}"
        return (
            _finish(
                status="awaiting_confirmation",
                answer=_render_report(report, phrase),
                route="agent",
                metrics=metrics,
                trace=trace,
                stop_reason="ожидание точного подтверждения",
                executed=executed,
                report=report,
                confirmation_phrase=phrase,
                idempotency_key=report["idempotency_key"],
            ),
            state,
        )

    raise PolicyError(f"нет правила для результата {name}")


def _build_report(brief: Brief, child: dict, skill_version: str, registry_version: str) -> dict:
    ranking = child["ranking"]
    key = _idempotency_key(brief, [item["player_id"] for item in ranking], skill_version, registry_version)
    report_id = _report_id(key)
    sources = []
    for item in ranking:
        sources.append(
            {
                "fact": f"{item['name']}: минуты, очки и передачи",
                "source_id": item["stats_source_id"],
                "registry_version": registry_version,
            }
        )
        sources.append(
            {
                "fact": f"{item['name']}: контракт",
                "source_id": item["contract_source_id"],
                "registry_version": registry_version,
            }
        )
    return {
        "report_id": report_id,
        "idempotency_key": key,
        "summary": f"Короткий список: {brief.position}, бюджет {brief.max_budget}",
        "priority": brief.priority,
        "registry_version": registry_version,
        "skill_version": skill_version,
        "child_author": child["author"],
        "child_tools": list(child["tools_called"]),
        "assignment_keys": sorted(child["assignment"]),
        "brief": {
            "position": brief.position,
            "max_budget": brief.max_budget,
            "league": brief.league,
            "min_minutes": brief.min_minutes,
            "requirements": brief.requirements,
            "urgent": brief.urgent,
        },
        "ranking": ranking,
        "sources": sources,
    }


def _idempotency_key(brief: Brief, player_ids: list[str], skill_version: str, registry_version: str) -> str:
    payload = {
        "position": brief.position,
        "budget": brief.max_budget,
        "league": brief.league,
        "min_minutes": brief.min_minutes,
        "players": sorted(player_ids),
        "skill": skill_version,
        "registry": registry_version,
    }
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return f"scout-{digest[:16]}"


def _report_id(key: str) -> str:
    number = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 900000 + 100000
    return f"R-{number}"


def _render_report(report: dict, phrase: str) -> str:
    budget = f"{report['brief']['max_budget']:,}".replace(",", " ")
    lines = [
        f"Черновик отчёта {report['report_id']}.",
        f"Ищем: {report['brief']['position']}. По задаче: {report['brief']['requirements']}.",
        (
            f"Бюджет до {budget} долларов, лига {report['brief']['league']}. "
            f"Реестр {report['registry_version']}."
        ),
        "Как я их расставил:",
    ]
    for item in report["ranking"]:
        lines.append(
            f"{item['rank']}. {item['name']} — {item['score']} очков по рубрике."
        )
        lines.append(f"   Статистика: {item['stats_source_id']}")
        lines.append(f"   Контракт: {item['contract_source_id']}")
    lines.append("В архив я это пока не записал.")
    lines.append(f"Если порядок верный, ответьте фразой: {phrase}")
    return "\n".join(lines)


def _unknown_contract_answer(dossiers: dict) -> str:
    lines = ["У этих игроков в источнике нет зарплаты, поэтому сравнивать их и сохранять отчёт я не стал."]
    for dossier in dossiers.values():
        if dossier.get("status") != "found":
            continue
        lines.append(f"{dossier['name']}.")
        lines.append(f"Статистика: {dossier['stats']['source_id']}")
        lines.append(f"Контракт: {dossier['contract']['source_id']}")
    return "\n".join(lines)


def _prompt(brief: Brief, state: str, context: dict) -> str:
    allowed = TOOL_BY_STATE.get(state, "ни одного")
    text = (
        "Ты скаут баскетбольного клуба. Предложи один следующий инструмент и больше ничего не делай. "
        "Имя, аргументы и запись проверяет программа, не ты. "
        f"Сейчас разрешён только инструмент {allowed}. "
        f"Амплуа: {brief.position}. Бюджет: {brief.max_budget}. "
        f"Лига: {brief.league}. Минимум минут: {brief.min_minutes}."
    )
    if state == "поиск":
        return text + (
            " Вызови search_players ровно с этими значениями. "
            "Поля: position, max_budget, league, min_minutes. "
            "max_budget и min_minutes — целые числа."
        )
    if state == "досье":
        nxt = context["pending"][0] if context["pending"] else ""
        return text + f" Вызови get_player_dossier с player_id {nxt}."
    if state == "сравнение":
        return text + " Вызови delegate_comparison с task ровно compare_shortlist."
    return text


def _move(state: str, event: str, trace: list) -> str:
    nxt = transition_state(state, event)
    trace_event(trace, {"kind": "state", "state_from": state, "state_to": nxt, "event": event})
    return nxt


def _trace_tool(trace, call, status: str, attempts: int, cache_hit: bool) -> None:
    raw_id = call.get("id")
    trace_event(
        trace,
        {
            "kind": "tool",
            "agent": "parent",
            "tool": call.get("name") if isinstance(call.get("name"), str) else "unknown",
            "call_id": raw_id if isinstance(raw_id, str) else "",
            "status": status,
            "attempt": attempts,
            "cache_hit": cache_hit,
        },
    )


def _observation_data(name: str, data: dict) -> dict:
    if name != "delegate_comparison":
        return data
    return {
        "author": data.get("author"),
        "status": data.get("status"),
        "skill_version": data.get("skill_version"),
        "ranking": data.get("ranking"),
        "reason": data.get("reason"),
    }


def _finish(
    *,
    status: str,
    answer: str,
    route: str,
    metrics: dict,
    trace: list,
    stop_reason: str,
    executed: list,
    report: dict | None = None,
    confirmation_phrase: str | None = None,
    idempotency_key: str | None = None,
    message_id: str | None = None,
    save_executed: bool = False,
    replayed: bool = False,
) -> RunResult:
    trace_event(trace, {"kind": "stop", "stop_reason": stop_reason})
    return RunResult(
        status=status,
        answer=answer,
        route=route,
        metrics=dict(metrics),
        trace=trace,
        stop_reason=stop_reason,
        report=report,
        confirmation_phrase=confirmation_phrase,
        idempotency_key=idempotency_key,
        executed_tools=list(executed),
        message_id=message_id,
        save_executed=save_executed,
        replayed=replayed,
    )


READ_ATTEMPTS_EXHAUSTED = 2
