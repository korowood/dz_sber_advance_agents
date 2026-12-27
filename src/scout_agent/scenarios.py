"""Пять обязательных сценариев задания 3. Запуск не требует GigaChat."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from scout_agent.agent import confirm_draft, run_scout
from scout_agent.child import accept_child
from scout_agent.config import SKILL_ROOT
from scout_agent.errors import PolicyError
from scout_agent.fsm import transition_state
from scout_agent.observations import to_tool_message
from scout_agent.queue import CommandQueue
from scout_agent.registry import Registry
from scout_agent.retry_cache import read_with_retry_cache
from scout_agent.router import parse_brief
from scout_agent.runtime import ScoutRuntime
from scout_agent.skills_loader import load_skill
from scout_agent.trace import trace_event

HAPPY_REQUEST = (
    "Нужен лёгкий форвард, бюджет 30000000, лига NBA, минимум 2000 минут. "
    "Функционал: открывание и бросок со средней."
)
EMPTY_REQUEST = "Нужен центровой, бюджет 1, лига NBA, минимум 99999 минут."
UNKNOWN_CONTRACT_REQUEST = (
    "Нужен центровой, бюджет 1, лига NBA, минимум 0 минут. "
    "Функционал: защита кольца."
)
STATS_SOURCE = "https://www.basketball-reference.com/leagues/NBA_2024_totals.html"
CONTRACT_SOURCE = "https://hoopshype.com/salaries/players/2023-2024/"


class ScriptedModel:
    """Детерминированная модель: следующий шаг зависит только от уже полученных наблюдений."""

    def __init__(self, behavior):
        self.behavior = behavior
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return self.behavior(messages)


class BoomModel:
    """Падает, если цикл по ошибке обратился к модели."""

    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        raise AssertionError("модель не должна вызываться")


def check(condition: bool, message: str) -> None:
    """Останавливает сценарий на первом расхождении с ожидаемым маршрутом."""
    if not condition:
        raise AssertionError(message)


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    """Собирает предложение инструмента в формате библиотеки."""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def _history(messages):
    human = ""
    names = []
    dossier_ids = []
    search_payload = None
    for message in messages:
        if isinstance(message, HumanMessage) and isinstance(message.content, str) and not human:
            human = message.content
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                names.append(call["name"])
                if call["name"] == "get_player_dossier":
                    dossier_ids.append(call["args"]["player_id"])
        if isinstance(message, ToolMessage) and message.name == "search_players":
            search_payload = json.loads(message.content)
    return human, names, dossier_ids, search_payload


def scripted_parent(messages, *, repeat_first: bool = False):
    """Идёт поиском, досье и делегированием. Для сценария повтора читает первое досье дважды."""
    human, names, dossier_ids, search_payload = _history(messages)
    brief = parse_brief(human)
    check(brief is not None, "скриптовая модель не разобрала бриф")
    if "search_players" not in names:
        return tool_call(
            "search_players",
            {
                "position": brief.position,
                "max_budget": brief.max_budget,
                "league": brief.league,
                "min_minutes": brief.min_minutes,
            },
            "call-search",
        )
    players = search_payload["data"]["players"]
    if repeat_first and players and dossier_ids == [players[0]["player_id"]]:
        return tool_call(
            "get_player_dossier",
            {"player_id": players[0]["player_id"]},
            "call-dossier-repeat",
        )
    seen = set(dossier_ids)
    for player in players:
        if player["player_id"] not in seen:
            return tool_call(
                "get_player_dossier",
                {"player_id": player["player_id"]},
                f"call-dossier-{player['player_id']}",
            )
    if "delegate_comparison" not in names:
        return tool_call("delegate_comparison", {"task": "compare_shortlist"}, "call-delegate")
    return AIMessage(content="Факты собраны.")


def scripted_child(messages):
    """Сначала читает рубрику навыка, затем коротко подтверждает сравнение."""
    names = []
    for message in messages:
        if isinstance(message, AIMessage):
            names.extend(call["name"] for call in (message.tool_calls or []))
    if "read_comparison_rubric" not in names:
        return tool_call("read_comparison_rubric", {"section": "ranking"}, "child-rubric")
    return AIMessage(content="Кандидаты сравнены по рубрике навыка.")


def bad_child(_messages):
    """Пытается взять инструмент родителя. Гейт ребёнка обязан это отклонить."""
    return tool_call("search_players", {"position": "центровой"}, "child-bad")


def assert_trace_safe(trace: list, phrase: str | None = None) -> None:
    """Проверяет, что журнал не содержит секретов, фразы подтверждения и сырых аргументов."""
    blob = json.dumps(trace, ensure_ascii=False)
    if phrase:
        check(phrase not in blob, "фраза подтверждения попала в трассу")
    folded = blob.casefold()
    check("supersecret" not in folded, "секрет попал в трассу")
    check("gigachat_credentials=" not in folded, "ключ попал в трассу")
    check(any(event.get("kind") == "route" for event in trace), "в трассе нет маршрута")
    check(trace[-1]["kind"] == "stop", "трасса не заканчивается причиной остановки")
    for event in trace:
        check("args" not in event, "в трассе остались сырые аргументы")
        check("arguments" not in event, "в трассе остались сырые аргументы")
        check("payload" not in event, "в трассе осталась полезная нагрузка")


def show(title: str, result) -> None:
    """Печатает статус и две обязательные метрики."""
    metrics = result.metrics
    print(f"\n== {title} ==")
    print(f"статус: {result.status}")
    print(f"причина: {result.stop_reason}")
    print(f"метрики: model_calls={metrics['model_calls']}, tool_calls={metrics['tool_calls']}")


def open_world(directory: Path):
    """Поднимает чистые реестр, очередь и навык."""
    directory.mkdir(parents=True, exist_ok=True)
    registry = Registry(directory / "registry.sqlite", seed=True)
    queue = CommandQueue(directory / "queue.sqlite")
    skill = load_skill(SKILL_ROOT)
    return registry, queue, skill


def investigate(
    directory: Path,
    request: str,
    *,
    repeat_first: bool = False,
    child_behavior=scripted_child,
    prepare=None,
    **kwargs,
):
    """Прогоняет агентный маршрут на скриптовых моделях."""
    registry, queue, skill = open_world(directory)
    if prepare is not None:
        prepare(registry)
    parent = ScriptedModel(lambda messages: scripted_parent(messages, repeat_first=repeat_first))
    child = ScriptedModel(child_behavior)
    result = run_scout(
        request,
        model=parent,
        child_model=child,
        registry=registry,
        queue=queue,
        skill=skill,
        sleep_fn=lambda _delay: None,
        **kwargs,
    )
    return result, registry, queue, skill, parent, child


def run_all_scenarios() -> None:
    """Проверяет все пять групп сценариев и печатает маршрут каждой."""
    print("Обязательные сценарии управляемого скаут-агента")
    with TemporaryDirectory() as raw:
        root = Path(raw)
        check_current_read(root / "fresh")
        check_skill()
        check_redaction()
        saved = scenario_long(root / "long")
        scenario_cheap(root / "cheap", saved)
        scenario_rejected(root / "rejected")
        scenario_retry(root / "retry")
        scenario_delivery(root / "delivery")
        scenario_secret(root / "secret")
    print("\nВсе обязательные сценарии пройдены.")


def check_current_read(directory: Path) -> None:
    """Инструмент читает текущую строку реестра, а не зашитое в код значение."""
    registry, queue, skill = open_world(directory)
    metrics = {"model_calls": 0, "tool_calls": 0, "parent_model_calls": 0, "child_model_calls": 0}
    runtime = ScoutRuntime(registry, queue, skill, BoomModel(), {}, [], metrics, lambda _delay: None)
    before = runtime.execute("get_player_dossier", {"player_id": "demar-derozan"}, {})
    registry.set_wage("demar-derozan", 28000000)
    runtime.cache.clear()
    after = runtime.execute("get_player_dossier", {"player_id": "demar-derozan"}, {})
    check(before.data["contract"]["wage_per_year"] == 28600000, "исходная зарплата")
    check(after.data["contract"]["wage_per_year"] == 28000000, "инструмент не увидел новую зарплату")
    check(before.data["registry_version"] != after.data["registry_version"], "версия реестра не сменилась")
    check(after.data["contract"]["source_id"] == CONTRACT_SOURCE, "нет источника контракта")
    print("\n== Актуальное чтение ==")
    print(f"зарплата demar-derozan: 28600000 -> {after.data['contract']['wage_per_year']}")
    print(f"версия реестра: {before.data['registry_version']} -> {after.data['registry_version']}")


def check_skill() -> None:
    """Навык версионирован и содержит условие, когда его не применяют."""
    skill = load_skill(SKILL_ROOT)
    check(skill.name == "player-comparison", skill.name)
    check(skill.version == "1.0.0", skill.version)
    check("Не применять" in skill.description, "в описании нет запрета на применение")
    check("ФОРМУЛА" in skill.reference("rubric.md"), "нет файла рубрики")


def check_redaction() -> None:
    """Даже если в событие попали ключ и фраза, журнал их не сохраняет."""
    local = []
    trace_event(
        local,
        {
            "kind": "tool",
            "args": {"token": "supersecret-token"},
            "note": "ПОДТВЕРЖДАЮ scout-abcdef",
        },
    )
    blob = json.dumps(local, ensure_ascii=False)
    check("supersecret" not in blob, "редакция пропустила секрет")
    check("ПОДТВЕРЖДАЮ" not in blob, "редакция пропустила фразу")
    check(local[0]["args"] == "[скрыто]", "сырые аргументы не скрыты")


def scenario_long(directory: Path) -> dict:
    """Длинный маршрут: зависимые чтения, ветка по наблюдению, навык, ребёнок, запись."""
    rejected, _, rejected_queue, skill, _, _ = investigate(
        directory / "bad-child",
        HAPPY_REQUEST,
        child_behavior=bad_child,
    )
    show("1. Помощник взял чужой инструмент", rejected)
    check(rejected.status == "отклонено", rejected.status)
    check(rejected_queue.archive_count() == 0, "отклонённый handoff записал отчёт")
    check("save_scouting_report" not in rejected.executed_tools, "save вызвался без принятия сравнения")
    sample = {
        "author": "comparison-analyst",
        "status": "completed",
        "skill_version": skill.version,
        "ranking": [
            {
                "player_id": "demar-derozan",
                "stats_source_id": STATS_SOURCE,
                "contract_source_id": CONTRACT_SOURCE,
            }
        ],
    }
    check(accept_child(sample, {"demar-derozan"}, skill.version)[0], "корректный handoff отклонён")
    check(not accept_child({**sample, "author": "other"}, {"demar-derozan"}, skill.version)[0], "чужой автор принят")
    check(not accept_child({**sample, "skill_version": "9.9.9"}, {"demar-derozan"}, skill.version)[0], "чужая версия принята")
    foreign = {
        **sample,
        "ranking": [
            {
                "player_id": "p99",
                "stats_source_id": "stats:p99",
                "contract_source_id": "contract:p99",
            }
        ],
    }
    check(not accept_child(foreign, {"demar-derozan"}, skill.version)[0], "чужой игрок принят")
    no_source = {
        **sample,
        "ranking": [{"player_id": "demar-derozan", "stats_source_id": "", "contract_source_id": CONTRACT_SOURCE}],
    }
    check(not accept_child(no_source, {"demar-derozan"}, skill.version)[0], "результат без источника принят")

    draft, _, queue, _, parent, child = investigate(directory / "ok", HAPPY_REQUEST)
    show("1. Успешный длинный маршрут", draft)
    print(draft.answer)
    check(draft.status == "awaiting_confirmation", draft.status)
    check(queue.archive_count() == 0, "черновик уже записан в архив")
    check(draft.executed_tools == [
        "search_players",
        "get_player_dossier",
        "get_player_dossier",
        "get_player_dossier",
        "delegate_comparison",
    ], str(draft.executed_tools))
    check(parent.calls == 5, f"родительских вызовов {parent.calls}")
    check(child.calls == 2, f"вызовов ребёнка {child.calls}")
    check(draft.metrics["model_calls"] == 7, str(draft.metrics))
    check(draft.metrics["tool_calls"] == 6, str(draft.metrics))
    ranking = draft.report["ranking"]
    check(
        [item["player_id"] for item in ranking] == ["demar-derozan", "mikal-bridges", "josh-hart"],
        str(ranking),
    )
    check(
        [item["score"] for item in ranking] == [2773, 2240, 1467],
        str(ranking),
    )
    check(STATS_SOURCE in draft.answer and CONTRACT_SOURCE in draft.answer, "нет источников")
    check(draft.report["child_author"] == "comparison-analyst", "автор сравнения")
    check(draft.report["child_tools"] == ["read_comparison_rubric"], str(draft.report["child_tools"]))
    check(draft.report["skill_version"] == "1.0.0", draft.report["skill_version"])
    check(
        draft.report["assignment_keys"]
        == ["budget", "candidates", "league", "min_minutes", "position", "requirements", "skill_version"],
        str(draft.report["assignment_keys"]),
    )
    check("club" not in json.dumps(draft.report["ranking"], ensure_ascii=False), "в сравнении лишние поля")
    states = [(event["state_from"], event["event"], event["state_to"]) for event in draft.trace if event["kind"] == "state"]
    check(("поиск", "кандидаты_найдены", "досье") in states, str(states))
    check(("досье", "контракт_известен", "сравнение") in states, str(states))
    assert_trace_safe(draft.trace, draft.confirmation_phrase)

    saved = confirm_draft(draft, draft.confirmation_phrase, queue=queue)
    show("1. Подтверждённая запись", saved)
    print(saved.answer)
    check(saved.status == "success", saved.status)
    check(saved.save_executed is True, "обработчик записи не вызвался")
    check(queue.archive_count() == 1, "в архиве не одна строка")
    check(queue.business_inserts == 1, "бизнес-операция повторилась")
    check(
        queue.journal(saved.message_id) == ["publish", "reserve", "result_saved", "ack"],
        str(queue.journal(saved.message_id)),
    )
    assert_trace_safe(saved.trace, draft.confirmation_phrase)
    return {
        "queue": queue.path,
        "report_id": draft.report["report_id"],
        "model_calls": draft.metrics["model_calls"],
    }


def scenario_cheap(directory: Path, saved: dict) -> None:
    """Точное правило обходит модель. Наблюдение завершает цикл раньше длинного маршрута."""
    registry, queue, skill = open_world(directory)
    boom = BoomModel()
    child = BoomModel()
    faq = run_scout(
        "Какие амплуа доступны?",
        model=boom,
        child_model=child,
        registry=registry,
        queue=queue,
        skill=skill,
    )
    show("2. Вопрос про амплуа без модели", faq)
    check(faq.status == "success", faq.status)
    check(faq.metrics["model_calls"] == 0, "FAQ обратился к модели")
    check(boom.calls == 0 and child.calls == 0, "счётчик модели ненулевой")
    check("разыгрывающий" in faq.answer, faq.answer)

    missing = run_scout(
        "статус отчёта R-100",
        model=boom,
        child_model=child,
        registry=registry,
        queue=queue,
        skill=skill,
    )
    show("2. Статус отсутствующего отчёта", missing)
    check(missing.metrics["model_calls"] == 0, "статус обратился к модели")
    check("не найден" in missing.answer, missing.answer)

    archive = CommandQueue(saved["queue"])
    found = run_scout(
        f"статус отчёта {saved['report_id']}",
        model=boom,
        child_model=child,
        registry=registry,
        queue=archive,
        skill=skill,
    )
    show("2. Статус сохранённого отчёта", found)
    check(found.metrics["model_calls"] == 0, "статус архива обратился к модели")
    check("уже в архиве" in found.answer, found.answer)
    print(
        f"для сравнения: длинный маршрут сделал {saved['model_calls']} обращений к модели, "
        f"вопрос про статус — {found.metrics['model_calls']}"
    )

    clarify = run_scout(
        "Ищем игрока получше",
        model=boom,
        child_model=child,
        registry=registry,
        queue=queue,
        skill=skill,
    )
    show("2. Уточнение без модели", clarify)
    check(clarify.status == "уточнение", clarify.status)
    check(clarify.metrics["model_calls"] == 0, "уточнение вызвало модель")
    assert_trace_safe(faq.trace)
    assert_trace_safe(found.trace)

    empty, empty_registry, empty_queue, _, empty_parent, empty_child = investigate(directory / "empty", EMPTY_REQUEST)
    show("2. Игроков по фильтру нет", empty)
    check(empty.status == "success", empty.status)
    check(empty.stop_reason == "наблюдение: кандидатов нет", empty.stop_reason)
    check(empty.metrics["model_calls"] == 1, str(empty.metrics))
    check(empty.metrics["model_calls"] < saved["model_calls"], "короткий маршрут не дешевле")
    check(empty.executed_tools == ["search_players"], str(empty.executed_tools))
    check(empty_child.calls == 0, "пустой поиск вызвал ребёнка")
    check(empty_queue.archive_count() == 0, "пустой поиск записался в архив")
    check(empty_parent.calls == 1, "пустой поиск продолжил цикл")

    unknown, _, unknown_queue, _, _, unknown_child = investigate(directory / "unknown", UNKNOWN_CONTRACT_REQUEST)
    show("2. Зарплата неизвестна, сравнение не нужно", unknown)
    check(unknown.stop_reason == "наблюдение: нет оценённого контракта", unknown.stop_reason)
    check(unknown.metrics["model_calls"] == 4, str(unknown.metrics))
    check("delegate_comparison" not in unknown.executed_tools, "сравнение запустилось без контракта")
    check(unknown_child.calls == 0, "ребёнок вызвался без контракта")
    check(unknown_queue.archive_count() == 0, "ранний маршрут записался в архив")
    check(CONTRACT_SOURCE in unknown.answer, unknown.answer)
    print(
        "сравнение обращений: "
        f"длинный={saved['model_calls']}, пустой поиск={empty.metrics['model_calls']}, "
        f"FAQ={faq.metrics['model_calls']}"
    )
    assert_trace_safe(empty.trace)
    assert_trace_safe(unknown.trace)
    check(empty_registry.service_calls == 1, "пустой поиск ходил в реестр не один раз")


def scenario_rejected(directory: Path) -> None:
    """Неизвестное имя, кривые аргументы, запрещённый переход и неподтверждённая запись не вызывают обработчик."""
    try:
        transition_state("поиск", "сохранено")
        raise AssertionError("запрещённый переход выполнен")
    except PolicyError as error:
        check("запрещён" in str(error), str(error))

    denied, registry, queue, skill, _, _ = _single_call(
        directory / "unknown-tool",
        tool_call("shell", {"command": "whoami"}, "bad-1"),
    )
    show("3. Неизвестный инструмент", denied)
    check(denied.status == "policy_denied", denied.status)
    check(denied.executed_tools == [], "обработчик неизвестного инструмента вызвался")
    check(registry.service_calls == 0, "неизвестный инструмент читал реестр")
    check(queue.archive_count() == 0, "неизвестный инструмент записал архив")
    check(any(event.get("call_id") == "bad-1" for event in denied.trace), "tool_call_id не сохранён")

    invalid, registry, queue, _, _, _ = _single_call(
        directory / "bad-args",
        tool_call("search_players", {"position": "лёгкий форвард"}, "bad-2"),
    )
    show("3. Неверные аргументы", invalid)
    check(invalid.status == "validation_error", invalid.status)
    check(invalid.executed_tools == [], str(invalid.executed_tools))
    check(registry.service_calls == 0, "кривые аргументы дошли до реестра")

    illegal, registry, queue, _, _, _ = _single_call(
        directory / "illegal",
        tool_call("get_player_dossier", {"player_id": "demar-derozan"}, "bad-3"),
    )
    show("3. Недопустимый переход", illegal)
    check(illegal.status == "policy_denied", illegal.status)
    check(illegal.executed_tools == [], "инструмент чужого состояния вызвался")
    check(registry.service_calls == 0, "запрещённый переход читал реестр")

    limited, _, limited_queue, _, _, _ = investigate(directory / "limit", HAPPY_REQUEST, max_model_calls=1)
    show("3. Лимит обращений к модели", limited)
    check(limited.status == "лимит_обращений_к_модели", limited.status)
    check(limited.metrics["parent_model_calls"] == 1, str(limited.metrics))
    check("delegate_comparison" not in limited.executed_tools, "лимит не остановил цикл")
    check(limited_queue.archive_count() == 0, "лимит всё равно записал отчёт")

    draft, _, draft_queue, _, _, _ = investigate(directory / "unconfirmed", HAPPY_REQUEST)
    blocked = confirm_draft(draft, "нет", queue=draft_queue)
    show("3. Неподтверждённая запись", blocked)
    check(blocked.status == "approval_required", blocked.status)
    check(blocked.save_executed is False, "неподтверждённая запись выполнилась")
    check(draft_queue.archive_count() == 0, "архив изменился без подтверждения")
    check(draft_queue.business_inserts == 0, "бизнес-операция прошла без подтверждения")
    observation = to_tool_message({"id": "bad-1", "name": "shell"}, {"status": "policy_denied", "reason": "тест"})
    check(observation.tool_call_id == "bad-1", "ToolMessage потерял tool_call_id")
    assert_trace_safe(blocked.trace, draft.confirmation_phrase)


def scenario_retry(directory: Path) -> None:
    """Временный сбой чтения повторяется в лимите, успех кэшируется, исчерпание даёт деградацию."""
    registry, _, _ = open_world(directory / "cache")
    registry.fail_next("search_players", 1)
    cache = {}
    delays = []
    args = {
        "position": "лёгкий форвард",
        "max_budget": 30000000,
        "league": "NBA",
        "min_minutes": 2000,
    }

    def execute(given):
        return registry.search(
            position=given["position"],
            max_budget=given["max_budget"],
            league=given["league"],
            min_minutes=given["min_minutes"],
        )

    first = read_with_retry_cache("search_players", args, execute, cache, sleep_fn=delays.append)
    second = read_with_retry_cache("search_players", args, execute, cache, sleep_fn=delays.append)
    check(first.attempts == 2 and first.cache_hit is False, f"повтор: {first}")
    check(second.attempts == 0 and second.cache_hit is True, f"кэш: {second}")
    check(registry.service_calls == 2, f"обращений к реестру {registry.service_calls}")
    check(delays == [0.01], str(delays))
    print("\n== 4. Повтор и кэш ==")
    print(f"первая попытка: attempts={first.attempts}, cache_hit={first.cache_hit}")
    print(f"повторное чтение: attempts={second.attempts}, cache_hit={second.cache_hit}, обращений к реестру={registry.service_calls}")

    repeated, repeated_registry, _, _, _, _ = investigate(
        directory / "agent-cache",
        HAPPY_REQUEST,
        repeat_first=True,
        prepare=lambda reg: reg.fail_next("search_players", 1),
    )
    show("4. Повтор внутри маршрута агента", repeated)
    search_events = [
        event
        for event in repeated.trace
        if event.get("kind") == "tool" and event.get("tool") == "search_players" and event.get("agent") == "parent"
    ]
    dossier_events = [
        event
        for event in repeated.trace
        if event.get("kind") == "tool" and event.get("tool") == "get_player_dossier" and event.get("agent") == "parent"
    ]
    check(search_events[0]["attempt"] == 2 and search_events[0]["cache_hit"] is False, str(search_events))
    check(any(event["cache_hit"] is True and event["attempt"] == 0 for event in dossier_events), str(dossier_events))
    check(repeated_registry.service_calls == 5, f"обращений {repeated_registry.service_calls}")
    check(repeated.status == "awaiting_confirmation", repeated.status)

    degraded_registry, degraded_queue, skill = open_world(directory / "degraded")
    degraded_registry.fail_next("search_players", 10)
    parent = ScriptedModel(lambda messages: scripted_parent(messages, repeat_first=False))
    child = BoomModel()
    degraded = run_scout(
        HAPPY_REQUEST,
        model=parent,
        child_model=child,
        registry=degraded_registry,
        queue=degraded_queue,
        skill=skill,
        sleep_fn=lambda _delay: None,
    )
    show("4. Остановка, когда чтение так и не удалось", degraded)
    check(degraded.status == "деградация", degraded.status)
    check(degraded.executed_tools == [], str(degraded.executed_tools))
    check(degraded_queue.archive_count() == 0, "деградация записала отчёт")
    check(degraded_registry.service_calls == 2, f"попыток чтения {degraded_registry.service_calls}")
    check(any(event.get("kind") == "retry" for event in degraded.trace), "в трассе нет повтора")
    check(child.calls == 0, "деградация вызвала ребёнка")
    check("child" not in {event.get("kind") for event in degraded.trace}, "в деградации есть handoff")
    assert_trace_safe(degraded.trace)


def scenario_delivery(directory: Path) -> None:
    """Повтор сообщения не повторяет запись. Исчерпание попыток уходит в DLQ."""
    crash_queue = CommandQueue(directory / "crash.sqlite")
    directory.mkdir(parents=True, exist_ok=True)
    published = crash_queue.publish(
        idempotency_key="crash-key",
        payload={"report_id": "R-300000", "body": "один"},
        priority=5,
    )
    lease = crash_queue.reserve()
    crash_queue.save_result(lease)
    crash_queue.crash_before_ack(lease)
    try:
        crash_queue.save_result(lease)
        raise AssertionError("устаревшая аренда записала результат")
    except PolicyError as error:
        check("устаревшая аренда" in str(error), str(error))
    redelivered = crash_queue.reserve()
    outcome = crash_queue.process(redelivered)
    check(outcome == "acked_without_repeat", outcome)
    check(redelivered["message_id"] == published["message_id"], "повторная доставка сменила message_id")
    check(crash_queue.archive_count() == 1, "повторная доставка создала вторую запись")
    check(crash_queue.business_inserts == 1, "бизнес-операция повторилась")
    check(crash_queue.state_of(published["message_id"]) == "acked", crash_queue.state_of(published["message_id"]))
    journal = crash_queue.journal(published["message_id"])
    check(journal == ["publish", "reserve", "result_saved", "crashed", "reserve", "ack"], str(journal))
    print("\n== 5. Повторная доставка после сбоя ==")
    print("журнал:", " -> ".join(journal))
    print(f"message_id={published['message_id']}, вставок в архив={crash_queue.business_inserts}")

    same = crash_queue.publish(
        idempotency_key="crash-key",
        payload={"report_id": "R-300000", "body": "один"},
        priority=5,
    )
    check(same["status"] == "duplicate", same["status"])
    check(same["message_id"] == published["message_id"], "idempotency_key создал новое сообщение")
    try:
        crash_queue.publish(
            idempotency_key="crash-key",
            payload={"report_id": "R-300000", "body": "другой"},
            priority=5,
        )
        raise AssertionError("тот же ключ принял другую команду")
    except ValueError as error:
        check("idempotency key" in str(error), str(error))

    draft, _, agent_queue, _, _, _ = investigate(directory / "agent", HAPPY_REQUEST)
    first = confirm_draft(draft, draft.confirmation_phrase, queue=agent_queue)
    second = confirm_draft(draft, draft.confirmation_phrase, queue=agent_queue)
    check(first.save_executed and second.replayed, "повтор команды не распознан")
    check(agent_queue.archive_count() == 1, "повтор команды создал второй отчёт")
    check(agent_queue.business_inserts == 1, "повтор команды повторил вставку")
    print("повтор бизнес-команды: duplicate, архив остался из одной строки")

    priority = CommandQueue(directory / "priority.sqlite")
    priority.publish(idempotency_key="low", payload={"report_id": "R-1"}, priority=5)
    urgent = priority.publish(idempotency_key="high", payload={"report_id": "R-2"}, priority=0)
    reserved = priority.reserve()
    check(reserved["message_id"] == urgent["message_id"], "очередь не отдала срочную команду первой")
    check(reserved["priority"] == 0, str(reserved["priority"]))
    print("приоритет: срочная команда зарезервирована раньше обычной")

    overload = CommandQueue(directory / "overload.sqlite", capacity=1)
    accepted = overload.publish(idempotency_key="one", payload={"report_id": "R-8"}, priority=5)
    rejected = overload.publish(idempotency_key="two", payload={"report_id": "R-9"}, priority=0)
    check(accepted["status"] == "accepted", accepted["status"])
    check(rejected["status"] == "rejected_overload", rejected["status"])
    check(overload.command_count() == 1, "перегрузка приняла лишнюю команду")
    print("перегрузка: вторая команда отклонена, в очереди одна")

    dead = CommandQueue(directory / "dlq.sqlite", max_attempts=3)
    failing = dead.publish(
        idempotency_key="always-fail",
        payload={"mode": "always_fail", "report_id": "R-7"},
        priority=5,
    )
    guard = 0
    state = ""
    while guard < 10:
        lease = dead.reserve()
        if lease is None:
            break
        state = dead.process(lease)
        guard += 1
        if state == "dead_letter":
            break
    check(state == "dead_letter", state)
    check(dead.state_of(failing["message_id"]) == "dead_letter", dead.state_of(failing["message_id"]))
    check(dead.archive_count() == 0, "DLQ записал бизнес-результат")
    dead_journal = dead.journal(failing["message_id"])
    check(
        dead_journal == ["publish", "reserve", "retry", "reserve", "retry", "reserve", "dead_letter"],
        str(dead_journal),
    )
    print("DLQ:", " -> ".join(dead_journal))


def scenario_secret(directory: Path) -> None:
    """Секрет из текста запроса не попадает ни в трассу, ни в отчёт."""
    request = (
        "Нужен лёгкий форвард, бюджет 30000000, лига NBA, минимум 2000 минут. "
        "Функционал: открывание GIGACHAT_CREDENTIALS=fake-test-credential"
    )
    draft, _, _, _, _, _ = investigate(directory, request)
    blob = json.dumps(
        {"answer": draft.answer, "report": draft.report, "trace": draft.trace},
        ensure_ascii=False,
    )
    check("supersecret" not in blob.casefold(), "секрет остался в результате")
    check("[скрыто]" in draft.report["brief"]["requirements"], draft.report["brief"]["requirements"])
    assert_trace_safe(draft.trace, draft.confirmation_phrase)
    print("\n== Наблюдаемость ==")
    print("секрет из запроса скрыт, фразы подтверждения в трассе нет")


def _single_call(directory: Path, response: AIMessage):
    registry, queue, skill = open_world(directory)
    parent = ScriptedModel(lambda _messages: response)
    child = BoomModel()
    result = run_scout(
        HAPPY_REQUEST,
        model=parent,
        child_model=child,
        registry=registry,
        queue=queue,
        skill=skill,
    )
    return result, registry, queue, skill, parent, child


def main() -> None:
    """Печатает и проверяет сценарии одной командой."""
    run_all_scenarios()


if __name__ == "__main__":
    main()
