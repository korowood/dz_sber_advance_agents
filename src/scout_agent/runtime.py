"""Исполнение уже проверенного вызова. Гейт сюда не пускает отклонённое предложение."""

from typing import NamedTuple

from scout_agent.child import build_assignment, run_child
from scout_agent.config import READ_MAX_ATTEMPTS
from scout_agent.errors import PolicyError
from scout_agent.retry_cache import read_with_retry_cache
from scout_agent.trace import trace_event


class Executed(NamedTuple):
    """Результат обработчика и служебные признаки повтора."""

    data: dict
    attempts: int
    cache_hit: bool


class ScoutRuntime:
    """Реестр обработчиков. Вызывается только после статуса ok у гейта."""

    def __init__(self, registry, queue, skill, child_model, cache, trace, metrics, sleep_fn):
        self.registry = registry
        self.queue = queue
        self.skill = skill
        self.child_model = child_model
        self.cache = cache
        self.trace = trace
        self.metrics = metrics
        self.sleep_fn = sleep_fn
        self.executed: list[str] = []

    def execute(self, name: str, args: dict, context: dict) -> Executed:
        """Запускает разрешённую функцию. Имя сюда приходит уже из allowlist."""
        if name == "search_players":
            outcome = self._read(
                name,
                args,
                lambda given: self.registry.search(
                    position=given["position"],
                    max_budget=given["max_budget"],
                    league=given["league"],
                    min_minutes=given["min_minutes"],
                ),
            )
        elif name == "get_player_dossier":
            outcome = self._read(
                name,
                args,
                lambda given: self.registry.dossier(player_id=given["player_id"]),
            )
        elif name == "delegate_comparison":
            outcome = self._delegate(context)
        elif name == "save_scouting_report":
            outcome = self._save(args, context)
        else:
            raise PolicyError(f"нет обработчика {name}")
        self.executed.append(name)
        return outcome

    def _read(self, name: str, args: dict, fn) -> Executed:
        def on_retry(attempt: int, delay: float) -> None:
            trace_event(
                self.trace,
                {
                    "kind": "retry",
                    "agent": "parent",
                    "tool": name,
                    "attempt": attempt,
                    "delay": delay,
                },
            )

        outcome = read_with_retry_cache(
            name,
            args,
            fn,
            self.cache,
            max_attempts=READ_MAX_ATTEMPTS,
            sleep_fn=self.sleep_fn,
            on_retry=on_retry,
        )
        return Executed(outcome.value, outcome.attempts, outcome.cache_hit)

    def _delegate(self, context: dict) -> Executed:
        assignment = build_assignment(context["brief"], context["dossiers"], self.skill)
        child = run_child(assignment, self.child_model, self.skill, self.trace)
        self.metrics["model_calls"] += child["model_calls"]
        self.metrics["child_model_calls"] += child["model_calls"]
        self.metrics["tool_calls"] += child["tool_calls"]
        return Executed(child, 1, False)

    def _save(self, args: dict, context: dict) -> Executed:
        report = context["report"]
        published = self.queue.publish(
            idempotency_key=args["idempotency_key"],
            payload=report,
            priority=report["priority"],
        )
        if published["status"] == "rejected_overload":
            return Executed(
                {"status": "rejected_overload", "message_id": None, "replayed": False, "journal": []},
                1,
                False,
            )
        message_id = published["message_id"]
        if published["status"] == "duplicate" and published["state"] == "acked":
            return Executed(
                {
                    "status": "saved",
                    "message_id": message_id,
                    "report_id": report["report_id"],
                    "replayed": True,
                    "journal": self.queue.journal(message_id),
                },
                1,
                False,
            )
        lease = self.queue.reserve(message_id)
        if lease is None:
            raise PolicyError("не удалось зарезервировать опубликованную команду")
        self.queue.process(lease)
        return Executed(
            {
                "status": "saved",
                "message_id": message_id,
                "report_id": report["report_id"],
                "replayed": False,
                "journal": self.queue.journal(message_id),
            },
            1,
            False,
        )
