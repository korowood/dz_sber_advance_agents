"""Структуры запроса менеджера и результата запуска."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Brief:
    """Разобранный бриф: слоты уже отделены от свободного текста."""

    position: str
    max_budget: int
    league: str
    min_minutes: int
    urgent: bool
    requirements: str

    @property
    def priority(self) -> int:
        """0 — срочный бриф, 5 — обычный. Меньшее значение забирают раньше."""
        return 0 if self.urgent else 5


@dataclass
class RunResult:
    """Итог одного запуска: ответ менеджеру, метрики и безопасная трасса."""

    status: str
    answer: str
    route: str
    metrics: dict
    trace: list
    stop_reason: str
    report: dict | None = None
    confirmation_phrase: str | None = None
    idempotency_key: str | None = None
    executed_tools: list = field(default_factory=list)
    message_id: str | None = None
    save_executed: bool = False
    replayed: bool = False
