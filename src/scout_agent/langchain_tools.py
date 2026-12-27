"""Схемы инструментов, которые видит GigaChat. Исполняет их только гейт."""

from langchain.tools import tool


@tool
def search_players(position: str, max_budget: int, league: str, min_minutes: int) -> str:
    """Ищет в реестре NBA игроков нужного амплуа, с зарплатой не выше бюджета и с нужным числом минут."""
    raise RuntimeError("инструмент исполняется только через гейт агента")


@tool
def get_player_dossier(player_id: str) -> str:
    """Читает сезонную статистику и контракт одного игрока вместе со ссылками на источники."""
    raise RuntimeError("инструмент исполняется только через гейт агента")


@tool
def delegate_comparison(task: str) -> str:
    """Отдаёт короткий список помощнику для сравнения. В task можно передать только compare_shortlist."""
    raise RuntimeError("инструмент исполняется только через гейт агента")


@tool
def save_scouting_report(report_id: str, idempotency_key: str, summary: str) -> str:
    """Просит записать отчёт в архив. Без точной фразы менеджера запись не выполняется."""
    raise RuntimeError("инструмент исполняется только через гейт агента")


@tool
def read_comparison_rubric(section: str) -> str:
    """Читает раздел рубрики сравнения. В section можно передать только ranking."""
    raise RuntimeError("инструмент исполняется только через гейт дочернего агента")


PARENT_TOOLS = [search_players, get_player_dossier, delegate_comparison, save_scouting_report]
CHILD_TOOLS = [read_comparison_rubric]
