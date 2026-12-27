"""Повтор безопасного чтения и кэш только успешных результатов."""

import json
import time
from collections import namedtuple
from copy import deepcopy

from scout_agent.errors import TransientError

ToolReadResult = namedtuple(
    "ToolReadResult",
    ("value", "attempts", "cache_hit", "backoff_delays"),
)


def is_successful_read(value) -> bool:
    """Успешным считается словарь без явной ошибки, включая ответ «игрок не найден»."""
    return isinstance(value, dict) and value.get("status") != "error"


def read_with_retry_cache(
    tool_name,
    arguments,
    execute,
    cache,
    *,
    max_attempts=2,
    base_delay=0.01,
    sleep_fn=time.sleep,
    on_retry=None,
):
    """Читает данные с ограниченными повторами и точным кэшем.

    Ключ кэша — имя инструмента и аргументы. Неуспешные попытки не сохраняются.
    max_attempts включает первую попытку. on_retry получает номер неудачной попытки.
    """
    if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts < 1:
        raise ValueError("max_attempts должен быть положительным целым числом")

    cache_key = json.dumps(
        {"tool": tool_name, "arguments": arguments},
        sort_keys=True,
        ensure_ascii=False,
    )
    if cache_key in cache:
        return ToolReadResult(deepcopy(cache[cache_key]), 0, True, ())

    delays = []
    for attempt in range(1, max_attempts + 1):
        try:
            value = execute(arguments)
            if is_successful_read(value):
                cache[cache_key] = deepcopy(value)
            return ToolReadResult(value, attempt, False, tuple(delays))
        except TransientError:
            if attempt == max_attempts:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            delays.append(delay)
            if on_retry is not None:
                on_retry(attempt, delay)
            sleep_fn(delay)
    raise AssertionError("недостижимая ветка повтора")
