"""Безопасная трасса: секреты и сырые аргументы в события не попадают."""

import re

_SECRET_KEYS = (
    "credential",
    "authorization",
    "api_key",
    "token",
    "password",
    "secret",
    "confirmation",
    "phrase",
)
_SECRET_TEXT = re.compile(
    r"GIGACHAT_CREDENTIALS\s*=\s*\S+|Bearer\s+\S+|ПОДТВЕРЖДАЮ\s+\S+",
    flags=re.IGNORECASE,
)


def sanitize_text(text: str) -> str:
    """Убирает ключ и фразу подтверждения из строки, которую можно сохранить."""
    return _SECRET_TEXT.sub("[скрыто]", text)


def redact(value):
    """Возвращает копию значения без секретных полей и без сырых аргументов."""
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            folded = str(key).casefold()
            if folded in {"args", "arguments", "payload"} or any(marker in folded for marker in _SECRET_KEYS):
                cleaned[key] = "[скрыто]"
            else:
                cleaned[key] = redact(item)
        return cleaned
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        return sanitize_text(value)
    return value


def trace_event(trace: list, event: dict) -> None:
    """Добавляет в журнал уже очищенное событие."""
    trace.append(redact(dict(event)))
