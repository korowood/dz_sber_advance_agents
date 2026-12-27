"""Живой запуск на GigaChat. Обязательные сценарии гоняет пакет scenarios."""

import argparse
import os
import re

from scout_agent.agent import confirm_draft, run_scout
from scout_agent.config import DEMO_QUEUE, DEMO_REGISTRY, PROJECT_ROOT, SKILL_ROOT
from scout_agent.langchain_tools import CHILD_TOOLS, PARENT_TOOLS
from scout_agent.queue import CommandQueue
from scout_agent.registry import Registry
from scout_agent.skills_loader import load_skill


def load_env() -> None:
    """Подхватывает .env, не перезаписывая уже заданные переменные."""
    path = PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def build_models():
    """Собирает родительскую и дочернюю модели с разными наборами инструментов."""
    load_env()
    if not os.getenv("GIGACHAT_CREDENTIALS"):
        raise SystemExit("Задайте GIGACHAT_CREDENTIALS в scout_agent/.env")
    from langchain_gigachat.chat_models import GigaChat

    kwargs = {
        "credentials": os.environ["GIGACHAT_CREDENTIALS"],
        "scope": os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        "model": os.getenv("GIGACHAT_MODEL", "GigaChat-3-Ultra"),
        "verify_ssl_certs": os.getenv("GIGACHAT_VERIFY_SSL", "false").lower() == "true",
        "temperature": 0,
        "max_tokens": 1800,
        "timeout": 90,
        "max_retries": 0,
    }
    if os.getenv("GIGACHAT_CA_BUNDLE_FILE"):
        kwargs["ca_bundle_file"] = os.environ["GIGACHAT_CA_BUNDLE_FILE"]
    if os.getenv("GIGACHAT_BASE_URL"):
        kwargs["base_url"] = os.environ["GIGACHAT_BASE_URL"]
    base = GigaChat(**kwargs)
    return base.bind_tools(PARENT_TOOLS), base.bind_tools(CHILD_TOOLS)


def demo(request: str, auto_confirm: bool) -> None:
    """Один живой запрос: короткий маршрут или расследование с подтверждением."""
    print("Скаут NBA. Модель предлагает шаг, программа его проверяет, а отчёт пишется только после вашей фразы.")
    parent, child = build_models()
    registry = Registry(DEMO_REGISTRY, seed=True)
    queue = CommandQueue(DEMO_QUEUE)
    skill = load_skill(SKILL_ROOT)
    if not request:
        request = input("Запрос менеджера: ").strip()
    result = run_scout(
        request,
        model=parent,
        child_model=child,
        registry=registry,
        queue=queue,
        skill=skill,
    )
    _print_result(result)
    if result.status != "awaiting_confirmation":
        return
    phrase = result.confirmation_phrase if auto_confirm else input("Фраза подтверждения: ")
    saved = confirm_draft(result, phrase or "", queue=queue)
    _print_result(saved)


def _print_result(result) -> None:
    metrics = result.metrics
    print(f"статус: {result.status}")
    print(f"причина остановки: {result.stop_reason}")
    print(
        "метрики: "
        f"model_calls={metrics['model_calls']}, tool_calls={metrics['tool_calls']}"
    )
    print("трасса:")
    for event in result.trace:
        kind = event.get("kind")
        detail = (
            event.get("stop_reason")
            or event.get("queue_event")
            or event.get("tool")
            or event.get("event")
            or event.get("label")
            or ""
        )
        print(f"  - {kind} {detail}".rstrip())
    print(result.answer)


def main(argv: list[str] | None = None) -> None:
    """Точка входа живого запуска."""
    parser = argparse.ArgumentParser(description="Живой скаут-агент на GigaChat")
    parser.add_argument("command", nargs="?", default="demo")
    parser.add_argument("--request", default="")
    parser.add_argument("--yes", action="store_true", help="Подставить точную фразу подтверждения")
    args = parser.parse_args(argv)
    if args.command != "demo":
        raise SystemExit("Для проверки сценариев запустите ./run.sh scenarios")
    try:
        demo(args.request, args.yes)
    except SystemExit:
        raise
    except Exception as exc:
        print(f"Сбой GigaChat: {_safe_error(exc)}")
        raise SystemExit(1) from exc


def _safe_error(exc: Exception) -> str:
    """Короткий текст ошибки без ключа и заголовков ответа."""
    text = str(exc)
    secret = os.getenv("GIGACHAT_CREDENTIALS", "")
    if secret:
        text = text.replace(secret, "[скрыто]")
    text = re.sub(r"Bearer\s+\S+", "Bearer [скрыто]", text)
    status = re.search(r"\b(\d{3})\b", text)
    message = re.search(r'"message"\s*:\s*"([^"]+)"', text)
    if status and message:
        return f"{status.group(1)} {message.group(1)}"
    return type(exc).__name__


if __name__ == "__main__":
    main()
