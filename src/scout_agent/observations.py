"""Наблюдение для модели: исходный tool_call_id сохраняется даже при отказе."""

import json

from langchain_core.messages import ToolMessage


def to_tool_message(call: dict, payload: dict) -> ToolMessage:
    """Собирает ToolMessage с тем же id, который пришёл от провайдера."""
    raw_id = call.get("id")
    call_id = raw_id if isinstance(raw_id, str) and raw_id.strip() else "missing-call-id"
    raw_name = call.get("name")
    name = raw_name if isinstance(raw_name, str) and raw_name else "unknown"
    return ToolMessage(
        content=json.dumps(payload, ensure_ascii=False),
        tool_call_id=call_id,
        name=name,
    )
