from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from agent_runtime import ModelError, Reply, Store, ToolCall


class ScriptedModel:
    """Replays a fixed list of replies and records every request it was sent."""

    def __init__(self, *replies: Reply | ModelError):
        self.replies = list(replies)
        self.requests: list[list[dict[str, Any]]] = []

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        self.requests.append([dict(m) for m in messages])
        reply = self.replies.pop(0)
        if isinstance(reply, ModelError):
            raise reply
        return reply

    def tool_results(self, request: int = -1) -> dict[str, str]:
        return {
            m["tool_call_id"]: m["content"] for m in self.requests[request] if m["role"] == "tool"
        }


def calls(*calls: tuple[str, str, dict[str, Any]], tokens: int = 10) -> Reply:
    return Reply(
        None,
        [ToolCall(id, name, json.dumps(args)) for id, name, args in calls],
        input_tokens=tokens,
        output_tokens=0,
    )


def answer(text: str, tokens: int = 10) -> Reply:
    return Reply(text, input_tokens=tokens, output_tokens=0)


@pytest.fixture
def store() -> Iterator[Store]:
    with Store() as store:
        yield store
