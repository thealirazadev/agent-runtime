"""The model interface the runtime needs, and a client for any OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


class ModelError(Exception):
    """The model call failed. The run is marked failed and can be resumed."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str
    # Provider fields on the call that must go back unchanged, such as Gemini's
    # `extra_content.google.thought_signature`, without which Gemini 3 rejects the next turn.
    extra: dict[str, Any] | None = None


@dataclass(frozen=True)
class Reply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    # Content the server sent as a list of typed parts, kept to go back unchanged; ``content``
    # is then the text of its text parts.
    parts: list[Any] | None = None

    def message(self) -> dict[str, Any]:
        """The assistant message, in the chat format the next request sends back."""
        content = self.parts if self.parts is not None else self.content
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                    **(c.extra or {}),
                }
                for c in self.tool_calls
            ]
        return message


def _content(raw: Any) -> tuple[str | None, list[Any] | None]:
    """Text content, and the parts it came in when a server sends a list of typed parts."""
    if raw is None or isinstance(raw, str):
        return raw, None
    if not isinstance(raw, list):
        raise ModelError(f"message content is neither text nor parts: {json.dumps(raw)[:500]}")
    texts = [
        part["text"]
        for part in raw
        if isinstance(part, dict)
        and part.get("type") in ("text", "output_text")
        and isinstance(part.get("text"), str)
    ]
    return ("".join(texts) if texts else None), raw


def _tool_calls(raw_calls: Any) -> list[ToolCall]:
    if not isinstance(raw_calls, list):
        # Iterating a number raised a TypeError that escaped resume() as a crash, and iterating
        # an object or a string read its keys or characters as calls.
        raise ModelError(f"tool_calls is not a list: {json.dumps(raw_calls)[:500]}")
    calls: list[ToolCall] = []
    for raw in raw_calls:
        if (
            not isinstance(raw, dict)
            or not isinstance(function := raw.get("function"), dict)
            or not isinstance(name := function.get("name"), str)
            or not name
        ):
            raise ModelError(f"malformed tool call: {json.dumps(raw)[:500]}")
        # Results are matched to calls by id, so a call without one, or with one an earlier call
        # in the same reply already has, gets its own; the new id goes back with the call.
        call_id = raw.get("id")
        if not isinstance(call_id, str) or not call_id or call_id in {c.id for c in calls}:
            call_id = f"call_{uuid.uuid4().hex}"
        arguments = function.get("arguments") or "{}"
        if not isinstance(arguments, str):  # some servers send the object itself
            arguments = json.dumps(arguments)
        extra = {k: v for k, v in raw.items() if k not in ("id", "type", "function")}
        calls.append(ToolCall(call_id, name, arguments, extra or None))
    return calls


def _count(value: Any) -> int:
    """A token count, or 0 when the server sends none or something that is not a whole number.

    The counts are logged with the reply and summed on every load, so a string or a null there
    would break every later load of the run.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return 0


class Model(Protocol):
    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply: ...


class OpenAICompatible:
    """Chat completions over HTTP: OpenAI, llm-gateway, vLLM, Ollama, or anything that speaks it.

    Transient failures are retried by the caller resuming the run, not here, so a retry never
    replays work the event log already recorded.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport
        )

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
        try:
            response = await self._http.post("/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise ModelError(f"request failed: {exc}") from exc
        if response.is_error:
            raise ModelError(f"HTTP {response.status_code}: {response.text[:500]}")
        # Some gateways answer 200 with an error object or an empty choices list; that is a
        # failed call the run can be resumed from, not a crash that leaves it marked running.
        try:
            data = response.json()
        except ValueError:
            raise ModelError(f"response is not JSON: {response.text[:500]}") from None
        choices = data.get("choices") if isinstance(data, dict) else None
        first = choices[0] if isinstance(choices, list) and choices else None
        message = first.get("message") if isinstance(first, dict) else None
        if not isinstance(message, dict):
            raise ModelError(f"response has no choices: {response.text[:500]}")
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        content, parts = _content(message.get("content"))
        return Reply(
            content=content,
            tool_calls=_tool_calls(message.get("tool_calls") or []),
            input_tokens=_count(usage.get("prompt_tokens")),
            output_tokens=_count(usage.get("completion_tokens")),
            parts=parts,
        )

    async def aclose(self) -> None:
        await self._http.aclose()
