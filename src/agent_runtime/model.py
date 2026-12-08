"""The model interface the runtime needs, and a client for any OpenAI-compatible endpoint."""

from __future__ import annotations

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

    def message(self) -> dict[str, Any]:
        """The assistant message, in the chat format the next request sends back."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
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


def _tool_call(raw: dict[str, Any]) -> ToolCall:
    extra = {k: v for k, v in raw.items() if k not in ("id", "type", "function")}
    return ToolCall(
        raw["id"], raw["function"]["name"], raw["function"].get("arguments") or "{}", extra or None
    )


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
        usage = data.get("usage") or {}
        return Reply(
            content=message.get("content"),
            tool_calls=[_tool_call(c) for c in message.get("tool_calls") or []],
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )

    async def aclose(self) -> None:
        await self._http.aclose()
