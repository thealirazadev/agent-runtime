from __future__ import annotations

import json

import httpx
import pytest

from agent_runtime import ModelError, OpenAICompatible, Reply, ToolCall


def _client(handler) -> OpenAICompatible:  # type: ignore[no-untyped-def]
    return OpenAICompatible(
        "gpt-test", "https://gw.test/v1/", "sk-test", transport=httpx.MockTransport(handler)
    )


async def test_sends_messages_and_tools_and_parses_tool_calls() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        message = {
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": ""}}
            ],
        }
        usage = {"prompt_tokens": 12, "completion_tokens": 3}
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": usage})

    model = _client(handler)
    reply = await model.complete([{"role": "user", "content": "hi"}], [{"type": "function"}])
    await model.aclose()

    assert reply == Reply(None, [ToolCall("c1", "f", "{}")], 12, 3)
    assert str(seen[0].url) == "https://gw.test/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer sk-test"
    assert json.loads(seen[0].content)["tools"] == [{"type": "function"}]


async def test_omits_tools_when_there_are_none() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    reply = await _client(handler).complete([], [])

    assert "tools" not in bodies[0]
    assert reply == Reply("hi")


async def test_http_and_transport_errors_become_model_errors() -> None:
    def overloaded(request: httpx.Request) -> httpx.Response:
        return httpx.Response(529, text="overloaded")

    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(ModelError, match="HTTP 529: overloaded"):
        await _client(overloaded).complete([], [])
    with pytest.raises(ModelError, match="request failed: refused"):
        await _client(broken).complete([], [])


def test_assistant_message_round_trips_tool_calls() -> None:
    assert Reply("ok").message() == {"role": "assistant", "content": "ok"}
    assert Reply(None, [ToolCall("c1", "f", "{}")]).message()["tool_calls"] == [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    ]


async def test_provider_fields_on_a_call_go_back_unchanged() -> None:
    signature = {"google": {"thought_signature": "c2ln"}}

    def handler(request: httpx.Request) -> httpx.Response:
        call = {
            "id": "c1",
            "type": "function",
            "function": {"name": "f", "arguments": "{}"},
            "extra_content": signature,
        }
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [call]}}]})

    reply = await _client(handler).complete([], [])

    assert reply.tool_calls[0].extra == {"extra_content": signature}
    assert reply.message()["tool_calls"][0]["extra_content"] == signature


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (httpx.Response(200, text="<html>bad gateway</html>"), "not JSON"),
        (httpx.Response(200, json={"error": {"message": "upstream"}}), "no choices"),
        (httpx.Response(200, json={"choices": []}), "no choices"),
        (httpx.Response(200, json=["x"]), "no choices"),
    ],
)
async def test_a_malformed_success_response_is_a_model_error(
    response: httpx.Response, reason: str
) -> None:
    with pytest.raises(ModelError, match=reason):
        await _client(lambda request: response).complete([], [])
