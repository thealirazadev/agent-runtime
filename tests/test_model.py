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


def _reply_with(message: dict, usage: dict | None = None) -> httpx.Response:  # type: ignore[type-arg]
    return httpx.Response(200, json={"choices": [{"message": message}], "usage": usage})


@pytest.mark.parametrize(
    "call",
    [
        {"id": "c1", "type": "function"},
        {"id": "c1", "type": "function", "function": {"arguments": "{}"}},
        "c1",
    ],
)
async def test_a_malformed_tool_call_is_a_model_error(call: object) -> None:
    response = _reply_with({"role": "assistant", "content": None, "tool_calls": [call]})

    with pytest.raises(ModelError, match="malformed tool call"):
        await _client(lambda request: response).complete([], [])


async def test_tool_calls_get_a_usable_id_and_string_arguments() -> None:
    # A call's id is how its result is matched to it, so a missing or repeated one would leave
    # a call unanswered or answer two calls with one result.
    fn = {"name": "f", "arguments": "{}"}
    response = _reply_with(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"type": "function", "function": fn},
                {"id": "", "type": "function", "function": fn},
                {"id": "a", "type": "function", "function": fn},
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}},
            ],
        }
    )

    reply = await _client(lambda request: response).complete([], [])

    ids = [c.id for c in reply.tool_calls]
    assert ids[2] == "a"
    assert len(set(ids)) == 4 and all(ids)
    assert reply.tool_calls[3].arguments == '{"x": 1}'


async def test_null_token_counts_read_as_zero() -> None:
    # A null stored in the log would break every later load of the run.
    response = _reply_with(
        {"role": "assistant", "content": "hi"},
        {"prompt_tokens": None, "completion_tokens": 3},
    )

    reply = await _client(lambda request: response).complete([], [])

    assert (reply.input_tokens, reply.output_tokens) == (0, 3)
