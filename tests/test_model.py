from __future__ import annotations

import json

import httpx
import pytest

from agent_runtime import Agent, ModelError, OpenAICompatible, Reply, Status, Store, ToolCall, tool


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


@pytest.mark.parametrize(
    ("usage", "tokens"),
    [
        ("n/a", (0, 0)),
        ([12, 3], (0, 0)),
        ({"prompt_tokens": "12", "completion_tokens": 3.0}, (0, 3)),
        ({"prompt_tokens": True, "completion_tokens": 2.5}, (0, 0)),
    ],
)
async def test_token_counts_that_are_not_whole_numbers_read_as_zero(
    usage: object, tokens: tuple[int, int]
) -> None:
    # A string count stored in the log would break every later load of the run, like a null.
    response = httpx.Response(
        200, json={"choices": [{"message": {"content": "hi"}}], "usage": usage}
    )

    reply = await _client(lambda request: response).complete([], [])

    assert (reply.input_tokens, reply.output_tokens) == tokens


async def test_content_sent_as_a_list_of_parts_reads_as_its_text() -> None:
    # Some servers (Mistral's reasoning models, for one) send content as typed parts.
    parts = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}]},
        {"type": "text", "text": "Deliv"},
        {"type": "text", "text": "ered."},
    ]
    response = _reply_with({"role": "assistant", "content": parts})

    reply = await _client(lambda request: response).complete([], [])

    assert reply.content == "Delivered."
    assert reply.message()["content"] == parts  # goes back to the server as it came


async def test_parts_without_text_read_as_no_content() -> None:
    response = _reply_with({"role": "assistant", "content": [{"type": "image_url"}, "x"]})

    reply = await _client(lambda request: response).complete([], [])

    assert reply.content is None


async def test_content_that_is_neither_text_nor_parts_is_a_model_error() -> None:
    response = _reply_with({"role": "assistant", "content": {"text": "hi"}})

    with pytest.raises(ModelError, match="content"):
        await _client(lambda request: response).complete([], [])


async def test_a_run_answered_in_parts_finishes_and_replays_them(store: Store) -> None:
    parts = [{"type": "text", "text": "Done."}]
    turns = [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Checking."}],
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}
            ],
        },
        {"role": "assistant", "content": parts},
    ]
    sent: list[list[dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["messages"])
        return _reply_with(turns[len(sent) - 1])

    @tool
    def ping() -> str:
        """Ping."""
        return "pong"

    result = await Agent(_client(handler), [ping], store).run("hi")

    assert (result.status, result.output) == (Status.DONE, "Done.")
    assert sent[1][1]["content"] == [{"type": "text", "text": "Checking."}]
    assert store.load(result.run_id).messages[-1]["content"] == parts


@pytest.mark.parametrize("tool_calls", [3, {"id": "c1"}, "c1"])
async def test_tool_calls_that_are_not_a_list_are_a_model_error(tool_calls: object) -> None:
    response = _reply_with({"role": "assistant", "content": None, "tool_calls": tool_calls})

    with pytest.raises(ModelError, match="tool_calls is not a list"):
        await _client(lambda request: response).complete([], [])
