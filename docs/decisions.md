# Design decisions

## 1. The event log is the state

The runtime keeps no run state in memory between steps. Every model reply, tool start, tool
result, and approval decision is appended to `events` and committed on its own, and `load()`
rebuilds the conversation, the open calls, the step count, and the token count from that log.
The `runs` row holds only the status and final output, for listing. This makes resume the same
code path as a normal step: `run()` is `create()` followed by `resume()`. It also means the log is
an audit trail that cannot drift from what actually happened.

## 2. Side effects are recorded before they happen

A tool call writes `tool_started` before it runs and `tool_result` after. After a crash, a call
with a start and no result is ambiguous: the refund may or may not have gone through. For a tool
marked `idempotent=False` the runtime does not guess. It answers the call with an error telling
the model it was interrupted and not retried, and the model can check before trying again.
Idempotent tools, the default, are simply run again. Retrying a side effect blindly is the bug
this avoids; making every tool exactly-once would need the tool's own cooperation (an idempotency
key on the far side), which a runtime cannot provide.

## 3. Approval is a pause, not a callback

An approval callback would hold the process open, and a person may take hours. Instead the run
stops as `waiting_approval` with the pending calls in the result, the process may exit, and
`approve()` writes a `decision` event. The next `resume()` runs or declines the call. A declined
call is answered with the reviewer's note rather than ending the run, because the model can often
still finish the task another way or explain why it cannot.

## 4. Errors the model can fix go to the model

Invalid arguments, unknown tool names, `ToolError`, and timeouts are returned as `error:` tool
results, because a model that sees "order_id: Field required" usually fixes the call on the next
step. Any other exception propagates: a `KeyError` inside a tool is a bug in the tool, and
feeding it to the model would hide it. The run is marked `failed` with the exception on the way
out, so the log does not keep calling it running; a resume after the fix carries on from there.

## 5. No retries inside the model client

`OpenAICompatible` raises `ModelError` on any HTTP or transport failure and the run is marked
`failed`. Resuming retries from the log. Retrying inside the client would be simpler to call but
would hide the failure from the caller, who is the one who knows whether to back off, switch to a
fallback model, or alert someone. When the endpoint is a gateway with its own retries and fallbacks,
a second retry layer here would only multiply attempts.

## 6. OpenAI-compatible wire format only

One message format end to end (`role`, `tool_calls`, `tool_call_id`) keeps the loop free of
adapter code. Anthropic, Gemini, and local models are reached through a gateway that translates,
such as llm-gateway, or through their own OpenAI-compatible endpoints.

A provider can attach state to a tool call that it needs back on the next turn: Gemini 3 signs
its first function call (`extra_content.google.thought_signature` on OpenAI-compatible
endpoints) and rejects a history without the signature. The runtime does not interpret such
fields. It keeps every key of a call other than `id`, `type` and `function` in `ToolCall.extra`,
logs it with the reply, and sends it back as it came, so a run resumed from the log carries it
too.

Message content gets the same treatment. Some servers send it as a list of typed parts (text
next to a reasoning part, say) rather than a string. The runtime keeps that list in
`Reply.parts`, logs it, and sends it back as it came; `Reply.content` and the run's output are
the text of its `text` parts joined, or `None` when it has none. Content that is neither a
string nor a list is a `ModelError`, like any other malformed reply.

## 7. SQLite in autocommit mode

Each event is a single insert, so a transaction per event adds nothing and autocommit keeps the
"every event survives a crash" guarantee obvious. The one exception is creating a run: its row and
its task event commit together, since a run with no task would resume with an empty conversation. WAL mode lets the inspection CLI read while an
agent writes. The calls are synchronous; at one insert per step they cost microseconds next to a
model call, and an async driver would add a dependency for no measurable gain.

## 8. A lease per run, not a lock per call

The log stops a crash from running a side effect twice, but two live processes resuming the same
run would both find the same open calls and both run them: a retried queue job or an approval
webhook delivered twice is enough. A resume therefore takes a lease on the run with one
conditional upsert, renews it before each model call and every third of the lease while tools
run, and drops it when it stops. If a renewal finds the lease taken, the calls still running are
cancelled and the resume raises `RunBusy`.
A second resume fails fast with `RunBusy`; the caller decides whether to retry later.

A lease, unlike a lock held by a connection, outlives a process that dies, which is the point:
the run stays protected until the lease runs out, then any process can pick it up. The cost is
that the lease must outlast the slowest model call, and that recovery after a crash waits for it to
expire. Waiting runs hold no lease, so approving one needs nothing but the next resume.
