# agent-runtime

A tool-calling agent loop that survives crashes, waits for a person before risky calls, and
stops when it runs over budget. Every model reply and tool call is an event in a SQLite log, and
a run's state is rebuilt from that log, so any run can be resumed exactly where it stopped.

It is a small library, not a framework: about 700 lines over `httpx` and `pydantic`, talking to
any OpenAI-compatible endpoint (OpenAI, [llm-gateway](https://github.com/thealirazadev/llm-gateway),
vLLM, Ollama).

```python
from agent_runtime import Agent, OpenAICompatible, Status, Store, tool


@tool
def lookup_order(order_id: str) -> dict:
    """Look up an order's status and total."""
    ...


@tool(idempotent=False, approval=True)
def issue_refund(order_id: str, amount: float) -> str:
    """Refund an order to the original payment method."""
    ...


agent = Agent(OpenAICompatible("gpt-5-mini"), [lookup_order, issue_refund], Store("runs.db"))
result = await agent.run("Order A1001 arrived broken, please refund it")

if result.status == Status.WAITING_APPROVAL:
    for call in result.pending:
        agent.approve(result.run_id, call.id, approved=True)
    result = await agent.resume(result.run_id)
```

## What it handles

- **Crashes.** Each event commits on its own. After a restart, `resume(run_id)` replays the log
  and continues. A tool call that started but never finished is run again if the tool is
  idempotent. If it has side effects (`idempotent=False`), it is not run twice: the model is told
  the call was interrupted and should check whether it took effect.
- **Approval.** A tool marked `approval=True` pauses the run as `waiting_approval`, with the
  calls in `result.pending`. Other calls from the same reply still run. `approve()` records the
  decision in the log, and a declined call reaches the model with the reviewer's note, so it can
  explain or try something else. The process can exit while it waits; nothing is held in memory.
- **Model failures.** A failed model call marks the run `failed` with the error. Resuming retries
  the call without repeating any tool that already ran. Retries are left to the caller on purpose:
  only the caller knows whether to wait, switch models, or give up.
- **Bad tool calls.** Arguments are validated against the tool's signature with pydantic. Invalid
  arguments, an unknown tool name, a `ToolError`, or a timeout come back to the model as an
  `error:` result it can correct. Any other exception is a bug: it propagates, and the run is
  marked `failed` with the exception, so it can be resumed once fixed. A timed-out tool
  with side effects may still finish (a worker thread cannot be stopped), so the model is told to
  check before calling it again.
- **Runaway loops.** `Budget(max_steps=20, max_tokens=None)` stops the run as `budget_exceeded`
  instead of making a model call past `max_steps`, or any call once the run has used
  `max_tokens`. A reply's size is only known after the call, so the last call can take the
  total past `max_tokens`.
- **Two workers on one run.** A resume holds a lease on the run, so a second resume of the same
  run (a retried job, a duplicate approval webhook) raises `RunBusy` instead of running its tools
  again. The lease is renewed while tools run, so a slow tool does not let a second resume in.
  A run whose process died can be resumed once the lease expires (`Agent(lease=300)`).
- **Parallel calls.** Calls in one reply run concurrently. Sync tools run in a worker thread, so
  one slow tool does not hold up the others.

## Inspecting runs

```bash
$ agent-runtime refund_desk.db
1527bd0dd534  done              2026-12-06T12:41:07.512+00:00

$ agent-runtime refund_desk.db 1527
run 1527bd0dd534438b8a04cd335ef4cb59  done
   1  user          Order A1001 arrived broken
   2  assistant     lookup_order({"order_id": "A1001"})  [120 tokens]
   3  tool_started  c1
   4  tool_result   {"status": "delivered", "total": 42.5, "refunded": false}
   5  assistant     issue_refund({"order_id": "A1001", "amount": 42.5, "reason": "broken"})  [120 tokens]
   6  decision      c2 approved
   7  tool_started  c2
   8  tool_result   refunded 42.50 on A1001
   9  assistant     Refunded 42.50 to your card.  [120 tokens]
```

That log comes from [examples/refund_desk.py](examples/refund_desk.py), which asks on the
terminal before each refund. Resuming needs the agent's model and tools, so the command only
reads; resuming happens in the program that defines the agent.

## Development

```bash
uv sync
uv run pytest          # full line coverage, warnings are errors
uv run ruff check . && uv run ruff format --check .
uv run mypy            # strict
```

The tests use a scripted model, so they need no API key or network. The reasoning behind the
design is in [docs/decisions.md](docs/decisions.md).

## License

MIT
