from __future__ import annotations

import asyncio
import dataclasses
import sqlite3
import time

import pytest

from agent_runtime import (
    Agent,
    Budget,
    ModelError,
    Reply,
    RunBusy,
    Status,
    Store,
    ToolCall,
    ToolError,
    tool,
)
from tests.conftest import ScriptedModel, answer, calls

refunds: list[str] = []


@tool
def lookup_order(order_id: str) -> dict[str, str]:
    """Look up an order."""
    return {"id": order_id, "status": "delivered", "total": "40.00"}


@tool(idempotent=False, approval=True)
def issue_refund(order_id: str, amount: float) -> str:
    """Refund an order."""
    if amount > 40:
        raise ToolError("amount exceeds the order total")
    refunds.append(order_id)
    return f"refunded {amount:.2f} on {order_id}"


@pytest.fixture(autouse=True)
def _reset() -> None:
    refunds.clear()


async def test_runs_tools_until_the_model_answers(store: Store) -> None:
    model = ScriptedModel(calls(("c1", "lookup_order", {"order_id": "A1"})), answer("Delivered."))
    agent = Agent(model, [lookup_order], store, system="Be brief.")

    result = await agent.run("Where is A1?")

    assert (result.status, result.output, result.steps, result.tokens) == (
        Status.DONE,
        "Delivered.",
        2,
        20,
    )
    assert model.requests[1][0] == {"role": "system", "content": "Be brief."}
    assert model.tool_results() == {"c1": '{"id": "A1", "status": "delivered", "total": "40.00"}'}


async def test_unknown_tools_are_reported_to_the_model(store: Store) -> None:
    model = ScriptedModel(calls(("c1", "delete_everything", {})), answer("Sorry."))

    await Agent(model, [lookup_order], store).run("Clean up")

    assert model.tool_results() == {"c1": "error: no tool named delete_everything"}


async def test_parallel_calls_run_concurrently(store: Store) -> None:
    arrived: list[str] = []
    both = asyncio.Event()

    @tool
    async def meet(name: str) -> str:
        """Wait for the other call; run one at a time, neither would ever see the other."""
        arrived.append(name)
        if len(arrived) == 2:
            both.set()
        await asyncio.wait_for(both.wait(), 5)
        return "ok"

    model = ScriptedModel(
        calls(("a", "meet", {"name": "a"}), ("b", "meet", {"name": "b"})), answer("done")
    )
    await Agent(model, [meet], store).run("meet twice")

    assert model.tool_results() == {"a": "ok", "b": "ok"}


async def test_approval_pauses_the_run_until_a_decision(store: Store) -> None:
    model = ScriptedModel(
        calls(
            ("c1", "lookup_order", {"order_id": "A1"}),
            ("c2", "issue_refund", {"order_id": "A1", "amount": 40}),
        ),
        answer("Refunded."),
    )
    agent = Agent(model, [lookup_order, issue_refund], store)

    paused = await agent.run("Refund A1")

    assert paused.status == Status.WAITING_APPROVAL
    assert [c.id for c in paused.pending] == ["c2"]
    assert refunds == []
    assert len(model.requests) == 1

    agent.approve(paused.run_id, "c2", approved=True)
    done = await agent.resume(paused.run_id)

    assert done.status == Status.DONE
    assert refunds == ["A1"]
    assert model.tool_results() == {
        "c1": '{"id": "A1", "status": "delivered", "total": "40.00"}',
        "c2": "refunded 40.00 on A1",
    }


async def test_a_declined_call_is_explained_to_the_model(store: Store) -> None:
    model = ScriptedModel(
        calls(("c1", "issue_refund", {"order_id": "A1", "amount": 40})), answer("Not refunded.")
    )
    agent = Agent(model, [issue_refund], store)
    paused = await agent.run("Refund A1")

    agent.approve(paused.run_id, "c1", approved=False, note="Outside the 30 day window.")
    await agent.resume(paused.run_id)

    assert refunds == []
    assert model.tool_results() == {
        "c1": "error: a reviewer declined this call. Outside the 30 day window."
    }


async def test_approving_an_unknown_call_fails(store: Store) -> None:
    agent = Agent(ScriptedModel(answer("hi")), [], store)
    result = await agent.run("hi")

    with pytest.raises(KeyError):
        agent.approve(result.run_id, "nope", approved=True)


class Crash(BaseException):
    """Stands in for the process dying mid-call."""


async def test_a_side_effect_interrupted_by_a_crash_is_not_run_twice(tmp_path) -> None:
    db = tmp_path / "runs.db"

    @tool(idempotent=False)
    def charge(card: str) -> str:
        """Charge a card."""
        raise Crash

    model = ScriptedModel(calls(("c1", "charge", {"card": "visa"})))
    with Store(db) as store, pytest.raises(Crash):
        await Agent(model, [charge], store).run("Charge me")

    @tool(idempotent=False)
    def charge(card: str) -> str:  # noqa: F811 - the restarted process defines it again
        """Charge a card."""
        raise AssertionError("must not run again")

    model = ScriptedModel(answer("I could not confirm the charge."))
    with Store(db) as store:
        result = await Agent(model, [charge], store).resume(store.runs()[0]["id"])

    assert result.status == Status.DONE
    assert "was not run again, because charge has side effects" in model.tool_results()["c1"]


async def test_an_idempotent_call_interrupted_by_a_crash_runs_again(tmp_path) -> None:
    db = tmp_path / "runs.db"
    attempts: list[str] = []

    @tool
    def fetch(url: str) -> str:
        """Fetch a page."""
        attempts.append(url)
        if len(attempts) == 1:
            raise Crash
        return "<html>"

    with Store(db) as store, pytest.raises(Crash):
        await Agent(ScriptedModel(calls(("c1", "fetch", {"url": "x"}))), [fetch], store).run("x")
    model = ScriptedModel(answer("Fetched."))
    with Store(db) as store:
        await Agent(model, [fetch], store).resume(store.runs()[0]["id"])

    assert attempts == ["x", "x"]
    assert model.tool_results() == {"c1": "<html>"}


async def test_a_crashing_tool_stops_its_siblings_before_the_run_exits(store: Store) -> None:
    @tool
    async def slow(n: int) -> str:
        """Take a while."""
        await asyncio.sleep(0.05)
        return "late"

    @tool
    def broken(n: int) -> str:
        """Fail at once."""
        raise Crash

    model = ScriptedModel(calls(("c1", "slow", {"n": 1}), ("c2", "broken", {"n": 2})))
    with pytest.raises(Crash):
        await Agent(model, [slow, broken], store).run("Go")
    await asyncio.sleep(0.1)

    run_id = store.runs()[0]["id"]
    assert [e["kind"] for e in store.events(run_id)].count("tool_result") == 0


async def test_a_failed_model_call_can_be_resumed(store: Store) -> None:
    model = ScriptedModel(
        calls(("c1", "lookup_order", {"order_id": "A1"})),
        ModelError("HTTP 529: overloaded"),
        answer("Delivered."),
    )
    agent = Agent(model, [lookup_order], store)

    failed = await agent.run("Where is A1?")
    assert (failed.status, failed.error) == (Status.FAILED, "HTTP 529: overloaded")

    done = await agent.resume(failed.run_id)
    assert (done.status, done.output, done.steps) == (Status.DONE, "Delivered.", 2)
    assert len(model.tool_results()) == 1


async def test_budgets_stop_a_looping_agent(store: Store) -> None:
    loop = [calls((f"c{i}", "lookup_order", {"order_id": "A1"}), tokens=100) for i in range(5)]

    by_steps = await Agent(ScriptedModel(*loop), [lookup_order], store, budget=Budget(3)).run("x")
    by_tokens = await Agent(
        ScriptedModel(*loop), [lookup_order], store, budget=Budget(max_tokens=250)
    ).run("x")

    assert (by_steps.status, by_steps.steps) == (Status.BUDGET_EXCEEDED, 3)
    assert (by_tokens.status, by_tokens.steps) == (Status.BUDGET_EXCEEDED, 3)


async def test_resuming_a_finished_run_changes_nothing(store: Store) -> None:
    model = ScriptedModel(answer("Hello."))
    agent = Agent(model, [], store)
    first = await agent.run("hi")

    assert await agent.resume(first.run_id) == first
    assert len(model.requests) == 1


def test_unknown_runs_raise(store: Store) -> None:
    with pytest.raises(KeyError):
        store.load("nope")


async def test_provider_fields_on_a_call_reach_the_next_request(store: Store) -> None:
    signature = {"extra_content": {"google": {"thought_signature": "s"}}}
    signed = Reply(None, [ToolCall("c1", "lookup_order", '{"order_id": "A1"}', signature)])
    model = ScriptedModel(signed, answer("Delivered."))

    await Agent(model, [lookup_order], store).run("Where is A1?")

    assistant = next(m for m in model.requests[1] if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["extra_content"] == signature["extra_content"]


async def test_a_second_resume_of_a_running_run_is_refused(store: Store) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    charged: list[str] = []

    @tool(idempotent=False)
    async def charge(card: str) -> str:
        """Charge a card."""
        charged.append(card)
        started.set()
        await release.wait()
        return "charged"

    model = ScriptedModel(calls(("c1", "charge", {"card": "visa"})), answer("Charged."))
    agent = Agent(model, [charge], store)
    run_id = store.create("Charge me")

    first = asyncio.create_task(agent.resume(run_id))
    await started.wait()
    with pytest.raises(RunBusy):
        await agent.resume(run_id)
    release.set()

    assert (await first).status == Status.DONE
    assert charged == ["visa"]


async def test_a_run_left_by_a_dead_process_resumes_once_its_lease_expires(store: Store) -> None:
    run_id = store.create("Where is A1?")
    agent = Agent(ScriptedModel(answer("Delivered.")), [lookup_order], store)

    assert store.acquire(run_id, "dead-worker", seconds=60)
    with pytest.raises(RunBusy):
        await agent.resume(run_id)

    assert store.acquire(run_id, "dead-worker", seconds=-1)  # renewed, then lapsed
    assert (await agent.resume(run_id)).status == Status.DONE


async def test_a_paused_run_holds_no_lease(store: Store) -> None:
    model = ScriptedModel(
        calls(("c1", "issue_refund", {"order_id": "A1", "amount": 10})), answer("Refunded.")
    )
    agent = Agent(model, [issue_refund], store)
    paused = await agent.run("Refund A1")

    assert store.acquire(paused.run_id, "approval-worker", seconds=60)
    store.release(paused.run_id, "approval-worker")
    agent.approve(paused.run_id, "c1", approved=True)
    assert (await agent.resume(paused.run_id)).status == Status.DONE


async def test_an_approval_does_not_carry_over_to_a_later_call_that_reuses_its_id(
    store: Store,
) -> None:
    # Some OpenAI-compatible servers number tool calls per reply ("call_0" every turn).
    model = ScriptedModel(
        calls(("call_0", "issue_refund", {"order_id": "A1", "amount": 40})),
        calls(("call_0", "issue_refund", {"order_id": "B2", "amount": 40})),
        answer("Done."),
    )
    agent = Agent(model, [issue_refund], store)
    paused = await agent.run("Refund A1 and B2")
    agent.approve(paused.run_id, "call_0", approved=True)

    second = await agent.resume(paused.run_id)

    assert second.status == Status.WAITING_APPROVAL
    assert [c.arguments for c in second.pending] == ['{"order_id": "B2", "amount": 40}']
    assert refunds == ["A1"]
    agent.approve(paused.run_id, "call_0", approved=False, note="One refund is enough.")
    assert (await agent.resume(paused.run_id)).status == Status.DONE
    assert refunds == ["A1"]
    assert model.tool_results() == {
        "call_0": "error: a reviewer declined this call. One refund is enough."
    }


async def test_a_later_call_that_reuses_an_id_is_answered_and_run(store: Store) -> None:
    model = ScriptedModel(
        calls(("0", "lookup_order", {"order_id": "A1"})),
        calls(("0", "lookup_order", {"order_id": "B2"})),
        answer("Both delivered."),
    )

    result = await Agent(model, [lookup_order], store).run("Where are A1 and B2?")

    assert result.status == Status.DONE
    assert len(model.requests) == 3
    assert model.tool_results() == {"0": '{"id": "B2", "status": "delivered", "total": "40.00"}'}


async def test_a_bug_in_a_tool_marks_the_run_failed_and_it_can_be_resumed(store: Store) -> None:
    attempts: list[str] = []

    @tool
    def flaky(order_id: str) -> str:
        """Fail the first time."""
        attempts.append(order_id)
        if len(attempts) == 1:
            raise KeyError(order_id)
        return "ok"

    model = ScriptedModel(calls(("c1", "flaky", {"order_id": "A1"})), answer("Done."))
    agent = Agent(model, [flaky], store)

    with pytest.raises(KeyError):
        await agent.run("Go")

    run = store.runs()[0]
    assert (run["status"], run["error"]) == (Status.FAILED, "KeyError: 'A1'")
    done = await agent.resume(run["id"])
    assert (done.status, done.error) == (Status.DONE, None)
    assert attempts == ["A1", "A1"]


async def test_a_resume_that_lost_its_lease_leaves_the_status_to_the_new_owner(
    store: Store,
) -> None:
    run_id = store.create("Where is A1?")

    @tool
    async def slow_lookup(order_id: str) -> str:
        """Outlast the lease, while another worker takes the run over."""
        assert store.acquire(run_id, "other-worker", seconds=60)
        return "delivered"

    model = ScriptedModel(calls(("c1", "slow_lookup", {"order_id": "A1"})))
    with pytest.raises(RunBusy):
        await Agent(model, [slow_lookup], store, lease=-1).resume(run_id)

    assert store.runs()[0]["status"] == Status.RUNNING


async def test_a_resume_that_takes_the_lease_after_the_run_finished_changes_nothing(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedModel(answer("Delivered."))
    run_id = store.create("Where is A1?")
    acquire = store.acquire

    def finished_meanwhile(run_id: str, owner: str, seconds: float) -> bool:
        # Another worker finishes the run after this resume loaded it, then lets go of the lease.
        store.set_status(run_id, Status.DONE, output="Delivered elsewhere.")
        return acquire(run_id, owner, seconds)

    monkeypatch.setattr(store, "acquire", finished_meanwhile)
    result = await Agent(model, [lookup_order], store).resume(run_id)

    assert (result.status, result.output) == (Status.DONE, "Delivered elsewhere.")
    assert model.requests == []
    assert [e["kind"] for e in store.events(run_id)] == ["user"]


def test_a_run_is_not_recorded_without_its_task(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object) -> None:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(store, "append", fail)

    with pytest.raises(sqlite3.OperationalError):
        store.create("refund A1001")

    assert store.runs() == []


def test_two_tools_with_one_name_are_refused(store: Store) -> None:
    @tool
    def lookup(order_id: str) -> str:
        """Look up an order."""
        return order_id

    # Two modules can each define a tool called lookup.
    other = dataclasses.replace(lookup, description="Look up a customer.")

    with pytest.raises(ValueError, match=r"more than one \['lookup'\]"):
        Agent(ScriptedModel(), [lookup, other], store)


async def test_a_tool_slower_than_the_lease_keeps_the_run_to_itself(store: Store) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    charged: list[str] = []

    @tool(idempotent=False, timeout=10)
    async def charge(card: str) -> str:
        """Charge a card."""
        charged.append(card)
        started.set()
        await release.wait()
        return "charged"

    model = ScriptedModel(calls(("c1", "charge", {"card": "visa"})), answer("Charged."))
    agent = Agent(model, [charge], store, lease=0.3)
    run_id = store.create("Charge me")

    first = asyncio.create_task(agent.resume(run_id))
    await started.wait()
    await asyncio.sleep(1.0)  # three leases' worth: without renewal, it would have lapsed
    with pytest.raises(RunBusy):
        await agent.resume(run_id)
    release.set()

    assert (await first).status == Status.DONE
    assert charged == ["visa"]


async def test_a_batch_that_loses_its_lease_stops_its_calls(store: Store) -> None:
    started = asyncio.Event()
    cancelled: list[str] = []

    @tool(timeout=30)
    async def slow(order_id: str) -> str:
        """A slow lookup."""
        started.set()
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.append(order_id)
            raise
        return "done"  # pragma: no cover

    model = ScriptedModel(calls(("c1", "slow", {"order_id": "A1"})))
    agent = Agent(model, [slow], store, lease=0.3)
    run_id = store.create("Look A1 up")

    first = asyncio.create_task(agent.resume(run_id))
    await started.wait()
    # Another resume takes the run over, as it could after a pause longer than the lease.
    store._db.execute("UPDATE leases SET owner = 'other', expires_at = ?", (time.time() + 60,))

    with pytest.raises(RunBusy):
        await first
    assert cancelled == ["A1"]
