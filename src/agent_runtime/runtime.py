"""The agent loop: ask the model, run the tools it calls, repeat, with every step on the log."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Any

from agent_runtime.model import Model, ModelError, ToolCall
from agent_runtime.store import RunState, Status, Store
from agent_runtime.tools import Tool

INTERRUPTED = (
    "error: this call was interrupted before it finished and was not run again, because "
    "{name} has side effects. Check whether it took effect before calling it again."
)


class RunBusy(Exception):
    """Another process holds this run's lease. Resume it after that one stops."""


@dataclass(frozen=True)
class Budget:
    """Hard limits per run. Steps count model calls; tokens count input plus output."""

    max_steps: int = 20
    max_tokens: int | None = None


@dataclass(frozen=True)
class RunResult:
    run_id: str
    status: Status
    output: str | None
    steps: int
    tokens: int
    error: str | None = None
    pending: list[ToolCall] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        model: Model,
        tools: list[Tool],
        store: Store,
        *,
        system: str = "",
        budget: Budget = Budget(),
        lease: float = 300.0,
    ):
        """``lease`` is how many seconds a resume holds the run against other resumes. It is
        renewed before every model call, so it must outlast the slowest one, and every third of
        the lease while tools run, so a slow tool does not need a longer lease. A run whose
        process died can be resumed once its lease expires.
        """
        self.model = model
        self.tools = {t.name: t for t in tools}
        if len(self.tools) != len(tools):
            # The model calls tools by name, so the first of two with one name could never run;
            # the spec it was shown would also list the name twice.
            names = [t.name for t in tools]
            duplicates = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"tool names must be unique, got more than one {duplicates}")
        self.store = store
        self.system = system
        self.budget = budget
        self.lease = lease

    async def run(self, task: str) -> RunResult:
        return await self.resume(self.store.create(task))

    async def resume(self, run_id: str) -> RunResult:
        """Continue a run from its log: after a crash, a failed model call, or an approval.

        Finished runs are returned as they are, so calling resume twice is safe. Raises RunBusy
        while another resume of the same run is in progress, so no tool runs twice.
        """
        state = self.store.load(run_id)
        if state.status in (Status.DONE, Status.BUDGET_EXCEEDED):
            return _result(state)
        owner = uuid.uuid4().hex
        self._hold(run_id, owner)
        try:
            # Another resume may have finished the run between the load above and taking the
            # lease; going on would ask the model again and append to a finished run.
            state = self.store.load(run_id)
            if state.status in (Status.DONE, Status.BUDGET_EXCEEDED):
                return _result(state)
            return await self._loop(state, owner)
        except RunBusy:
            raise  # the run now belongs to another resume, which owns its status
        except Exception as exc:
            # A bug in a tool propagates, but the log should not go on calling the run running.
            self.store.set_status(run_id, Status.FAILED, error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.store.release(run_id, owner)

    async def _loop(self, state: RunState, owner: str) -> RunResult:
        run_id = state.id
        self.store.set_status(run_id, Status.RUNNING)
        while True:
            pending = await self._settle(state, owner)
            if pending:
                self.store.set_status(run_id, Status.WAITING_APPROVAL)
                return _result(self.store.load(run_id), pending)
            if state.steps >= self.budget.max_steps or (
                self.budget.max_tokens is not None and state.tokens >= self.budget.max_tokens
            ):
                self.store.set_status(run_id, Status.BUDGET_EXCEEDED)
                return _result(self.store.load(run_id))
            self._hold(run_id, owner)
            try:
                reply = await self.model.complete(self._messages(state), self._specs())
            except ModelError as exc:
                self.store.set_status(run_id, Status.FAILED, error=str(exc))
                return _result(self.store.load(run_id))
            self.store.append(
                run_id,
                "assistant",
                {
                    "content": reply.content,
                    "tool_calls": [vars(c) for c in reply.tool_calls],
                    "input_tokens": reply.input_tokens,
                    "output_tokens": reply.output_tokens,
                    **({"parts": reply.parts} if reply.parts is not None else {}),
                },
            )
            if not reply.tool_calls:
                self.store.set_status(run_id, Status.DONE, output=reply.content)
                return _result(self.store.load(run_id))
            state = self.store.load(run_id)
            self._hold(run_id, owner)

    def _hold(self, run_id: str, owner: str) -> None:
        if not self.store.acquire(run_id, owner, self.lease):
            raise RunBusy(f"run {run_id} is being resumed elsewhere")

    def approve(self, run_id: str, call_id: str, approved: bool, note: str = "") -> None:
        """Record a decision on a call that waits for approval. Resume the run to act on it."""
        state = self.store.load(run_id)
        if call_id not in {c.id for c in state.open_calls}:
            raise KeyError(f"run {run_id} has no open call {call_id}")
        self.store.append(
            run_id, "decision", {"call_id": call_id, "approved": approved, "note": note}
        )

    async def _settle(self, state: RunState, owner: str) -> list[ToolCall]:
        """Answer every open call that can be answered; return the ones still awaiting approval."""
        runnable: list[tuple[ToolCall, Tool]] = []
        pending: list[ToolCall] = []
        for call in state.open_calls:
            tool = self.tools.get(call.name)
            if tool is None:
                self._answer(state, call, f"error: no tool named {call.name}")
            elif call.id in state.started and not tool.idempotent:
                self._answer(state, call, INTERRUPTED.format(name=call.name))
            elif tool.approval and call.id not in state.decisions:
                pending.append(call)
            elif tool.approval and not state.decisions[call.id][0]:
                note = state.decisions[call.id][1]
                self._answer(state, call, f"error: a reviewer declined this call. {note}".strip())
            else:
                runnable.append((call, tool))
        # A task group cancels the other calls when one raises, so none of them can write to the
        # log after the run has exited and released its lease.
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(self._execute(state, call, tool)) for call, tool in runnable
                ]
                # The lease is renewed while the calls run, so a batch that outlasts it is not
                # taken over and run a second time by another resume. If another resume took it
                # anyway, RunBusy cancels the calls still running here.
                while tasks:
                    _, still_running = await asyncio.wait(tasks, timeout=self._renew_every)
                    if not still_running:
                        break
                    self._hold(state.id, owner)
        except BaseExceptionGroup as exc:
            raise exc.exceptions[0] from None
        return pending

    @property
    def _renew_every(self) -> float:
        return max(self.lease / 3, 0.01)

    async def _execute(self, state: RunState, call: ToolCall, tool: Tool) -> None:
        self.store.append(state.id, "tool_started", {"call_id": call.id})
        self._answer(state, call, await tool.call(call.arguments))

    def _answer(self, state: RunState, call: ToolCall, content: str) -> None:
        self.store.append(state.id, "tool_result", {"call_id": call.id, "content": content})
        state.messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

    def _messages(self, state: RunState) -> list[dict[str, Any]]:
        system = [{"role": "system", "content": self.system}] if self.system else []
        return system + state.messages

    def _specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self.tools.values()]


def _result(state: RunState, pending: list[ToolCall] | None = None) -> RunResult:
    return RunResult(
        run_id=state.id,
        status=state.status,
        output=state.output,
        steps=state.steps,
        tokens=state.tokens,
        error=state.error,
        pending=pending or [],
    )
