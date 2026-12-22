"""An append-only SQLite event log. A run's state is always rebuilt from its events.

Nothing is updated in place except the run's status row, so after a crash the log says exactly
how far the run got: which model replies arrived, which tool calls started, and which finished.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from agent_runtime.model import Reply, ToolCall

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    output TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL REFERENCES runs (id),
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    data TEXT NOT NULL,
    at TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS leases (
    run_id TEXT PRIMARY KEY REFERENCES runs (id),
    owner TEXT NOT NULL,
    expires_at REAL NOT NULL
);
"""


class Status(StrEnum):
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    DONE = "done"
    FAILED = "failed"
    BUDGET_EXCEEDED = "budget_exceeded"


@dataclass
class RunState:
    """Everything the loop needs, rebuilt from the log."""

    id: str
    status: Status
    output: str | None
    error: str | None
    messages: list[dict[str, Any]] = field(default_factory=list)
    open_calls: list[ToolCall] = field(default_factory=list)
    started: set[str] = field(default_factory=set)
    decisions: dict[str, tuple[bool, str]] = field(default_factory=dict)
    steps: int = 0
    tokens: int = 0


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self._db = sqlite3.connect(str(path), isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def create(self, task: str) -> str:
        """Write the run and its task together, so a crash cannot leave a run with no task.

        Such a run would resume by asking the model with an empty conversation.
        """
        run_id = uuid.uuid4().hex
        now = _now()
        self._db.execute("BEGIN IMMEDIATE")
        try:
            self._db.execute(
                "INSERT INTO runs (id, status, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (run_id, Status.RUNNING, now, now),
            )
            self.append(run_id, "user", {"content": task})
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")
        return run_id

    def append(self, run_id: str, kind: str, data: dict[str, Any]) -> None:
        """Write one event. The connection autocommits, so each event survives a crash."""
        self._db.execute(
            "INSERT INTO events (run_id, seq, kind, data, at) VALUES (?, "
            "(SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE run_id = ?), ?, ?, ?)",
            (run_id, run_id, kind, json.dumps(data), _now()),
        )

    def set_status(
        self, run_id: str, status: Status, output: str | None = None, error: str | None = None
    ) -> None:
        self._db.execute(
            "UPDATE runs SET status = ?, output = ?, error = ?, updated_at = ? WHERE id = ?",
            (status, output, error, _now(), run_id),
        )

    def acquire(self, run_id: str, owner: str, seconds: float) -> bool:
        """Take or renew the lease on a run. False while another owner holds an unexpired one.

        One conditional upsert, so two processes racing for the same run cannot both win.
        """
        now = time.time()
        cursor = self._db.execute(
            "INSERT INTO leases (run_id, owner, expires_at) VALUES (?, ?, ?) "
            "ON CONFLICT (run_id) DO UPDATE SET owner = excluded.owner, "
            "expires_at = excluded.expires_at "
            "WHERE leases.owner = excluded.owner OR leases.expires_at < ?",
            (run_id, owner, now + seconds, now),
        )
        return cursor.rowcount == 1

    def release(self, run_id: str, owner: str) -> None:
        self._db.execute("DELETE FROM leases WHERE run_id = ? AND owner = ?", (run_id, owner))

    def runs(self) -> list[sqlite3.Row]:
        return self._db.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()

    def events(self, run_id: str) -> list[sqlite3.Row]:
        return self._db.execute(
            "SELECT seq, kind, data, at FROM events WHERE run_id = ? ORDER BY seq", (run_id,)
        ).fetchall()

    def load(self, run_id: str) -> RunState:
        row = self._db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"no run {run_id}")
        state = RunState(run_id, Status(row["status"]), row["output"], row["error"])
        answered: set[str] = set()
        for event in self.events(run_id):
            data = json.loads(event["data"])
            match event["kind"]:
                case "user":
                    state.messages.append({"role": "user", "content": data["content"]})
                case "assistant":
                    reply = Reply(
                        data["content"],
                        [ToolCall(**c) for c in data["tool_calls"]],
                        data["input_tokens"],
                        data["output_tokens"],
                        data.get("parts"),  # absent from logs written before parts were kept
                    )
                    state.messages.append(reply.message())
                    state.open_calls = list(reply.tool_calls)
                    # Call ids are only unique within one reply: some servers number them
                    # ("call_0") every turn, so what is known about a call belongs to this turn.
                    answered.clear()
                    state.started.clear()
                    state.decisions.clear()
                    state.steps += 1
                    state.tokens += reply.input_tokens + reply.output_tokens
                case "tool_started":
                    state.started.add(data["call_id"])
                case "tool_result":
                    answered.add(data["call_id"])
                    state.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": data["call_id"],
                            "content": data["content"],
                        }
                    )
                case "decision":
                    state.decisions[data["call_id"]] = (data["approved"], data["note"])
        state.open_calls = [c for c in state.open_calls if c.id not in answered]
        return state


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")
