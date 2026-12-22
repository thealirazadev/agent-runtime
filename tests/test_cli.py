from __future__ import annotations

import pytest

from agent_runtime import Agent, Reply, Store, tool
from agent_runtime.cli import main
from tests.conftest import ScriptedModel, answer, calls


@tool(approval=True)
def send_email(to: str, body: str) -> str:
    """Send an email."""
    return "sent"


async def test_lists_runs_and_replays_one(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "runs.db"
    with Store(db) as store:
        agent = Agent(
            ScriptedModel(calls(("c1", "send_email", {"to": "a@b.c", "body": "x" * 200}))),
            [send_email],
            store,
        )
        paused = await agent.run("Email the team")
        agent.approve(paused.run_id, "c1", approved=False, note="Not today.")
        with Store(db) as other:
            failing = Agent(ScriptedModel(answer("never")), [send_email], other)
            await failing.resume(paused.run_id)

    assert main([str(db)]) == 0
    assert "done" in capsys.readouterr().out

    assert main([str(db), paused.run_id[:6]]) == 0
    out = capsys.readouterr().out
    assert "assistant     send_email(" in out
    assert "decision      c1 declined Not today." in out
    assert "tool_result   error: a reviewer declined this call. Not today." in out
    assert "assistant     never  [10 tokens]" in out


def test_ambiguous_or_missing_prefix_fails(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "runs.db"
    Store(db).close()

    assert main([str(db), "zz"]) == 1
    assert "0 runs match 'zz'" in capsys.readouterr().err


def test_failed_runs_show_their_error(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "runs.db"
    with Store(db) as store:
        run_id = store.create("x" * 150)
        store.set_status(run_id, store.load(run_id).status, error="HTTP 500")

    assert main([str(db), run_id]) == 0
    out = capsys.readouterr().out
    assert "error: HTTP 500" in out
    assert "user          " + "x" * 97 + "..." in out


def test_a_missing_log_is_reported_not_created(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "typo.db"

    assert main([str(db)]) == 1
    assert "no event log at" in capsys.readouterr().err
    assert not db.exists()


async def test_long_and_empty_replies_stay_on_one_row(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "runs.db"
    with Store(db) as store:
        first = await Agent(ScriptedModel(answer("line one\n\n" + "y" * 200)), [], store).run("a")
        second = await Agent(ScriptedModel(Reply(None, input_tokens=3)), [], store).run("b")

    assert main([str(db), first.run_id]) == 0
    assert "assistant     line one " + "y" * 88 + "...  [10 tokens]" in capsys.readouterr().out
    assert main([str(db), second.run_id]) == 0
    assert "assistant       [3 tokens]" in capsys.readouterr().out
