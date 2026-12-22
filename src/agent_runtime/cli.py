"""Inspect runs in an event log: `agent-runtime DB` lists runs, `agent-runtime DB RUN` replays one.

Resuming needs the agent's model and tools, so it happens in the program that defines them; this
command only reads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent_runtime.store import Store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-runtime", description=__doc__)
    parser.add_argument("db", help="path to the SQLite event log")
    parser.add_argument("run", nargs="?", help="run id, or a unique prefix of one")
    args = parser.parse_args(argv)
    if not Path(args.db).is_file():  # opening a Store would create an empty log
        print(f"agent-runtime: no event log at {args.db}", file=sys.stderr)
        return 1
    with Store(args.db) as store:
        return _show(store, args.run)


def _show(store: Store, prefix: str | None) -> int:
    runs = store.runs()
    if prefix is None:
        for row in runs:
            print(f"{row['id'][:12]}  {row['status']:<16}  {row['updated_at']}")
        return 0
    matches = [row for row in runs if row["id"].startswith(prefix)]
    if len(matches) != 1:
        print(f"agent-runtime: {len(matches)} runs match {prefix!r}", file=sys.stderr)
        return 1
    run = matches[0]
    print(f"run {run['id']}  {run['status']}")
    for event in store.events(run["id"]):
        print(f"{event['seq']:>4}  {event['kind']:<13} {_summary(event['kind'], event['data'])}")
    if run["error"]:
        print(f"error: {run['error']}")
    return 0


def _summary(kind: str, raw: str) -> str:
    data = json.loads(raw)
    if kind == "assistant":
        calls = ", ".join(f"{c['name']}({c['arguments']})" for c in data["tool_calls"])
        tokens = data["input_tokens"] + data["output_tokens"]
        return f"{_short(calls or data['content'] or '')}  [{tokens} tokens]"
    if kind == "decision":
        verdict = "approved" if data["approved"] else "declined"
        return f"{data['call_id']} {verdict} {data['note']}".rstrip()
    return _short(str(data.get("content", data.get("call_id", ""))))


def _short(text: str) -> str:
    """One line of at most 100 characters, so each event stays on its own row."""
    text = " ".join(text.split())
    return text if len(text) <= 100 else text[:97] + "..."


if __name__ == "__main__":
    raise SystemExit(main())
