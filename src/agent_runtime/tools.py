"""Tools: plain Python functions with a schema the model can call and arguments it can't forge."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_type_hints, overload

from pydantic import BaseModel, ValidationError, create_model


class ToolError(Exception):
    """Raised by a tool to tell the model what went wrong. The message is shown to the model."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    args: type[BaseModel]
    idempotent: bool = True
    approval: bool = False
    timeout: float = 30.0

    def spec(self) -> dict[str, Any]:
        """The OpenAI function definition sent to the model."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args.model_json_schema(),
            },
        }

    async def call(self, arguments: str) -> str:
        """Validate the model's JSON arguments, run the function, and return text for the model.

        Every failure the model can act on (bad arguments, a ToolError, a timeout) comes back as
        text, so the model can correct itself instead of the run failing. Any other exception is a
        bug in the tool and propagates.
        """
        try:
            args = self.args.model_validate_json(arguments or "{}")
        except ValidationError as exc:
            return f"error: invalid arguments: {_errors(exc)}"
        kwargs = dict(args)
        try:
            result = await asyncio.wait_for(self._invoke(kwargs), self.timeout)
        except ToolError as exc:
            return f"error: {exc}"
        except TimeoutError:
            error = f"error: {self.name} did not finish within {self.timeout:g}s"
            if self.idempotent:
                return error
            # A worker thread cannot be stopped, and an async call may have got its request out
            # before it was cancelled, so the side effect can still land.
            return f"{error} and may still take effect. Check before calling it again."
        return result if isinstance(result, str) else json.dumps(result, default=str)

    async def _invoke(self, kwargs: dict[str, Any]) -> Any:
        if inspect.iscoroutinefunction(self.fn):
            return await self.fn(**kwargs)
        result = await asyncio.to_thread(self.fn, **kwargs)
        # A plain function can still hand back a coroutine, as a sync wrapper around an async
        # function does. Left alone it was sent to the model as "<coroutine object ...>" and the
        # work it stood for never ran.
        if inspect.isawaitable(result):
            result = await result
        return result


@overload
def tool(fn: Callable[..., Any], /) -> Tool: ...
@overload
def tool(
    *, idempotent: bool = True, approval: bool = False, timeout: float = 30.0
) -> Callable[[Callable[..., Any]], Tool]: ...


def tool(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    idempotent: bool = True,
    approval: bool = False,
    timeout: float = 30.0,
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    """Turn a typed function into a Tool. Its docstring's first paragraph is the description.

    idempotent=False marks a tool with side effects: if a run crashes while it is executing, the
    call is reported to the model as interrupted instead of being run a second time.
    approval=True pauses the run before the call until Agent.approve records a decision.
    """

    def wrap(fn: Callable[..., Any]) -> Tool:
        hints = get_type_hints(fn, include_extras=True)
        fields: dict[str, Any] = {}
        for name, param in inspect.signature(fn).parameters.items():
            if param.kind not in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
                # Tools are called with keyword arguments, so these could only fail with a
                # TypeError the first time the model called the tool, ending the run.
                raise TypeError(
                    f"{fn.__name__}: parameter {name!r} must be passable by keyword, "
                    "not positional-only, *args or **kwargs"
                )
            if name not in hints:
                raise TypeError(f"{fn.__name__}: parameter {name!r} needs a type annotation")
            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[name] = (hints[name], default)
        args = create_model(f"{fn.__name__}_args", **fields)
        doc = inspect.getdoc(fn) or ""
        return Tool(
            name=fn.__name__,
            description=doc.split("\n\n", 1)[0].replace("\n", " "),
            fn=fn,
            args=args,
            idempotent=idempotent,
            approval=approval,
            timeout=timeout,
        )

    return wrap(fn) if fn is not None else wrap


def _errors(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}" for e in exc.errors()
    )
