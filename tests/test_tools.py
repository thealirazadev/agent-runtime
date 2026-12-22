from __future__ import annotations

import asyncio
import time
from typing import Any, Literal

import pytest
from pydantic import BaseModel

from agent_runtime import ToolError, tool


class Address(BaseModel):
    city: str


@tool
def lookup_order(order_id: str, include_items: bool = False) -> dict[str, object]:
    """Look up an order by id.

    Returns status and, if asked, the items.
    """
    if order_id == "missing":
        raise ToolError(f"no order {order_id}")
    return {"id": order_id, "status": "shipped", "items": ["mug"] if include_items else []}


def test_spec_comes_from_the_signature_and_docstring() -> None:
    spec = lookup_order.spec()["function"]

    assert spec["name"] == "lookup_order"
    assert spec["description"] == "Look up an order by id."
    assert spec["parameters"]["required"] == ["order_id"]
    assert spec["parameters"]["properties"]["include_items"]["default"] is False


async def test_results_are_json_and_strings_pass_through() -> None:
    @tool
    def greet(name: str) -> str:
        """Say hi."""
        return f"hi {name}"

    assert await lookup_order.call('{"order_id": "A1"}') == (
        '{"id": "A1", "status": "shipped", "items": []}'
    )
    assert await greet.call('{"name": "Sam"}') == "hi Sam"


async def test_bad_arguments_and_tool_errors_go_back_to_the_model() -> None:
    assert await lookup_order.call('{"include_items": "maybe"}') == (
        "error: invalid arguments: order_id: Field required; "
        "include_items: Input should be a valid boolean, unable to interpret input"
    )
    assert (await lookup_order.call("not json")).startswith(
        "error: invalid arguments: arguments: Invalid JSON"
    )
    assert await lookup_order.call('{"order_id": "missing"}') == "error: no order missing"


async def test_async_tools_time_out() -> None:
    @tool(timeout=0.01)
    async def slow() -> str:
        """Never finishes in time."""
        await asyncio.sleep(1)
        return "late"

    assert await slow.call("") == "error: slow did not finish within 0.01s"


async def test_nested_models_and_literals_are_validated() -> None:
    @tool
    def ship(to: Address, speed: Literal["standard", "express"]) -> str:
        """Ship somewhere."""
        return f"{to.city} {speed}"

    assert await ship.call('{"to": {"city": "Lahore"}, "speed": "express"}') == "Lahore express"
    assert "speed" in await ship.call('{"to": {"city": "Lahore"}, "speed": "teleport"}')


def test_parameters_need_annotations() -> None:
    def untyped(x):  # type: ignore[no-untyped-def]
        return x

    with pytest.raises(TypeError, match="needs a type annotation"):
        tool(untyped)


async def test_a_timed_out_tool_with_side_effects_warns_it_may_still_take_effect() -> None:
    @tool(timeout=0.01, idempotent=False)
    def charge() -> str:
        """Charge a card; the worker thread cannot be stopped once it starts."""
        time.sleep(0.05)
        return "charged"

    result = await charge.call("")

    assert result.startswith("error: charge did not finish within 0.01s")
    assert "may still take effect" in result
    assert "before calling it again" in result


async def test_a_sync_wrapper_around_an_async_function_is_awaited() -> None:
    async def fetch(order_id: str) -> str:
        await asyncio.sleep(0)
        return f"order {order_id} is shipped"

    def status(order_id: str) -> Any:
        """Order status, through a plain (not async) wrapper."""
        return fetch(order_id)

    assert await tool(status).call('{"order_id": "A1"}') == "order A1 is shipped"


def _positional_only(order_id: str, /) -> str:
    return order_id


def _star_args(*order_ids: str) -> str:
    return ",".join(order_ids)


def _star_kwargs(**filters: str) -> str:
    return str(filters)


@pytest.mark.parametrize("fn", [_positional_only, _star_args, _star_kwargs])
def test_parameters_a_keyword_call_cannot_fill_are_refused(fn: Any) -> None:
    with pytest.raises(TypeError, match="must be passable by keyword"):
        tool(fn)
