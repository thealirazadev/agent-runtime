"""A support agent that looks orders up freely and refunds only after a person says yes.

    OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=... MODEL=gpt-5-mini \
        uv run python examples/refund_desk.py "Order A1001 arrived broken, please refund it"

Run it, answer the approval prompt, or kill it mid-run and start it again with the printed run id
as a second argument: the run continues from its log.
"""

import asyncio
import os
import sys

from agent_runtime import Agent, OpenAICompatible, Status, Store, ToolError, tool

ORDERS = {"A1001": {"status": "delivered", "total": 42.50, "refunded": False}}


@tool
def lookup_order(order_id: str) -> dict[str, object]:
    """Look up an order's status, total and whether it was refunded."""
    if order_id not in ORDERS:
        raise ToolError(f"no order {order_id}")
    return ORDERS[order_id]


@tool(idempotent=False, approval=True)
def issue_refund(order_id: str, amount: float, reason: str) -> str:
    """Refund part or all of an order to the original payment method."""
    if order_id not in ORDERS:
        raise ToolError(f"no order {order_id}")
    order = ORDERS[order_id]
    # The approval gate is a person's yes, not a ledger: the tool still refuses a second refund
    # and amounts the order cannot cover, whatever the model asks for.
    if order["refunded"]:
        raise ToolError(f"{order_id} was already refunded")
    if not 0 < amount <= float(order["total"]):  # type: ignore[arg-type]
        raise ToolError("amount must be more than 0 and at most the order total")
    order["refunded"] = True
    return f"refunded {amount:.2f} on {order_id}"


async def main(task: str, run_id: str | None) -> None:
    model = OpenAICompatible(
        os.environ.get("MODEL", "gpt-5-mini"),
        os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        os.environ.get("OPENAI_API_KEY", ""),
    )
    with Store("refund_desk.db") as store:
        agent = Agent(
            model,
            [lookup_order, issue_refund],
            store,
            system="You are a support agent. Check the order before refunding it.",
        )
        result = await (agent.resume(run_id) if run_id else agent.run(task))
        print(f"run {result.run_id}")
        while result.status == Status.WAITING_APPROVAL:
            for call in result.pending:
                answer = input(f"Allow {call.name}({call.arguments})? [y/N] ").strip().lower()
                agent.approve(result.run_id, call.id, approved=answer == "y")
            result = await agent.resume(result.run_id)
        print(f"{result.status}: {result.output or result.error}")
    await model.aclose()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
