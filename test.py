import os
import shutil
import time
from typing import Literal

from tool_service import LocalToolService


def main() -> None:
    t_load = time.perf_counter()
    service = LocalToolService()
    load_ms = (time.perf_counter() - t_load) * 1000.0
    print(f"[1] Model loaded in {load_ms:.0f} ms")

    # Option A: Register plain Python functions with @service.tool
    @service.tool
    def get_disk_usage(path: str = ".") -> dict:
        """Return total and free disk space in GB for a directory path (use '.' for current folder)."""
        usage = shutil.disk_usage(path)
        gb = 1024**3
        return {
            "path": os.path.abspath(path),
            "total_gb": round(usage.total / gb, 1),
            "free_gb": round(usage.free / gb, 1),
        }

    @service.tool
    def convert_currency(
        amount: float,
        from_currency: Literal["USD", "EUR", "INR"],
        to_currency: Literal["USD", "EUR", "INR"],
    ) -> dict:
        """Convert an amount between USD, EUR, and INR."""
        rates_to_usd = {"USD": 1.0, "EUR": 1.08, "INR": 0.012}
        usd = amount * rates_to_usd[from_currency]
        converted = round(usd / rates_to_usd[to_currency], 2)
        return {"amount": converted, "currency": to_currency}

    # Option B: Register MCP-formatted tool schemas directly (e.g. from mcp_session.list_tools())
    mcp_tools = [
        {
            "name": "lookup_order",
            "description": "Fetch order status and ETA by order ID.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                },
                "required": ["order_id"],
            },
        }
    ]
    service.register_mcp_tools(
        mcp_tools,
        executor=lambda name, args: {
            "tool": name,
            "order_id": args["order_id"],
            "status": "shipped",
            "eta": "Tomorrow by 6 PM",
        },
    )

    # Pre-cache system prompt + all tool schemas into KV memory
    warmup_ms = service.warmup()
    print(f"[2] System + 3 tool schemas pre-cached in KV memory in {warmup_ms:.0f} ms\n")

    print("=== Fast Single-Hop Tool Routing (service.decide) ===")
    prompts = [
        "Check how much free disk space we have in the current folder.",
        "Convert 2500 INR to USD.",
        "Where is order ORD-9921 right now?",
        "Hey! Reply in 4 words max: are you online?",
    ]
    for q in prompts:
        res = service.decide(q)
        print(f"\nUser: {q}")
        if res.tool_calls:
            for tc in res.tool_calls:
                print(f"  -> Tool Call : {tc.name}({tc.arguments})")
                print(f"  -> Result    : {tc.result}")
        else:
            print(f"  -> Direct Reply (no tool): {res.content}")
        print(
            f"  -> Latency   : {res.latency_ms:.0f} ms "
            f"({res.completion_tokens} tokens @ {res.tokens_per_sec:.1f} tok/s)"
        )

    print("\n=== Full 2-Turn Agent Loop (service.run: tool call -> final answer) ===")
    full = service.run("What is the status of order ORD-9921 and how much is 1500 INR in USD?")
    for tc in full.tool_calls:
        print(f"  -> Executed  : {tc.name}({tc.arguments}) => {tc.result}")
    print(f"  -> Assistant : {full.content}")
    print(
        f"  -> Total     : {full.latency_ms:.0f} ms "
        f"({full.completion_tokens} tokens @ {full.tokens_per_sec:.1f} tok/s)"
    )


if __name__ == "__main__":
    main()
