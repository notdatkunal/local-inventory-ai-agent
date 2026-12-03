from __future__ import annotations

import json

from app.agent import InventoryAgent


def main() -> None:
    print("Loading local Qwen2.5-1.5B inventory agent & warming KV cache...")
    agent = InventoryAgent()
    print(f"Ready! (KV warmup: {agent.warmup_ms:.0f} ms)")
    print("Modes:")
    print("  <question>        -> Tool-calling agent (reads/updates SQLite + natural answer)")
    print("  /fast <question>  -> Fast 1-hop tool call (~1s, structured JSON output)")
    print("  /rag <question>   -> Simple RAG + master prompt (read-only grounded answer)")
    print("  exit              -> Quit\n")

    while True:
        try:
            raw = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not raw:
            continue
        if raw.lower() in {"exit", "quit", "q"}:
            print("Bye!")
            break

        mode = "tool"
        fast = False
        question = raw

        if raw.startswith("/rag "):
            mode = "rag"
            question = raw[5:].strip()
        elif raw.startswith("/fast "):
            mode = "tool"
            fast = True
            question = raw[6:].strip()

        res = agent.ask(question=question, mode=mode, fast=fast)
        if res.tool_calls:
            for tc in res.tool_calls:
                print(f"  [tool] {tc.name}({tc.arguments}) => {json.dumps(tc.result)}")
        if mode == "rag":
            codes = ", ".join(it.ItemCode for it in res.retrieved_items)
            print(f"  [rag context] {codes}")
        print(f"AI> {res.answer}")
        print(f"    ({res.latency_ms:.0f} ms @ {res.tokens_per_sec:.1f} tok/s)\n")


if __name__ == "__main__":
    main()
