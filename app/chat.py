from __future__ import annotations

import json

from app.agent import InventoryAgent


def main() -> None:
    print("Loading local inventory agent & warming KV cache...")
    agent = InventoryAgent()
    print(f"Ready! Model: {agent.service.model_path.name} (KV warmup: {agent.warmup_ms:.0f} ms)")
    print("Modes:")
    print("  <question>        -> Fast 1-hop tool call + exact deterministic table (3-turn memory)")
    print("  /full <question>  -> 2-turn tool call + natural-language LLM summary")
    print("  /rag <question>   -> Simple RAG + master prompt (read-only grounded answer)")
    print("  /reset            -> Clear conversation memory")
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
        if raw.lower() == "/reset":
            agent.reset_history()
            print("Memory cleared.\n")
            continue
        if raw in {"/rag", "/full"}:
            print(f"Usage: {raw} <your question>\n")
            continue

        mode = "tool"
        fast = True
        question = raw

        if raw.startswith("/rag "):
            mode = "rag"
            fast = False
            question = raw[5:].strip()
        elif raw.startswith("/full "):
            mode = "tool"
            fast = False
            question = raw[6:].strip()

        res = agent.ask(question=question, mode=mode, fast=fast)
        if res.tool_calls:
            for tc in res.tool_calls:
                print(f"  [tool] {tc.name}({json.dumps(tc.arguments)})")
        if mode == "rag":
            codes = ", ".join(it.ItemCode for it in res.retrieved_items)
            print(f"  [rag context] {codes}")
        print(f"AI>\n{res.answer}")
        print(f"    ({res.latency_ms:.0f} ms @ {res.tokens_per_sec:.1f} tok/s)\n")


if __name__ == "__main__":
    main()
