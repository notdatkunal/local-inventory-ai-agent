from __future__ import annotations

import inspect
import json
import os
import re
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, Union, get_args, get_origin, get_type_hints

from llama_cpp import Llama

MODELS_DIR = Path(__file__).parent / "models"
MODEL_3B_PATH = MODELS_DIR / "qwen2.5-3b-instruct-q4_k_m.gguf"
MODEL_1_5B_PATH = MODELS_DIR / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
DEFAULT_MODEL_PATH = MODEL_3B_PATH
TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def resolve_default_model_path() -> Path:
    env_path = os.getenv("INVENTORY_MODEL_PATH")
    if env_path:
        return Path(env_path)
    return MODEL_3B_PATH if MODEL_3B_PATH.exists() else MODEL_1_5B_PATH


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: Any = None


@dataclass
class ServiceResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_ms: float = 0.0
    completion_tokens: int = 0
    tokens_per_sec: float = 0.0


def _python_type_to_json_schema(py_type: Any) -> dict[str, Any]:
    origin = get_origin(py_type)
    args = get_args(py_type)

    if origin is Annotated and args:
        base_schema = _python_type_to_json_schema(args[0])
        for meta in args[1:]:
            if isinstance(meta, str) and meta.strip():
                base_schema["description"] = meta.strip()
        return base_schema

    if origin in (Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _python_type_to_json_schema(non_none[0])

    if origin is Literal:
        return {"type": "string", "enum": list(args)}
    if py_type is str:
        return {"type": "string"}
    if py_type is int:
        return {"type": "integer"}
    if py_type is float:
        return {"type": "number"}
    if py_type is bool:
        return {"type": "boolean"}
    if origin in (list, tuple) or py_type is list:
        item_schema = _python_type_to_json_schema(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": item_schema}
    if origin is dict or py_type is dict:
        return {"type": "object"}
    return {"type": "string"}


def function_to_tool_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    hints = get_type_hints(fn, include_extras=True)
    doc = inspect.getdoc(fn) or f"Execute {fn.__name__}"
    description = doc.splitlines()[0].strip()

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param_name == "self" or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        py_type = hints.get(param_name, str)
        properties[param_name] = _python_type_to_json_schema(py_type)
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


class LocalToolService:
    """
    Fast CPU-tuned local tool-calling & MCP-compatible model service.
    Keeps the GGUF model warm in RAM and caches the system + tool schemas in KV memory
    so incoming queries only evaluate new user tokens.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        system_prompt: str = (
            "You are a helpful assistant. When a tool matches the user's request, "
            "call it directly with the extracted arguments instead of asking first. "
            "If no tool is needed, reply concisely."
        ),
        n_ctx: int = 2048,
        n_threads: int | None = None,
        n_threads_batch: int | None = None,
    ) -> None:
        logical_cpus = os.cpu_count() or 4
        # Physical core count (4 on i5-10310U) avoids SMT cache thrashing on both prefill & decode
        physical_cores = max(1, logical_cpus // 2)
        decode_threads = n_threads or physical_cores
        batch_threads = n_threads_batch or physical_cores

        self.model_path = Path(model_path) if model_path is not None else resolve_default_model_path()
        self.system_prompt = system_prompt
        self.llm = Llama(
            model_path=str(self.model_path),
            n_ctx=n_ctx,
            n_batch=512,
            n_threads=decode_threads,
            n_threads_batch=batch_threads,
            flash_attn=False,
            use_mmap=True,
            verbose=False,
        )
        self._tool_schemas: list[dict[str, Any]] = []
        self._tool_handlers: dict[str, Callable[..., Any]] = {}
        self._mcp_executor: Callable[[str, dict[str, Any]], Any] | None = None
        self._cached_system_block: str | None = None

    def tool(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Decorator to register a plain Python function as a callable tool."""
        schema = function_to_tool_schema(fn)
        self._tool_schemas.append(schema)
        self._tool_handlers[fn.__name__] = fn
        self._cached_system_block = None
        return fn

    def register_mcp_tools(
        self,
        mcp_tools: list[dict[str, Any]],
        executor: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        """
        Register tools directly from an MCP server's `list_tools()` response.
        Each item expects `{"name": ..., "description": ..., "inputSchema": ...}`.
        """
        for t in mcp_tools:
            self._tool_schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get(
                            "inputSchema", {"type": "object", "properties": {}}
                        ),
                    },
                }
            )
        if executor is not None:
            self._mcp_executor = executor
        self._cached_system_block = None

    def _system_block(self) -> str:
        if self._cached_system_block is not None:
            return self._cached_system_block

        if not self._tool_schemas:
            block = f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"
        else:
            tools_blob = "\n".join(
                json.dumps(schema, ensure_ascii=False) for schema in self._tool_schemas
            )
            block = (
                f"<|im_start|>system\n{self.system_prompt}\n\n"
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                f"<tools>\n{tools_blob}\n</tools>\n\n"
                "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
                "<tool_call>\n"
                '{"name": <function-name>, "arguments": <args-json-object>}\n'
                "</tool_call><|im_end|>\n"
            )
        self._cached_system_block = block
        return block

    def warmup(self) -> float:
        """Pre-evaluates system prompt + tool definitions into the KV cache."""
        t0 = time.perf_counter()
        prefix_tokens = self.llm.tokenize(
            self._system_block().encode("utf-8"), add_bos=False, special=True
        )
        self.llm.reset()
        self.llm.eval(prefix_tokens)
        return (time.perf_counter() - t0) * 1000.0

    def _generate(self, prompt_text: str, max_tokens: int, temperature: float) -> tuple[str, int, float]:
        t0 = time.perf_counter()
        tokens = self.llm.tokenize(prompt_text.encode("utf-8"), add_bos=False, special=True)
        out = self.llm.create_completion(
            prompt=tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
            stop=["<|im_end|>"],
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw_text: str = out["choices"][0]["text"]
        comp_tokens: int = out["usage"]["completion_tokens"]
        return raw_text, comp_tokens, elapsed_ms

    @staticmethod
    def _parse_tool_calls(raw_text: str) -> tuple[str, list[ToolCall]]:
        matches = TOOL_CALL_PATTERN.findall(raw_text)
        calls: list[ToolCall] = []
        for match in matches:
            try:
                payload = json.loads(match)
                args = payload.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    continue
                calls.append(ToolCall(name=payload["name"], arguments=args))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue

        cleaned_content = TOOL_CALL_PATTERN.sub("", raw_text).strip()
        return cleaned_content, calls

    def execute_tool(self, call: ToolCall) -> Any:
        if call.name in self._tool_handlers:
            fn = self._tool_handlers[call.name]
            sig = inspect.signature(fn)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            kwargs = (
                call.arguments
                if accepts_var_kw
                else {k: v for k, v in call.arguments.items() if k in sig.parameters}
            )
            return fn(**kwargs)
        if self._mcp_executor is not None:
            return self._mcp_executor(call.name, call.arguments)
        raise KeyError(f"No handler registered for tool '{call.name}'")

    @staticmethod
    def _format_history(history: list[str] | list[tuple[str, str]] | None) -> str:
        if not history:
            return ""
        chunks: list[str] = []
        for entry in history:
            if isinstance(entry, str):
                chunks.append(entry)
            else:
                u, a = entry
                chunks.append(
                    f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"
                )
        return "".join(chunks)

    def decide(
        self,
        user_prompt: str,
        execute: bool = True,
        max_tokens: int = 160,
        temperature: float = 0.0,
        history: list[tuple[str, str]] | None = None,
    ) -> ServiceResponse:
        """
        Single-hop fast path: decides whether to call tool(s) or reply directly.
        Ideal for MCP routers / API backends where you want structured tool output fast
        without spending a second LLM pass summarizing the result.
        """
        prompt = (
            f"{self._system_block()}"
            f"{self._format_history(history)}"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        raw_text, comp_tokens, elapsed_ms = self._generate(prompt, max_tokens, temperature)
        content, calls = self._parse_tool_calls(raw_text)

        if execute:
            for call in calls:
                call.result = self.execute_tool(call)

        tps = (comp_tokens / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        return ServiceResponse(
            content=content,
            tool_calls=calls,
            latency_ms=elapsed_ms,
            completion_tokens=comp_tokens,
            tokens_per_sec=tps,
        )

    def run(
        self,
        user_prompt: str,
        max_tokens: int = 200,
        temperature: float = 0.0,
        history: list[tuple[str, str]] | None = None,
    ) -> ServiceResponse:
        """
        Full agent loop: calls tool(s) if needed, feeds `<tool_response>` back into
        the warm KV cache, and generates a natural-language final response.
        """
        t_start = time.perf_counter()
        base_prompt = (
            f"{self._system_block()}"
            f"{self._format_history(history)}"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        raw_first, tok_first, _ = self._generate(base_prompt, max_tokens, temperature)
        content, calls = self._parse_tool_calls(raw_first)

        if not calls:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return ServiceResponse(
                content=content,
                tool_calls=[],
                latency_ms=total_ms,
                completion_tokens=tok_first,
                tokens_per_sec=tok_first / (total_ms / 1000.0),
            )

        tool_response_blocks: list[str] = []
        for call in calls:
            call.result = self.execute_tool(call)
            serialized = (
                call.result
                if isinstance(call.result, str)
                else json.dumps(call.result, ensure_ascii=False)
            )
            tool_response_blocks.append(f"\n<tool_response>\n{serialized}\n</tool_response>")

        followup_prompt = (
            f"{base_prompt}{raw_first}<|im_end|>\n"
            f"<|im_start|>user{''.join(tool_response_blocks)}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        raw_final, tok_final, _ = self._generate(followup_prompt, max_tokens, temperature)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        total_tokens = tok_first + tok_final
        return ServiceResponse(
            content=raw_final.strip(),
            tool_calls=calls,
            latency_ms=total_ms,
            completion_tokens=total_tokens,
            tokens_per_sec=total_tokens / (total_ms / 1000.0),
        )

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 220,
        temperature: float = 0.0,
    ) -> ServiceResponse:
        """Direct completion using a custom master prompt (used for Simple RAG)."""
        prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        raw_text, comp_tokens, elapsed_ms = self._generate(prompt, max_tokens, temperature)
        tps = (comp_tokens / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        return ServiceResponse(
            content=raw_text.strip(),
            tool_calls=[],
            latency_ms=elapsed_ms,
            completion_tokens=comp_tokens,
            tokens_per_sec=tps,
        )
