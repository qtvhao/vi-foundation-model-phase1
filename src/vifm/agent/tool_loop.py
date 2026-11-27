"""Minimal tool-calling loop for the Mac Mini demo (gate G5).

The model emits tool calls as
    <tool_call>{"name": "factorint", "arguments": {"n": 8139881}}</tool_call>
The loop executes allow-listed tools only, appends
    <tool_result>{...}</tool_result>
and asks the model to continue, up to ``max_steps`` calls.

Backends are plain callables ``generate(prompt: str) -> str`` so the same loop
runs with MLX on the Mac, transformers on a GPU, or a scripted fake in tests.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from .tools import TOOL_SCHEMAS, ToolError, call_tool

TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

SYSTEM_PROMPT = (
    "You can call these tools: " + json.dumps(TOOL_SCHEMAS) + "\n"
    "To call a tool, output exactly <tool_call>{\"name\": ..., \"arguments\": {\"n\": ...}}</tool_call> and stop. "
    "When a computation is long, call a tool instead of guessing. "
    "Put the final answer in \\boxed{}."
)

Generate = Callable[[str], str]


@dataclass
class Trace:
    transcript: str
    tool_calls: list[dict] = field(default_factory=list)
    invalid_calls: int = 0
    steps: int = 0
    final: str = ""


def run(generate: Generate, question: str, max_steps: int = 4) -> Trace:
    transcript = f"{SYSTEM_PROMPT}\n\nUser: {question}\nAssistant: "
    trace = Trace(transcript=transcript)
    for _ in range(max_steps + 1):
        out = generate(trace.transcript)
        trace.steps += 1
        trace.transcript += out
        m = TOOL_CALL.search(out)
        if not m:
            trace.final = out
            return trace
        try:
            call = json.loads(m.group(1))
            result = call_tool(call.get("name"), call.get("arguments"))
            trace.tool_calls.append({"call": call, "result": result})
            payload = json.dumps(result)
        except (json.JSONDecodeError, ToolError, AttributeError) as exc:
            trace.invalid_calls += 1
            payload = json.dumps({"error": str(exc)})
        trace.transcript += f"\n<tool_result>{payload}</tool_result>\nAssistant: "
    trace.final = ""  # ran out of steps without a final answer
    return trace


def mlx_backend(model_path: str, max_tokens: int = 256) -> Generate:  # pragma: no cover - needs Apple Silicon
    """Backend for the Mac Mini demo. Requires ``pip install mlx-lm``."""
    from mlx_lm import generate, load

    model, tokenizer = load(model_path)

    def _gen(prompt: str) -> str:
        text = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens)
        return text.split("</tool_call>")[0] + "</tool_call>" if "<tool_call>" in text else text

    return _gen


def hf_backend(model_name: str, max_new_tokens: int = 256) -> Generate:  # pragma: no cover - needs weights
    """Backend for GPU runs. Requires ``pip install transformers torch``."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")

    def _gen(prompt: str) -> str:
        ids = tok(prompt, return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return text.split("</tool_call>")[0] + "</tool_call>" if "<tool_call>" in text else text

    return _gen
