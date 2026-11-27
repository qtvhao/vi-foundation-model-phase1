"""Minimal tool-calling loop for the Mac Mini demo (gate G5).

The model emits tool calls as
    <tool_call>{"name": "factorint", "arguments": {"n": 8139881}}</tool_call>
The loop executes allow-listed tools only, appends a ``tool`` message with the
result and asks the model to continue, up to ``max_steps`` calls.

Review 01 (F7) changes:
- Conversations are kept as chat messages and rendered by a ``render`` hook.
  Use the model's own chat template (``chat_template_renderer``) and generate the
  SFT tool-call data with the SAME renderer, so there is one source of truth.
- Backends take ``temperature`` and ``seed`` so G5 ("19/20 sampled runs at
  temperature 0.7") is measurable; greedy decoding gives 20 identical answers.
- Generation is cut at ``</tool_call>`` so the model cannot write a fake tool result.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from .tools import TOOL_SCHEMAS, ToolError, call_tool

TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
STOP = "</tool_call>"

SYSTEM_PROMPT = (
    "You can call these tools: " + json.dumps(TOOL_SCHEMAS) + "\n"
    "To call a tool, output exactly <tool_call>{\"name\": ..., \"arguments\": {\"n\": ...}}</tool_call> and stop. "
    "When a computation is long, call a tool instead of guessing. "
    "Put the final answer in \\boxed{}."
)

Generate = Callable[[str], str]
Render = Callable[[list[dict]], str]


def plain_renderer(messages: list[dict]) -> str:
    """Fallback format for base models without a chat template."""
    names = {"system": "", "user": "User: ", "assistant": "Assistant: ", "tool": "<tool_result>"}
    parts = []
    for m in messages:
        if m["role"] == "tool":
            parts.append(f"<tool_result>{m['content']}</tool_result>")
        else:
            parts.append(names[m["role"]] + m["content"])
    return "\n".join(parts) + "\nAssistant: "


def chat_template_renderer(tokenizer) -> Render:
    """Render with the model's own chat template (transformers / mlx-lm tokenizers)."""
    def _render(messages: list[dict]) -> str:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return _render


def cut_at_stop(text: str) -> str:
    i = text.find(STOP)
    return text if i < 0 else text[: i + len(STOP)]


@dataclass
class Trace:
    messages: list[dict]
    tool_calls: list[dict] = field(default_factory=list)
    invalid_calls: int = 0
    steps: int = 0
    final: str = ""
    seed: int | None = None

    @property
    def transcript(self) -> str:
        return plain_renderer(self.messages)


def run(generate: Generate, question: str, max_steps: int = 4, render: Render = plain_renderer,
        seed: int | None = None) -> Trace:
    trace = Trace(messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}],
                  seed=seed)
    for _ in range(max_steps + 1):
        out = cut_at_stop(generate(render(trace.messages)))
        trace.steps += 1
        trace.messages.append({"role": "assistant", "content": out})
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
        trace.messages.append({"role": "tool", "content": payload})
    trace.final = ""  # ran out of steps without a final answer
    return trace


def sampled_runs(make_generate: Callable[[int], Generate], question: str, n: int = 20, **kw) -> list[Trace]:
    """G5 protocol: n independent sampled runs, one seed each, seeds logged in each Trace."""
    return [run(make_generate(seed), question, seed=seed, **kw) for seed in range(n)]


def mlx_backend(model_path: str, max_tokens: int = 256, temperature: float = 0.0,
                seed: int | None = None):  # pragma: no cover - needs Apple Silicon
    """Mac Mini backend. Requires ``pip install mlx-lm``; verify the sampler API for your pinned version.

    Returns (generate, render) so callers use the model's own chat template.
    """
    import mlx.core as mx
    from mlx_lm import generate, load

    model, tokenizer = load(model_path)
    kwargs = {}
    if temperature > 0:
        from mlx_lm.sample_utils import make_sampler
        kwargs["sampler"] = make_sampler(temp=temperature)
    if seed is not None:
        mx.random.seed(seed)

    def _gen(prompt: str) -> str:
        return cut_at_stop(generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, **kwargs))

    return _gen, chat_template_renderer(tokenizer)


def hf_backend(model_name: str, max_new_tokens: int = 256, temperature: float = 0.0,
               seed: int | None = None):  # pragma: no cover - needs weights
    """GPU backend. Requires ``pip install transformers torch``. Returns (generate, render)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")

    def _gen(prompt: str) -> str:
        if seed is not None:
            torch.manual_seed(seed)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        sample = dict(do_sample=True, temperature=temperature) if temperature > 0 else dict(do_sample=False)
        out = model.generate(**ids, max_new_tokens=max_new_tokens, **sample)
        return cut_at_stop(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))

    return _gen, chat_template_renderer(tok)
