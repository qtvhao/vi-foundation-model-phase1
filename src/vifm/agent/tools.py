"""Allow-listed math tools the model may call.

Security note: the model never gets arbitrary code execution. Each tool is a
pure function with validated integer arguments and an input-size cap, so a
malicious or confused tool call cannot read files, hit the network, or hang the
demo machine.
"""
from __future__ import annotations

from typing import Callable

from sympy import factorint, isprime

MAX_DIGITS = 30  # factorint on 30-digit inputs is still fast enough for a live demo


class ToolError(ValueError):
    pass


def _as_int(value, name: str) -> int:
    if isinstance(value, bool):
        raise ToolError(f"{name} must be an integer")
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ToolError(f"{name} must be an integer") from exc
    if n < 2:
        raise ToolError(f"{name} must be >= 2")
    if len(str(n)) > MAX_DIGITS:
        raise ToolError(f"{name} has more than {MAX_DIGITS} digits")
    return n


def tool_factorint(n) -> dict:
    n = _as_int(n, "n")
    return {"n": n, "factors": {str(p): e for p, e in sorted(factorint(n).items())}}


def tool_isprime(n) -> dict:
    n = _as_int(n, "n")
    return {"n": n, "is_prime": bool(isprime(n))}


def tool_largest_prime_factor(n) -> dict:
    n = _as_int(n, "n")
    return {"n": n, "largest_prime_factor": max(factorint(n))}


TOOLS: dict[str, Callable[..., dict]] = {
    "factorint": tool_factorint,
    "isprime": tool_isprime,
    "largest_prime_factor": tool_largest_prime_factor,
}

TOOL_SCHEMAS = [
    {"name": name, "description": fn.__name__.replace("tool_", ""),
     "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}
    for name, fn in TOOLS.items()
]


def call_tool(name: str, arguments: dict) -> dict:
    if name not in TOOLS:
        raise ToolError(f"unknown tool {name!r}; allowed: {sorted(TOOLS)}")
    if not isinstance(arguments, dict) or set(arguments) != {"n"}:
        raise ToolError("arguments must be exactly {'n': <integer>}")
    return TOOLS[name](arguments["n"])
