import pytest

from vifm.agent.tool_loop import run
from vifm.agent.tools import ToolError, call_tool
from vifm.evals.factor_eval import grade


def scripted(outputs):
    it = iter(outputs)
    return lambda prompt: next(it)


def test_tool_call_then_answer():
    gen = scripted([
        '<tool_call>{"name": "factorint", "arguments": {"n": 8139881}}</tool_call>',
        "The factors are 1627 and 5003, so \\boxed{5003}",
    ])
    trace = run(gen, "What is the largest prime divisor of 8139881?")
    assert trace.tool_calls[0]["result"]["factors"] == {"1627": 1, "5003": 1}
    assert trace.invalid_calls == 0
    assert grade(trace.final, "5003") == 1


def test_invalid_call_is_reported_not_executed():
    gen = scripted([
        '<tool_call>{"name": "os.system", "arguments": {"n": 1}}</tool_call>',
        "\\boxed{5003}",
    ])
    trace = run(gen, "q")
    assert trace.invalid_calls == 1 and trace.tool_calls == []
    assert "unknown tool" in trace.transcript


def test_runs_out_of_steps():
    call = '<tool_call>{"name": "isprime", "arguments": {"n": 5003}}</tool_call>'
    trace = run(lambda p: call, "q", max_steps=2)
    assert trace.final == "" and len(trace.tool_calls) == 3


@pytest.mark.parametrize("args", [{"n": True}, {"n": 1}, {"n": "abc"}, {"n": 10 ** 40}, {"n": 5, "x": 1}])
def test_tool_input_validation(args):
    with pytest.raises(ToolError):
        call_tool("factorint", args)
