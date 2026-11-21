"""Parses and executes one ReAct tool call. Nothing a tool does may escape as a raw
exception: every failure becomes a ToolExecutionError the model can see and retry."""

import inspect
import json
import re

from src.engine.errors import ToolExecutionError
from src.engine.events import ToolCall, ToolResult
from src.tools.registry import registry
from src.vision import IMAGE_SENTINEL


_EXPECTED_FORMAT = (
    'expected exactly: <tool_call>{"thought": "why", "name": "tool_name", '
    '"arguments": {"arg": "value"}}</tool_call>'
)

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_tool_call(tool_call_json: str) -> tuple[str, dict, str]:
    """Returns (function_name, arguments, thought). Raises ToolExecutionError
    if no JSON object can be recovered or the tool name is missing/placeholder."""
    text = (tool_call_json or "").strip()
    if not text:
        raise ToolExecutionError(f"the <tool_call> tag was empty — {_EXPECTED_FORMAT}")

    tool_info = None
    try:
        tool_info = json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_OBJECT.search(text)
        if match:
            try:
                tool_info = json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    if not isinstance(tool_info, dict):
        raise ToolExecutionError(
            f"could not find a valid JSON object inside <tool_call> — {_EXPECTED_FORMAT}"
        )

    function_name = tool_info.get("name")
    function_args = tool_info.get("arguments", {}) or {}
    thought = str(tool_info.get("thought", "")).strip()

    function_name = str(function_name).strip() if function_name is not None else ""
    if not function_name:
        raise ToolExecutionError(
            f"no real tool name given — use an exact name from the TOOLS list; {_EXPECTED_FORMAT}"
        )
    if not isinstance(function_args, dict):
        raise ToolExecutionError(
            f"'arguments' must be a JSON object of argument names to values — {_EXPECTED_FORMAT}"
        )

    return function_name, function_args, thought


def call_signature(function_name: str, function_args: dict) -> str:
    """Canonical (name, sorted-args-json) key for exact-repeat detection."""
    return function_name, json.dumps(function_args, sort_keys=True)


def execute(function_name: str, function_args: dict, thought: str) -> tuple[list, str]:
    """Runs one tool call. Returns (events, tool_output). Raises
    ToolExecutionError — never any other exception type — on any failure,
    whether that's a validation problem (unknown tool, missing args) or the
    tool function itself misbehaving in any way."""
    events = [ToolCall(name=function_name, arguments=function_args, thought=thought)]

    if function_name not in registry.functions:
        raise ToolExecutionError(
            f"tool '{function_name}' does not exist. Available: {list(registry.functions.keys())}",
            tool_name=function_name,
        )

    required = registry.required_args(function_name)
    missing = [arg for arg in required if arg not in function_args]
    if missing:
        example_args = ", ".join('"%s": "<value>"' % a for a in required)
        example = (
            '{"thought": "why", "name": "%s", "arguments": {%s}}'
            % (function_name, example_args)
        )
        raise ToolExecutionError(
            f"missing required argument(s) {missing} for tool '{function_name}' — "
            f"call it again with ALL of {required} filled in, e.g. {example}",
            tool_name=function_name,
        )

    func = registry.functions[function_name]
    sig = inspect.signature(func)
    has_kwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    sanitized_args = (
        function_args if has_kwargs
        else {k: v for k, v in function_args.items() if k in sig.parameters}
    )

    try:
        tool_output = func(**sanitized_args)
    except Exception as e:
        # Catch-all on purpose: any tool exception must return as a failed observation the
        # model can retry from, not unwind past the engine and kill the session.
        raise ToolExecutionError(f"'{function_name}' failed: {e}", tool_name=function_name)

    if not isinstance(tool_output, str):
        # A tool returning something other than str (a bug in the tool) is
        # the same class of problem — surface it as a failed call rather
        # than let a non-string propagate into message content downstream.
        raise ToolExecutionError(
            f"'{function_name}' returned {type(tool_output).__name__}, expected str",
            tool_name=function_name,
        )

    if tool_output.startswith(IMAGE_SENTINEL):
        image_path = tool_output[len(IMAGE_SENTINEL):].partition("\n")[0]
        shown = f"(image attached, saved at {image_path})"
    else:
        shown = tool_output
    events.append(ToolResult(name=function_name, result=shown, ok=True))

    return events, tool_output
