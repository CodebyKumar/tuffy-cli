"""The ReAct loop: Thought -> Action (<tool_call>) -> Observation -> ... ->
final Answer, expressed as one flat generator of TurnEvents."""

import re

from src.memory import add_lesson
from src import network_mode as netmode
from src.engine.errors import ContextOverflowError, OutOfMemoryError, ToolExecutionError
from src.engine.events import Done, Failed, Status, ToolResult
from src.engine.stream_parser import StreamParser
from src.engine import tool_dispatch
from src.llm.base import ProviderError
from src.prompts import templates
from src.tools.registry import registry
from src.vision import IMAGE_SENTINEL

_MAX_TOOL_HOPS = 4

# Deliberately narrow: only clear "I can't do X" refusals, anchored so answers that
# merely discuss capability are not caught. Missing some refusals is fine.
_REFUSAL_PATTERN = re.compile(
    r"\b(i (don'?t|do not) have access to|i (can'?t|cannot) (access|see|view|read)\b"
    r"|could you (please )?(share|provide|paste|send) the)",
    re.IGNORECASE,
)


def _is_untried_refusal(text: str) -> bool:
    return bool(_REFUSAL_PATTERN.search(text))

_FALLBACK_ANSWER = (
    "I wasn't able to finish that with the tools available — could you "
    "rephrase or narrow the request?"
)


def _stream_one_completion(provider, sampling_params, messages, sourced_text=""):
    """Drives one completion through the StreamParser. Yields events live;
    returns the final ParseResult as the return value (still consumed via
    `yield from` at exactly one call site — run_turn below — kept private to
    this module rather than threaded through multiple frames)."""
    parser = StreamParser(sourced_text=sourced_text, trust_foreign_script=not netmode.is_offline())
    stream = provider.stream_completion(messages, **sampling_params)
    for chunk in stream:
        choices = chunk.get("choices")
        if not choices:
            # A trailing usage-only chunk with an empty choices list (some
            # OpenAI-compatible backends emit this) carries no content —
            # skip it instead of indexing into an empty list.
            continue
        delta = choices[0].get("delta", {}).get("content")
        if not delta:
            continue
        for event in parser.feed(delta):
            yield event

    trailing_events, result = parser.finish()
    for event in trailing_events:
        yield event
    return result


def run_turn(provider, sampling_params: dict, messages: list):
    """Runs the full ReAct loop for one user turn against `messages` (mutated
    in place, same contract as the previous implementation — callers pass
    the live session history and get back tool-call scaffolding appended to
    it as hops happen). Always ends in exactly one Done or Failed event."""
    turn_tool_outputs = []
    failed_tools = {}
    seen_calls = set()
    # tool name -> latest successful output, for the "already called this tool" nudge.
    # Separate from seen_calls (full signature): a reworded repeat slips past that.
    tool_last_output: dict[str, str] = {}
    # After an observation, a degenerate reply means the model is spiraling: go straight
    # to a forced final answer instead of piling on retry prompts.
    just_saw_tool_result = False
    # Only offered once per turn - if the model still refuses after being
    # shown the tool list explicitly, repeating the same nudge won't help
    # and risks looping; let it stand on the second refusal instead.
    refusal_retry_offered = False

    try:
        for hop in range(_MAX_TOOL_HOPS):
            is_last_hop = hop == _MAX_TOOL_HOPS - 1
            yield Status("thinking")

            result = yield from _stream_one_completion(
                provider, sampling_params, messages,
                sourced_text="".join(turn_tool_outputs),
            )

            if not result.is_tool_call:
                outcome = _handle_final_text(result, is_last_hop)
                if just_saw_tool_result and outcome in ("retry_degenerate", "retry_foreign"):
                    outcome = "force_final"
                if (
                    outcome == "return_done"
                    and not is_last_hop
                    and not refusal_retry_offered
                    and not just_saw_tool_result
                    and registry.functions
                    and _is_untried_refusal(result.full_text)
                ):
                    outcome = "retry_refusal"
                if outcome == "return_done":
                    yield Done(result.full_text)
                    return
                if outcome == "retry_refusal":
                    yield Status("retrying with tools")
                    messages.append({"role": "assistant", "content": result.full_text})
                    messages.append({
                        "role": "user",
                        "content": templates.refusal_without_tool_correction(registry.tool_lines()),
                    })
                    refusal_retry_offered = True
                    just_saw_tool_result = False
                    continue
                if outcome == "retry_degenerate":
                    yield Status("retrying")
                    messages.append({"role": "user", "content": templates.degenerate_reply_correction()})
                    just_saw_tool_result = False
                    continue
                if outcome == "retry_foreign":
                    yield Status("rewriting via translate")
                    messages.append({"role": "assistant", "content": result.full_text})
                    messages.append({"role": "user", "content": templates.foreign_script_correction()})
                    just_saw_tool_result = False
                    continue
                if outcome == "force_final":
                    text = yield from _final_answer_guaranteed(provider, sampling_params, messages)
                    yield Done(text)
                    return
                # outcome == "return_done_empty": belt-and-suspenders, treat
                # as a real (if blank-ish) answer rather than looping forever
                yield Done(result.full_text)
                return

            messages.append({"role": "assistant", "content": result.full_text})
            just_saw_tool_result = False

            try:
                function_name, function_args, thought = tool_dispatch.parse_tool_call(result.tool_call_json or "")
            except ToolExecutionError as e:
                yield from _handle_tool_failure(str(e), None, is_last_hop, messages, failed_tools)
                if is_last_hop:
                    text = yield from _final_answer_guaranteed(provider, sampling_params, messages)
                    yield Done(text)
                    return
                continue

            if function_name not in registry.functions:
                # A <tool_call> naming no registered tool (blank, hallucinated, "no tool needed")
                # means the model meant to skip the tool: not an error. Purely a registry check.
                messages.append({
                    "role": "user",
                    "content": templates.no_tool_needed_nudge(is_last_hop),
                })
                if is_last_hop:
                    text = yield from _final_answer_guaranteed(provider, sampling_params, messages)
                    yield Done(text)
                    return
                continue

            signature = tool_dispatch.call_signature(function_name, function_args)
            if signature in seen_calls:
                messages.append({
                    "role": "user",
                    "content": templates.repeated_call_blocked(is_last_hop),
                })
                if is_last_hop:
                    text = yield from _final_answer_guaranteed(provider, sampling_params, messages)
                    yield Done(text)
                    return
                continue

            # Same tool, different arguments is legitimate, so it still runs; the observation
            # appended afterwards just reminds the model what the first call returned.
            already_called_reminder = tool_last_output.get(function_name)

            yield Status(f"using {function_name}")
            try:
                tool_events, tool_output = tool_dispatch.execute(function_name, function_args, thought)
            except ToolExecutionError as e:
                yield from _handle_tool_failure(str(e), e.tool_name, is_last_hop, messages, failed_tools)
                if is_last_hop:
                    text = yield from _final_answer_guaranteed(provider, sampling_params, messages)
                    yield Done(text)
                    return
                continue

            for event in tool_events:
                yield event

            seen_calls.add(signature)
            tool_last_output[function_name] = tool_output
            turn_tool_outputs.append(tool_output)
            if function_name in failed_tools:
                add_lesson(
                    f"{function_name}: earlier call failed "
                    f"({failed_tools.pop(function_name)[:120]}); corrected call worked"
                )

            reminder_prefix = (
                templates.same_tool_called_again_prefix(function_name, already_called_reminder)
                if already_called_reminder is not None else ""
            )

            if tool_output.startswith(IMAGE_SENTINEL):
                image_path, _, image_data_uri = tool_output[len(IMAGE_SENTINEL):].partition("\n")
                yield Status("analysing image")
                next_step = reminder_prefix + templates.tool_output_prompt(
                    function_name,
                    f"Image ready and attached below. Saved at: {image_path}. It is already in front of "
                    "you — look at it directly, no further tool call needed to see it.",
                    is_last_hop,
                )
                messages.append(_attach_image({"role": "user", "content": next_step}, image_data_uri))
            else:
                yield Status(f"reading {function_name} result")
                messages.append({
                    "role": "user",
                    "content": reminder_prefix + templates.tool_output_prompt(function_name, tool_output, is_last_hop),
                })
            just_saw_tool_result = True

            if is_last_hop:
                text = yield from _final_answer_guaranteed(provider, sampling_params, messages)
                yield Done(text)
                return

    except OutOfMemoryError as e:
        yield Failed(kind="oom", message=str(e))
    except ContextOverflowError as e:
        yield Failed(kind="context_overflow", message=str(e))
    except ProviderError as e:
        yield Failed(kind="provider", message=str(e))
    except GeneratorExit:
        raise
    except KeyboardInterrupt:
        yield Failed(kind="interrupted", message="Interrupted")


def _handle_final_text(result, is_last_hop: bool) -> str:
    """Classifies a non-tool-call completion into what run_turn should do
    next. Pure function, no side effects, so it's trivially unit-testable."""
    if result.degenerate_start:
        return "force_final" if is_last_hop else "retry_degenerate"
    if result.suppressed_foreign:
        return "force_final" if is_last_hop else "retry_foreign"
    if not result.full_text.strip():
        return "force_final" if is_last_hop else "retry_degenerate"
    return "return_done"


def _handle_tool_failure(error_message: str, tool_name, is_last_hop: bool,
                          messages: list, failed_tools: dict):
    if tool_name:
        failed_tools.setdefault(tool_name, error_message)
    yield ToolResult(name=tool_name or "?", result=error_message, ok=False)
    messages.append({
        "role": "user",
        "content": templates.tool_call_failed(error_message, is_last_hop),
    })


def _final_answer_guaranteed(provider, sampling_params, messages: list):
    """Forces one last completion with an instruction that makes an empty
    reply impossible. Falls back to a fixed sentence if the model still
    produces nothing — that fallback is returned as the answer text (the
    caller appends it to history), matching the previous implementation's
    behavior of standing in for the model rather than ending the turn with
    literally nothing shown."""
    messages.append({"role": "user", "content": templates.force_final_answer()})
    result = yield from _stream_one_completion(provider, sampling_params, messages)
    if not result.full_text.strip() or result.degenerate_start:
        return _FALLBACK_ANSWER
    return result.full_text


def _attach_image(user_message: dict, image_data_uri: str) -> dict:
    return {
        "role": user_message["role"],
        "content": [
            {"type": "image_url", "image_url": {"url": image_data_uri}},
            {"type": "text", "text": user_message["content"]},
        ],
    }
