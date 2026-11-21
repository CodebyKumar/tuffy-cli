"""Runs one user turn to completion: builds the message list, drives
src.engine.turn_engine.run_turn, and renders each TurnEvent as it arrives —
spinner label updates, trace lines (thoughts/tool calls/results), live
answer tokens — then folds the result back into session history."""

import json
import os

import src.memory as memory
from src.cli.session import Session, keep_only_latest_image, trim_history, compact_turn
from src.cli.display import Spinner, C_AI, C_BLUE, C_DIM, C_RESET, C_USER, C_WARN, CLEAR_LINE
from src.engine import turn_engine
from src.engine.events import AnswerStart, Done, Failed, Status, Thought, Token, ToolCall, ToolResult

_DEBUG_CONTEXT_ENV = "TUFFY_DEBUG_CONTEXT"


def _dump_debug_context(user_input: str, messages: list) -> None:
    """When TUFFY_DEBUG_CONTEXT=<path> is set, appends the exact system
    prompt and full message history sent for this turn to that file — a
    ground-truth trace of what the model actually saw, for diagnosing
    memory/context bugs (garbled facts, stale retrieval, runaway history
    growth) that are invisible from the rendered chat transcript alone.
    No-op (and no file I/O) when the env var isn't set."""
    path = os.environ.get(_DEBUG_CONTEXT_ENV)
    if not path:
        return
    with open(path, "a") as f:
        f.write(f"\n{'='*80}\nUSER: {user_input}\n{'-'*80}\n")
        f.write(f"SYSTEM MESSAGE:\n{messages[0]['content']}\n")
        f.write(f"{'-'*80}\nFULL HISTORY ({len(messages)} messages):\n")
        for i, m in enumerate(messages):
            content = m.get("content")
            if isinstance(content, list):
                content = "[multipart/image content]"
            f.write(f"  [{i}] {m.get('role')}: {str(content)[:300]}\n")


def _run_turn_events(session: Session, user_input: str):
    """Generator doing the turn work: history trimming, the engine run, health/memory
    bookkeeping and rollback on failure. Shared by run_turn (renders to stdout) and
    tuffy_core.run_turn_stream (yields events); callers inspect session state afterwards."""
    plan = memory.mem.context(user_input)

    messages = session.messages
    messages[0] = session.system_message(context_plan=plan)
    _dump_debug_context(user_input, messages)
    user_message = {"role": "user", "content": user_input}
    pending_image = session.pending_image_data_uri
    if pending_image:
        user_message = session.agent.attach_image(user_message, pending_image)
    messages.append(user_message)
    keep_only_latest_image(messages)
    session.messages = messages = trim_history(messages, plan.keep_turns)
    turn_start = len(messages) - 1

    full_response = ""
    outcome_failed = None

    try:
        with memory.mem.pause():
            event_stream = turn_engine.run_turn(session.agent.provider, session.agent.sampling_params, messages)
            for event in event_stream:
                yield event
                if isinstance(event, Token):
                    full_response += event.text
                elif isinstance(event, ToolResult):
                    session.note_captured_image(event.name, event.result)
                elif isinstance(event, Done):
                    full_response = event.full_text
                elif isinstance(event, Failed):
                    outcome_failed = event
    except KeyboardInterrupt:
        outcome_failed = Failed(kind="interrupted", message="Interrupted")
        yield outcome_failed

    if outcome_failed is not None:
        session.health.record(outcome_failed.kind)
        del messages[turn_start:]
        if outcome_failed.kind == "context_overflow":
            # The existing history alone overflowed, so rolling back this turn is not enough:
            # hard-trim now or the next turn hits the same wall.
            session.messages = messages = trim_history(messages, keep_turns=1)
        return

    # The pending image is only cleared once the turn actually succeeded —
    # a failure above leaves it in place so the user doesn't have to
    # re-attach it before retrying.
    session.pending_image_data_uri = None

    if not full_response.strip():
        # Should not happen (the engine forces an answer), but never save a blank turn.
        del messages[turn_start:]
        session.health.record("empty")
        yield Failed(kind="empty", message="No response generated", recoverable=True)
        return

    messages.append({"role": "assistant", "content": full_response})
    # Drop this turn's ReAct intermediates (tool drafts/observations) — the
    # final answer carries what mattered, and stale tool dumps slow every
    # later turn. Trace mode already showed them live; nothing is lost.
    compact_turn(messages, turn_start)
    session.health.record(None)

    memory.mem.record(user_input, full_response)


def run_turn(session: Session, user_input: str, on_token=None, should_stop=None) -> bool:
    """Runs one user turn to completion, rendering each event to stdout as
    it arrives. Returns False if generation was interrupted/failed and the
    turn was rolled back, True otherwise."""
    renderer = _TurnRenderer(verbose=getattr(session, "trace", False))
    outcome_failed = None

    events = _run_turn_events(session, user_input)
    interrupted = False     # throw once only: a second throw would skip the rollback code
    try:
        event = next(events, None)
        while event is not None:
            renderer.render(event)
            if isinstance(event, Token) and on_token:
                on_token(event.text)
            if isinstance(event, Failed):
                outcome_failed = event
            try:
                if should_stop and not interrupted and should_stop():
                    interrupted = True
                    # Lands in _run_turn_events' KeyboardInterrupt handler, which rolls back.
                    event = events.throw(KeyboardInterrupt)
                else:
                    event = next(events, None)
            except (StopIteration, KeyboardInterrupt):
                event = None
    finally:
        renderer.finish()

    if outcome_failed is not None:
        # Printed under the turn's existing "AI ❯" prefix so the transcript alternates cleanly.
        renderer.print_under_prefix(_failure_message(outcome_failed))
        if outcome_failed.kind != "empty" and session.health.should_nudge():
            print(
                f"{C_DIM}[{session.health.consecutive_failures()} failed turns in a row on "
                f"this model — try /models to switch, or /status for details.]{C_RESET}"
            )
        print()
        return False

    print("\n")
    return True


def _failure_message(failure: Failed) -> str:
    """The one line shown in place of an answer when a turn ends in Failed.
    Returns it instead of printing it so the caller can put it under the
    turn's existing "AI ❯" prefix; the OOM branch's memory-pressure report is
    a real side effect of *observing* the failure, so it stays here."""
    if failure.kind == "oom":
        memory.mem.report_pressure()
        return (
            f"{C_DIM}[Generation failed: {failure.message}. The machine is likely low on "
            f"memory — close some apps and try again.]{C_RESET}"
        )
    if failure.kind == "context_overflow":
        return (
            f"{C_DIM}[Generation failed: the conversation grew too long for this model's "
            f"context window. Trimming older history — try again.]{C_RESET}"
        )
    if failure.kind == "empty":
        return f"{C_DIM}[No response generated — turn discarded, try again]{C_RESET}"
    if failure.kind == "interrupted":
        return f"{C_DIM}[{failure.message}]{C_RESET}"
    return f"{C_DIM}[Generation failed: {failure.message}]{C_RESET}"


def _one_line(value, limit: int) -> str:
    """`value` as a single line of at most `limit` characters."""
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class _TurnRenderer:
    """Owns the spinner and the 'has AI ❯ been printed yet this turn' state
    — both turn-scoped, both used only here, instead of being split across
    Session attributes (trace_printed, active_spinner) that every other
    piece of code had to know not to touch mid-turn."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose      # full thought/call/result lines instead of one-line summaries
        self.spinner = Spinner()
        self.spinner.start()
        self._prompt_printed = False
        self._answer_started = False

    def _print_prompt_prefix(self):
        if not self._prompt_printed:
            print(f"{CLEAR_LINE}{C_AI}AI ❯{C_RESET} ", end="", flush=True)
            self._prompt_printed = True
        else:
            print(CLEAR_LINE, end="", flush=True)

    def _trace(self, line: str):
        """Prints one permanent trace line, pausing the spinner around it."""
        self.spinner.stop(show_prompt=False)
        self._print_prompt_prefix()
        print(line, flush=True)
        self.spinner.start()

    def render(self, event):
        if isinstance(event, Status):
            self.spinner.set_label(event.label)
        elif isinstance(event, Thought):
            if self.verbose:
                self._trace(f"{C_BLUE}[thought] {event.text}{C_RESET}")
        elif isinstance(event, ToolCall):
            if self.verbose:
                # The call's own "thought" is printed as a permanent line, not spinner text.
                if event.thought:
                    self._trace(f"{C_BLUE}[thought] {event.thought}{C_RESET}")
                args_json = json.dumps(event.arguments, ensure_ascii=False)
                self._trace(f"{C_WARN}[execute] {event.name}({args_json}){C_RESET}")
            else:
                args = ", ".join(f"{k}={_one_line(v, 30)}" for k, v in event.arguments.items())
                self._trace(f"{C_WARN}▸ {event.name}{C_RESET}{C_DIM}({_one_line(args, 60)}){C_RESET}")
        elif isinstance(event, ToolResult):
            if self.verbose:
                self._trace(f"{C_USER if event.ok else C_WARN}[result] {event.result}{C_RESET}")
            elif event.ok:
                self._trace(f"{C_DIM}  ↳ {_one_line(event.result, 90)}{C_RESET}")
            else:
                self._trace(f"{C_WARN}  ✗ {_one_line(event.result, 90)}{C_RESET}")
        elif isinstance(event, AnswerStart):
            # A hard boundary: retire the spinner and print the prefix before any answer text, so
            # a spinner redraw cannot race with streaming tokens.
            if not self._answer_started:
                self._answer_started = True
                self.spinner.stop(show_prompt=False)
                self._print_prompt_prefix()
        elif isinstance(event, Token):
            if not self._answer_started:
                # Fallback for replies that never used <final_response>: same handoff on the first Token.
                self._answer_started = True
                self.spinner.stop(show_prompt=False)
                self._print_prompt_prefix()
            print(event.text, end="", flush=True)
        # Done/Failed carry no direct rendering here — turn.py prints the
        # final newline/error message itself once the loop ends.

    def finish(self):
        # show_prompt=False: a failed turn's spinner would otherwise leave a second "AI ❯";
        # print_under_prefix prints it once.
        self.spinner.stop(show_prompt=False)

    def print_under_prefix(self, text: str):
        """Prints a trailing line (a failure notice) as part of this turn's
        answer block: reuses the turn's existing "AI ❯" prefix if trace lines
        or answer tokens already printed one, otherwise prints it now."""
        if self._answer_started or self._prompt_printed:
            print()
        self._print_prompt_prefix()
        print(text, flush=True)
