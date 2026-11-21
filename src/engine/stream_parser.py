"""Incremental scanner that turns a raw token stream into typed events."""

import re
from dataclasses import dataclass, field

from src.engine.events import AnswerStart, Thought, Token

_TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_THINK_PATTERN = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)
_FINAL_RESPONSE_PATTERN = re.compile(r"<final_response>\s*(.*?)\s*</final_response>", re.DOTALL)

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_TOOL_CALL_OPEN = "<tool_call>"
_FINAL_RESPONSE_OPEN = "<final_response>"
_FINAL_RESPONSE_CLOSE = "</final_response>"

_TAG_OPENS = (_THINK_OPEN, _TOOL_CALL_OPEN, _FINAL_RESPONSE_OPEN)

# Scripts the small model cannot write reliably; trusted only when a tool (translate)
# produced them this turn. Symbols, punctuation and emoji are outside these ranges.
_FOREIGN_SCRIPT_PATTERN = re.compile(r"[Ͱ-῿⺀-퟿]")

# Small-model failure: the reply is just a leaked chat-role word, or starts with one
# ("user\nI'm Tuffy..."), because the PROTOCOL EXAMPLES contain "User:"/"Assistant:".
# Anchored to the start and a line break so "as a user, you can..." is never touched.
_DEGENERATE_PREFIX_PATTERN = re.compile(
    r"^(user|assistant|system)([\s:.,!?]*$|\s*\n)", re.IGNORECASE
)

_DEGENERATE_HOLDBACK_CHARS = len("assistant") + 2

_WORD_CHAR = re.compile(r"\w")


def is_degenerate_reply(text: str) -> bool:
    stripped = text.strip()
    return (
        not stripped
        # A reply with no word characters ("...", "?!") is filler: treat it as empty. If saved,
        # episodic retrieval would re-inject it and the model would parrot it.
        or not _WORD_CHAR.search(stripped)
        or bool(_DEGENERATE_PREFIX_PATTERN.match(stripped))
    )


def strip_leading_filler_lines(text: str) -> str:
    """Drops leading lines that contain no word characters (a bare '...'
    or '…' the model emits before its real answer). Only whole lines are
    dropped — inline punctuation inside a real sentence is untouched."""
    while "\n" in text:
        first, rest = text.split("\n", 1)
        if first.strip() and not _WORD_CHAR.search(first):
            text = rest.lstrip("\n")
        else:
            break
    return text


@dataclass
class ParseResult:
    full_text: str = ""          # everything received, think blocks stripped
    is_tool_call: bool = False
    tool_call_json: str | None = None
    suppressed_foreign: bool = False
    degenerate_start: bool = False
    dropped_unclosed_think: bool = False  # generation cut off mid-<think>


class StreamParser:
    """One instance per completion call. Feed raw text deltas via `feed()`;
    each call returns a list of events recognized so far (possibly empty).
    Call `finish()` once the underlying stream ends to flush anything still
    held back and get the final ParseResult."""

    def __init__(self, sourced_text: str = "", trust_foreign_script: bool = False):
        # trust_foreign_script is True online (API models can write non-Latin script); the
        # guard targets the small local model. turn_engine sets it from the network mode.
        self._trust_foreign_script = trust_foreign_script
        self._sourced_text = sourced_text
        self._pending = ""
        self._in_think = False
        self._in_final_response = False
        self._tool_call_found = False
        self._suppressed = False
        self._degenerate_start = False
        self._flushed_anything = False
        self._pending_start = ""
        self._full_text = ""
        self._dropped_unclosed_think = False
        self._answer_start_emitted = False

    def _unsourced_foreign(self, text: str) -> bool:
        if self._trust_foreign_script:
            return False
        chars = set(_FOREIGN_SCRIPT_PATTERN.findall(text))
        return any(c not in self._sourced_text for c in chars)

    def _flush(self, text: str, events: list):
        if not text or self._suppressed:
            return
        if not self._flushed_anything:
            self._pending_start += text
            # Drop a filler line before the real answer while it is still held back; once
            # flushed to the screen it cannot be un-shown.
            self._pending_start = strip_leading_filler_lines(self._pending_start)
            has_content = bool(self._pending_start.strip())
            if (not has_content or "\n" not in self._pending_start) and \
                    len(self._pending_start) < _DEGENERATE_HOLDBACK_CHARS:
                return
            if is_degenerate_reply(self._pending_start) or \
                    _DEGENERATE_PREFIX_PATTERN.match(self._pending_start):
                self._suppressed = True
                self._degenerate_start = True
                return
            text = self._pending_start
            self._flushed_anything = True
        if self._unsourced_foreign(text):
            self._suppressed = True
            return
        events.append(Token(text))

    def _flush_final_response(self, text: str, events: list):
        """Streams text known to be inside <final_response>...</final_response>
        directly as Token events - no degenerate-start holdback/buffering,
        since the tag itself is the model's explicit signal this is real
        answer content, not something that might still turn into a stray
        role-label leak. Foreign-script suppression still applies (the
        model still can't reliably hand-write non-Latin script)."""
        if not text or self._suppressed:
            return
        if not self._answer_start_emitted:
            events.append(AnswerStart())
            self._answer_start_emitted = True
            self._flushed_anything = True
        if self._unsourced_foreign(text):
            self._suppressed = True
            return
        events.append(Token(text))

    def feed(self, delta: str) -> list:
        events = []
        if not delta:
            return events
        self._full_text += delta

        if self._suppressed or self._tool_call_found:
            return events

        self._pending += delta

        while True:
            if self._in_think:
                close_idx = self._pending.find(_THINK_CLOSE)
                if close_idx == -1:
                    break
                think_text = self._pending[:close_idx].strip()
                if think_text:
                    events.append(Thought(think_text))
                self._pending = self._pending[close_idx + len(_THINK_CLOSE):]
                self._in_think = False
                continue

            if self._in_final_response:
                close_idx = self._pending.find(_FINAL_RESPONSE_CLOSE)
                if close_idx == -1:
                    # Hold back only the shortest tail that could start the closing tag, so content streams live.
                    safe_len = len(self._pending)
                    for k in range(min(len(_FINAL_RESPONSE_CLOSE), len(self._pending)), 0, -1):
                        if self._pending[-k:] == _FINAL_RESPONSE_CLOSE[:k]:
                            safe_len = min(safe_len, len(self._pending) - k)
                            break
                    if safe_len > 0:
                        self._flush_final_response(self._pending[:safe_len], events)
                        self._pending = self._pending[safe_len:]
                    break
                self._flush_final_response(self._pending[:close_idx], events)
                self._pending = self._pending[close_idx + len(_FINAL_RESPONSE_CLOSE):]
                self._in_final_response = False
                continue

            think_idx = self._pending.find(_THINK_OPEN)
            call_idx = self._pending.find(_TOOL_CALL_OPEN)
            final_idx = self._pending.find(_FINAL_RESPONSE_OPEN)
            candidates = [i for i in (think_idx, call_idx, final_idx) if i != -1]
            if not candidates:
                safe_len = len(self._pending)
                for opener in _TAG_OPENS:
                    for k in range(min(len(opener), len(self._pending)), 0, -1):
                        if self._pending[-k:] == opener[:k]:
                            safe_len = min(safe_len, len(self._pending) - k)
                            break
                if safe_len > 0:
                    self._flush(self._pending[:safe_len], events)
                    self._pending = self._pending[safe_len:]
                break

            first_idx = min(candidates)
            # Text before any tag takes the buffered path; only content inside <final_response>
            # is streamed unbuffered.
            self._flush(self._pending[:first_idx], events)
            if self._suppressed:
                break

            if first_idx == think_idx:
                self._pending = self._pending[first_idx + len(_THINK_OPEN):]
                self._in_think = True
                continue
            elif first_idx == final_idx:
                self._pending = self._pending[first_idx + len(_FINAL_RESPONSE_OPEN):]
                self._in_final_response = True
                continue
            else:
                self._tool_call_found = True
                self._pending = ""
                break

        return events

    def finish(self) -> tuple[list, ParseResult]:
        """Call once the underlying token stream is exhausted. Returns
        (trailing_events, result)."""
        events = []

        if self._in_think:
            # Generation was cut off mid-thought. A <think> block is never answer text, closed or
            # not: drop it and trace it as a thought.
            think_text = self._pending.strip()
            if think_text:
                events.append(Thought(think_text))
            # Also strip it from full_text; _THINK_PATTERN only matches closed pairs.
            open_idx = self._full_text.rfind(_THINK_OPEN)
            if open_idx != -1:
                self._full_text = self._full_text[:open_idx]
            self._pending = ""
            self._in_think = False
            self._dropped_unclosed_think = True

        if self._in_final_response:
            # The closing tag never arrived but the tag opened, so flush what is left as the answer.
            self._flush_final_response(self._pending, events)
            self._pending = ""
            self._in_final_response = False

        if not self._tool_call_found and not self._suppressed and self._pending:
            self._flush(self._pending, events)

        if not self._tool_call_found and not self._suppressed and \
                not self._flushed_anything and self._pending_start:
            if is_degenerate_reply(self._pending_start):
                self._suppressed = True
                self._degenerate_start = True
            else:
                self._flushed_anything = True
                events.append(Token(self._pending_start))

        final_response_match = _FINAL_RESPONSE_PATTERN.search(self._full_text)
        if final_response_match:
            # The tag is the contract: its content is the answer, whatever surrounds it.
            full_text = final_response_match.group(1).strip()
        else:
            full_text = _THINK_PATTERN.sub("", self._full_text).strip()
            # An unclosed <final_response> (caught above) leaves its content
            # in _full_text but with no matching closing tag for the regex
            # to find - fall back to stripping from the open tag onward.
            open_idx = full_text.find(_FINAL_RESPONSE_OPEN)
            if open_idx != -1:
                full_text = full_text[open_idx + len(_FINAL_RESPONSE_OPEN):].strip()

        if not self._tool_call_found:
            # Apply the same filler cleanup to the saved turn, and flag an all-filler reply as
            # degenerate so the engine retries instead of persisting it.
            full_text = strip_leading_filler_lines(full_text).strip()
            if full_text and not _WORD_CHAR.search(full_text):
                full_text = ""
            if not full_text and not self._flushed_anything:
                self._suppressed = True
                self._degenerate_start = True

        tool_call_json = None
        if self._tool_call_found:
            match = _TOOL_CALL_PATTERN.search(self._full_text)
            if match:
                tool_call_json = match.group(1).strip()
            else:
                # The closing tag never arrived but the JSON is often complete: let the tool-call
                # parser dig it out instead of reporting a useless "not valid JSON".
                _, _, tail = self._full_text.partition(_TOOL_CALL_OPEN)
                tool_call_json = tail.strip() or None

        result = ParseResult(
            full_text=full_text,
            is_tool_call=self._tool_call_found,
            tool_call_json=tool_call_json,
            suppressed_foreign=self._suppressed and not self._degenerate_start,
            degenerate_start=self._degenerate_start,
            dropped_unclosed_think=self._dropped_unclosed_think,
        )
        return events, result
