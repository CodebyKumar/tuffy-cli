"""Error taxonomy for the turn engine: every failure that ends a turn is one of these
or src.llm.base.ProviderError. Adapters and the dispatcher translate what they catch."""


class TurnError(Exception):
    """Base for every turn-ending failure the engine understands."""


class OutOfMemoryError(TurnError):
    """The local backend's decode call failed under memory pressure. Only
    raised by provider adapters that can positively identify this condition
    (see llama_cpp_provider.py) — never inferred from a bare exception type
    at the engine level."""


class ContextOverflowError(TurnError):
    """The assembled prompt (system message + history + this turn's ReAct
    hops) exceeded the model's context window. Distinct from
    OutOfMemoryError: this is a sizing problem the turn can recover from by
    dropping older history, not a resource-pressure problem the machine
    needs to resolve. llama.cpp raises a bare ValueError for this — only the
    provider adapter that can positively identify it is allowed to
    translate it, same rule as OutOfMemoryError above."""


class ToolExecutionError(TurnError):
    """A tool call could not be parsed or its function raised. Carries the
    tool name (when known) so the loop can record a self-correction lesson,
    and is raised for EVERY exception a tool function can produce — not just
    TypeError — so a buggy tool can never take down the session."""

    def __init__(self, message: str, tool_name: str | None = None):
        super().__init__(message)
        self.tool_name = tool_name
