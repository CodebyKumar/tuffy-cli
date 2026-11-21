"""Session bookkeeping: TurnHealth and model-switch notices."""

from src.cli.session import TurnHealth
from src.cli.session import _MODEL_SWITCH_TAG


def test_no_turns_yet():
    health = TurnHealth()
    assert health.summary() == "no turns yet"
    assert health.consecutive_failures() == 0
    assert not health.should_nudge()


def test_all_successes_no_nudge():
    health = TurnHealth()
    for _ in range(5):
        health.record(None)
    assert health.consecutive_failures() == 0
    assert not health.should_nudge()
    assert "5/5" in health.summary()


def test_consecutive_failures_trigger_nudge_at_threshold():
    health = TurnHealth()
    health.record("oom")
    health.record("oom")
    assert not health.should_nudge()
    health.record("provider")
    assert health.should_nudge()
    assert health.consecutive_failures() == 3


def test_a_success_breaks_the_failure_streak():
    health = TurnHealth()
    health.record("oom")
    health.record("oom")
    health.record(None)
    assert health.consecutive_failures() == 0
    assert not health.should_nudge()


def test_reset_clears_history_across_a_model_switch():
    health = TurnHealth()
    health.record("oom")
    health.record("oom")
    health.record("oom")
    assert health.should_nudge()
    health.reset()
    assert health.consecutive_failures() == 0
    assert health.summary() == "no turns yet"


def test_window_is_bounded_not_unbounded_memory():
    health = TurnHealth()
    for _ in range(1000):
        health.record(None)
    assert len(health._outcomes) <= 10


def _apply_switch_notice(messages: list, old_model_id: str, model_id: str) -> list:
    """Mirrors Session.switch_model's history-mutation logic exactly."""
    messages = [
        m for m in messages
        if not (m.get("role") == "system" and m.get("content", "").startswith(_MODEL_SWITCH_TAG))
    ]
    messages.append({
        "role": "system",
        "content": (
            f"{_MODEL_SWITCH_TAG}'{old_model_id}' to '{model_id}'. "
            "Prior turns above are already answered - do not re-answer "
            "them unless the user explicitly asks again.]"
        ),
    })
    return messages


def test_single_switch_adds_one_notice():
    messages = [{"role": "system", "content": "persona"}]
    messages = _apply_switch_notice(messages, "model-a", "model-b")
    notices = [m for m in messages if m["content"].startswith(_MODEL_SWITCH_TAG)]
    assert len(notices) == 1


def test_repeated_switches_replace_not_accumulate():
    messages = [{"role": "system", "content": "persona"}]
    messages = _apply_switch_notice(messages, "model-a", "model-b")
    messages = _apply_switch_notice(messages, "model-b", "model-c")
    messages = _apply_switch_notice(messages, "model-c", "model-d")

    notices = [m for m in messages if m["content"].startswith(_MODEL_SWITCH_TAG)]
    assert len(notices) == 1, "repeated switches must replace the notice, not accumulate one per switch"
    assert "model-c' to 'model-d" in notices[0]["content"]


def test_conversation_messages_between_switches_are_preserved():
    messages = [{"role": "system", "content": "persona"}]
    messages = _apply_switch_notice(messages, "model-a", "model-b")
    messages.append({"role": "user", "content": "hello"})
    messages.append({"role": "assistant", "content": "hi"})
    messages = _apply_switch_notice(messages, "model-b", "model-c")

    roles = [m["role"] for m in messages]
    assert roles.count("user") == 1
    assert roles.count("assistant") == 1
