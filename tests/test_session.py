"""Session bookkeeping: TurnHealth and model-switch notices."""

import pytest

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


class TestNetworkFollowsModel:
    def test_local_model_is_offline_and_api_model_is_online(self, monkeypatch):
        from src import embedder, network_mode as netmode
        from src.cli.session import _follow_model

        monkeypatch.setattr(embedder, "prepare", lambda **kw: "ready")
        netmode.set_mode("offline")
        _follow_model("gpt-oss-120b-groq")
        assert not netmode.is_offline()
        _follow_model("qwen3vl-2b-instruct-q4km")
        assert netmode.is_offline()

    def test_embedder_policy_only_changes_when_the_mode_flips(self, monkeypatch):
        from src import embedder, network_mode as netmode
        from src.cli.session import _follow_model

        calls = []
        monkeypatch.setattr(embedder, "prepare", lambda **kw: calls.append(kw["offline"]))
        netmode.set_mode("offline")
        _follow_model("qwen3vl-2b-instruct-q4km")      # already offline: nothing to do
        _follow_model("gpt-oss-20b-groq")
        assert calls == [False]


def test_bundled_scratchpad_skill_is_discovered_without_a_user_skills_folder():
    from src.skills.loader import discover_skills

    assert "scratchpad" in discover_skills()


class TestStartupModelFallback:
    def _main(self, monkeypatch, loadable):
        import main

        tried = []

        def fake_session(model_id):
            tried.append(model_id)
            if model_id not in loadable:
                raise FileNotFoundError(f"no weights for {model_id}")
            return model_id

        monkeypatch.setattr(main, "Session", fake_session)
        return main, tried

    def test_falls_back_to_the_api_model_when_no_local_weights_exist(self, monkeypatch):
        main, tried = self._main(monkeypatch, loadable={"gpt-oss-120b-groq"})
        assert main._open_session("qwen3vl-2b-instruct-q80") == "gpt-oss-120b-groq"
        assert tried == ["qwen3vl-2b-instruct-q80", "qwen3vl-2b-instruct-q4km", "gpt-oss-120b-groq"]

    def test_exits_with_guidance_when_nothing_loads(self, monkeypatch, capsys):
        main, _ = self._main(monkeypatch, loadable=set())
        with pytest.raises(SystemExit):
            main._open_session("qwen3vl-2b-instruct-q4km")
        assert "install.sh" in capsys.readouterr().out
