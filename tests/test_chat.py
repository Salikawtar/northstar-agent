"""The chat command (python -m northstar.agent.chat): offline, no key, nothing spent."""
import pytest

from northstar.agent import chat


@pytest.fixture(autouse=True)
def replay_only(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("NORTHSTAR_LLM_MODE", "replay")


def test_a_dataset_chat_replays_with_its_routing():
    out = chat.replay_dataset_chat("v3_0009")
    assert out["person_needed"] and out["reason"] == "safety" and out["handed_to"].startswith("roadside")
    assert out["path"] == "fast_path" and out["reply"] and out["chat"][0]["who"] == "customer"


def test_a_chat_that_reaches_a_desk_shows_the_desk():
    out = chat.replay_dataset_chat("v3_0002")
    assert not out["person_needed"] and out["path"] == "warranty_recall" and out["language"] == "fr"


def test_a_new_message_without_a_key_explains_instead_of_failing(capsys):
    assert chat.main(["--message", "Hello, can I book an oil change for Friday?"]) == 1
    assert "OPENROUTER_API_KEY" in capsys.readouterr().out


def test_from_chat_prints_json(capsys):
    assert chat.main(["--from-chat", "v3_0009", "--json"]) == 0
    assert '"handed_to": "roadside (emergency)"' in capsys.readouterr().out
