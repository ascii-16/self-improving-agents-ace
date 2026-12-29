from types import SimpleNamespace

from app import agent as agent_module
from app import tools
from app.agent import Agent


def test_agent_uses_system_prompt_without_runtime_playbook_injection(
    monkeypatch,
    tmp_path,
):
    playbook_path = tmp_path / "ace_playbook.json"
    playbook_path.write_text(
        '[{"id":"lesson-1","title":"A lesson","content":"A playbook lesson"}]'
    )
    monkeypatch.setattr(tools, "ACE_PLAYBOOK_PATH", playbook_path)

    events = []
    received_messages = []
    monkeypatch.setattr(agent_module, "record", events.append)

    agent = Agent(system_prompt="Candidate system prompt")

    def fake_chat(messages, tools):
        received_messages.append([dict(message) for message in messages])
        return SimpleNamespace(
            message=SimpleNamespace(tool_calls=[], content="ready")
        )

    agent.llm.chat = fake_chat

    assert agent.run("Reply with only the word ready.") == "ready"
    assert received_messages[0][0] == {
        "role": "system",
        "content": "Candidate system prompt",
    }
    assert not any(
        "playbook lesson" in message.get("content", "")
        for message in received_messages[0]
    )
    assert "ace_lesson_ids" not in events[0]


def test_agent_loads_markdown_prompt_when_not_overridden(monkeypatch):
    monkeypatch.setattr(
        agent_module,
        "load_system_prompt",
        lambda: "Loaded Markdown prompt",
    )

    agent = Agent()

    assert agent.messages[0]["content"] == "Loaded Markdown prompt"


def test_explicit_constraints_filter_only_named_tools():
    assert tools.get_explicitly_forbidden_tools(
        "Do not solve the quoted expression and do not search anything."
    ) == {"calculate", "search_knowledge"}
    assert tools.get_explicitly_forbidden_tools(
        "Do not search, but calculate 4 times 5."
    ) == {"search_knowledge"}
    assert tools.get_explicitly_forbidden_tools(
        "Without using tools, reply ready."
    ) == {"calculate", "search_knowledge"}
