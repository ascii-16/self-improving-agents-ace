from app.prompts import SYSTEM_PROMPT, SYSTEM_PROMPT_PATH, load_system_prompt


def test_system_prompt_loads_from_markdown_with_lessons_section():
    prompt = load_system_prompt()

    assert SYSTEM_PROMPT_PATH.name == "system.md"
    assert prompt == SYSTEM_PROMPT
    assert "## Lessons" in prompt
    assert "No globally promoted lessons yet." in prompt
