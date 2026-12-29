from app.prompts import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_PATH,
    load_system_prompt,
    render_system_prompt,
)


def test_system_prompt_loads_from_markdown_with_lessons_section():
    prompt = load_system_prompt()

    assert SYSTEM_PROMPT_PATH.name == "system.md"
    assert prompt == SYSTEM_PROMPT
    assert "## Lessons" in prompt


def test_render_system_prompt_hides_ace_metadata_markers():
    prompt = render_system_prompt(
        "## Lessons\n\n<!-- ace-lesson:p1 -->\n- Keep the lesson."
    )

    assert "ace-lesson" not in prompt
    assert "- Keep the lesson." in prompt
