import re
from pathlib import Path


SYSTEM_PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "system.md"
ACE_LESSON_MARKER = re.compile(r"(?m)^<!-- ace-lesson:[^>]+ -->\n?")


def render_system_prompt(markdown: str) -> str:
    return ACE_LESSON_MARKER.sub("", markdown).strip()


def load_system_prompt(path: Path = SYSTEM_PROMPT_PATH) -> str:
    return render_system_prompt(path.read_text(encoding="utf-8"))


SYSTEM_PROMPT = load_system_prompt()
