from pathlib import Path


SYSTEM_PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "system.md"


def load_system_prompt(path: Path = SYSTEM_PROMPT_PATH) -> str:
    return path.read_text(encoding="utf-8").strip()


SYSTEM_PROMPT = load_system_prompt()
