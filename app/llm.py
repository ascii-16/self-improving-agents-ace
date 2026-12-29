
import ollama

EXECUTION_MODEL = "qwen3.5:4b"
OPTIMIZER_MODEL = "qwen3.5:9b-q4_K_M"


class OllamaClient:

    def __init__(self, model: str = EXECUTION_MODEL):
        self.model = model
        self.client = ollama.Client(host="http://localhost:11434")

    def chat(
        self,
        messages: list,
        tools: list | None = None,
        format: str | dict | None = None,
        think: bool | str | None = None,
    ):
        kwargs = {
            "model": self.model,
            "messages": messages,
            "tools": tools or [],
            "options": {
                "temperature": 0.2,
                "num_ctx": 8192,
            },
        }

        if format is not None:
            kwargs["format"] = format

        if think is not None:
            kwargs["think"] = think

        return self.client.chat(**kwargs)
