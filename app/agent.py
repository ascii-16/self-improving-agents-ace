
from uuid import uuid4

from app.llm import OllamaClient
from app.tools import (
    TOOL_SCHEMAS,
    TOOL_REGISTRY,
    get_explicitly_forbidden_tools,
)
from app.trace import record
from app.prompts import load_system_prompt


class Agent:
    def __init__(self, system_prompt: str | None = None):
        self.llm = OllamaClient()
        self.messages = [
            {
                "role": "system",
                "content": (
                    system_prompt
                    if system_prompt is not None
                    else load_system_prompt()
                ),
            }
        ]
        self.last_execution_id = None

    def run(self, user_input: str, task_id: str | None = None):
        execution_id = str(uuid4())
        self.last_execution_id = execution_id

        context = {
            "execution_id": execution_id,
            "task_id": task_id,
        }
        forbidden_tools = get_explicitly_forbidden_tools(user_input)
        available_tools = [
            tool_schema
            for tool_schema in TOOL_SCHEMAS
            if tool_schema["function"]["name"] not in forbidden_tools
        ]
        available_tool_names = {
            tool_schema["function"]["name"]
            for tool_schema in available_tools
        }

        self.messages.append({
            "role": "user",
            "content": user_input,
        })

        record({
            **context,
            "event": "task_started",
            "input": user_input,
            "model": self.llm.model,
            "forbidden_tools": sorted(forbidden_tools),
        })

        messages = self.messages
        max_iterations = 8

        try:
            for iteration in range(max_iterations):
                response = self.llm.chat(
                    messages=messages,
                    tools=available_tools,
                )

                message = response.message
                self.messages.append(message)

                if not message.tool_calls:
                    output = message.content or ""

                    record({
                        **context,
                        "event": "task_completed",
                        "input": user_input,
                        "output": output,
                        "iterations": iteration + 1,
                    })

                    return output

                for tool_call in message.tool_calls:
                    tool_call_id = str(uuid4())

                    name = tool_call.function.name
                    arguments = tool_call.function.arguments

                    record({
                        **context,
                        "event": "tool_called",
                        "tool_call_id": tool_call_id,
                        "tool": name,
                        "arguments": arguments,
                        "iteration": iteration,
                    })

                    if name not in available_tool_names:
                        result = {"error": "Tool is unavailable for this request"}
                    elif name not in TOOL_REGISTRY:
                        result = {"error": "Unknown tool"}
                    else:
                        try:
                            result = TOOL_REGISTRY[name](**arguments)
                        except Exception as exc:
                            result = {"error": str(exc)}

                    record({
                        **context,
                        "event": "tool_completed",
                        "tool": name,
                        "tool_call_id": tool_call_id,
                        "arguments": arguments,
                        "result": result,
                        "iteration": iteration,
                    })

                    self.messages.append({
                        "role": "tool",
                        "name": name,
                        "content": str(result),
                    })

            record({
                **context,
                "event": "task_failed",
                "input": user_input,
                "reason": "Maximum iterations exceeded",
            })

            return "I couldn't complete the task within the execution limit."

        except Exception as exc:
            record({
                **context,
                "event": "task_failed",
                "input": user_input,
                "reason": str(exc),
                "error_type": type(exc).__name__,
            })

            raise
