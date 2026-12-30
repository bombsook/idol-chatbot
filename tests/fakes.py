import asyncio
import json
import threading

from langchain_core.messages import AIMessage, AIMessageChunk


class ScriptedAgent:
    """Replace external model calls, keeping HTTP, service and SQLite real."""

    def __init__(self, mode="greeting"):
        self.invoke_calls = 0
        self.stream_calls = 0
        self.mode = mode
        self.started = threading.Event()
        self.release = threading.Event()

    async def astream_events(self, inputs, *, context, version):
        self.stream_calls += 1
        yield {"event": "on_chain_start", "run_id": "root", "parent_ids": []}
        if self.mode in {"schedule", "photo"}:
            name = "find_schedule" if self.mode == "schedule" else "send_photo"
            yield {"event": "on_tool_start", "name": name}
        if self.mode == "photo":
            self.started.set()
            while not self.release.is_set():
                await asyncio.sleep(0.01)
            context.photo_url = "/photos/test-only.png"
        if self.mode == "failure":
            raise RuntimeError("external model failed")
        if self.mode == "empty":
            yield {"event": "on_chain_end", "parent_ids": [], "data": {"output": {"messages": [AIMessage(content="")]}}}
            return
        # Tool arguments and reasoning must not be exposed as answer text.
        for content in ["안녕! ", [{"type": "reasoning", "reasoning": "hidden"}, {"type": "text", "text": "반가워!"}]]:
            yield {
                "event": "on_chat_model_stream",
                "metadata": {"langgraph_node": "model"},
                "data": {"chunk": AIMessageChunk(content=content)},
            }
        if self.mode == "partial_failure":
            raise TimeoutError("model timed out after partial text")
        yield {
            "event": "on_chain_end",
            "run_id": "root",
            "parent_ids": [],
            "data": {"output": {"messages": [AIMessage(content="안녕! 반가워!")]}},
        }

    def invoke(self, inputs, *, context):
        self.invoke_calls += 1
        if self.mode == "failure":
            raise RuntimeError("external model failed")
        if self.mode == "timeout":
            raise TimeoutError("external model timed out")
        if self.mode == "photo":
            context.photo_url = "/photos/test-only.png"
        return {"messages": [AIMessage(content="기존 답변")]}


def parse_events(response):
    result = []
    for frame in response.text.replace("\r\n", "\n").split("\n\n"):
        fields = dict(line.split(":", 1) for line in frame.splitlines() if line and not line.startswith(":"))
        if "event" in fields:
            result.append((fields["event"].strip(), json.loads(fields["data"])))
    return result
