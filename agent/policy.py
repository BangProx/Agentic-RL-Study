"""Infrastructure oracle and an OpenAI-compatible local model policy."""

import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from webops_gym.tasks import Task


@dataclass
class PolicyOutput:
    raw_output: str
    action: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0


class ScriptedPolicy:
    """Privileged oracle for checking the environment, never an LLM baseline."""

    metadata = {"name": "scripted", "oracle": True, "version": "v1"}

    def reset(self, task: "Task", *, seed: int = 0) -> None:
        self.actions = [{"type": "click", "id": f"issue-{task.target_id}"}]
        self.actions += [
            {"type": "select", "id": field, "value": value}
            for field, value in task.expected.items()
        ]
        self.actions += [{"type": "click", "id": "save"}, {"type": "done"}]
        self.index = 0

    async def act(self, obs: dict) -> PolicyOutput:
        action = json.dumps(self.actions[self.index], ensure_ascii=False)
        self.index += 1
        return PolicyOutput(raw_output=action, action=action)


SYSTEM_PROMPT = """You operate an issue tracker using the supplied browser observation.
Complete the user's task, save your changes, then finish with done.
Respond with exactly one JSON object, without Markdown or explanation.
Allowed actions:
{"type":"click","id":"element-id"}
{"type":"type","id":"element-id","value":"text"}
{"type":"select","id":"element-id","value":"option-value"}
{"type":"done"}
Use only element IDs and select option values present in the observation.
Each user message contains the current observation and the previous action result.
"""


class VLLMPolicy:
    """Send public observations and interaction history to a local vLLM server."""

    def __init__(self, model: str, base_url: str, temperature: float = 0.0):
        self.model = model
        self.temperature = temperature
        self.client = httpx.AsyncClient(base_url=base_url.rstrip("/") + "/", timeout=60.0)
        self.metadata = {
            "name": "vllm",
            "oracle": False,
            "model": model,
            "base_url": base_url,
            "temperature": temperature,
            "max_tokens": 128,
            "prompt_version": "tracker-v1",
        }

    def reset(self, task: "Task", *, seed: int = 0) -> None:
        self.instruction = task.instruction
        self.decoding_seed = seed
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    async def act(self, obs: dict) -> PolicyOutput:
        public_obs = {
            key: obs[key]
            for key in ("url", "text", "elements", "steps_remaining", "last_result")
        }
        self.messages.append({
            "role": "user",
            "content": json.dumps(
                {"instruction": self.instruction, "observation": public_obs},
                ensure_ascii=False,
            ),
        })
        start = time.perf_counter()
        response = await self.client.post("chat/completions", json={
            "model": self.model,
            "messages": self.messages,
            "temperature": self.temperature,
            "max_tokens": 128,
            "seed": self.decoding_seed,
        })
        response.raise_for_status()
        payload = response.json()
        raw_output = payload["choices"][0]["message"]["content"]
        if not isinstance(raw_output, str):
            raise ValueError("Model response must contain text in message.content")
        self.messages.append({"role": "assistant", "content": raw_output})
        usage = payload.get("usage") or {}
        return PolicyOutput(
            raw_output=raw_output,
            action=raw_output,
            tokens_in=usage.get("prompt_tokens", 0),
            tokens_out=usage.get("completion_tokens", 0),
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    async def aclose(self) -> None:
        await self.client.aclose()
