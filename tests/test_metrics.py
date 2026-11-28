import asyncio
import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

import httpx
import pytest

from agent.policy import PolicyOutput, VLLMPolicy
from eval.harness import bootstrap_success_ci, summarize, task_manifest_hash
from rollout.runner import run_episode


def episode(task_id, success, *, template="change_status", invalid=False, steps=1):
    return {
        "task": {"id": task_id, "template": template},
        "outcome": {"success": success},
        "steps": [{
            "info": {"action_valid": not invalid}, "tokens_in": 10, "tokens_out": 2,
        } for _ in range(steps)],
    }


def test_bootstrap_edge_cases_and_seed():
    assert bootstrap_success_ci([0.0]) == [0.0, 0.0]
    assert bootstrap_success_ci([1.0, 1.0]) == [1.0, 1.0]
    assert bootstrap_success_ci([0.0, 0.5, 1.0]) == bootstrap_success_ci([0.0, 0.5, 1.0])
    with pytest.raises(ValueError):
        bootstrap_success_ci([])
    with pytest.raises(ValueError):
        bootstrap_success_ci([1.0], replicates=0)


def test_success_bootstrap_clusters_repeated_samples_by_task():
    records = [episode("a", True), episode("a", False), episode("b", True), episode("b", False)]
    metrics = summarize(records)["overall"]
    assert metrics["strict_success"] == metrics["pass@1"] == 0.5
    assert metrics["strict_success_ci95"] == [0.5, 0.5]
    assert metrics["pass^n"] == {"n": 2, "value": 0.0}


def test_metrics_include_all_actions_tokens_and_templates():
    records = [
        episode("a", True, steps=2),
        episode("a", True),
        episode("b", True, template="triage_issue", invalid=True),
        episode("b", False, template="triage_issue"),
    ]
    summary = summarize(records, settings={"samples": 2}, task_manifest_sha256="manifest")
    metrics = summary["overall"]
    assert metrics["num_tasks"] == 2
    assert metrics["num_episodes"] == 4
    assert metrics["strict_success"] == 0.75
    assert metrics["mean_steps"] == 1.25
    assert metrics["invalid_action_rate"] == 0.2
    assert metrics["tokens_in"] == 50
    assert metrics["tokens_out"] == 10
    assert metrics["total_tokens"] == 60
    assert metrics["pass^n"] == {"n": 2, "value": 0.5}
    assert summary["per_template"]["change_status"]["strict_success"] == 1.0
    assert summary["per_template"]["triage_issue"]["strict_success"] == 0.5
    assert summary["task_manifest_sha256"] == "manifest"
    assert summary["settings"] == {"samples": 2}


def test_single_or_unequal_samples_do_not_claim_reliability():
    assert "pass^n" not in summarize([episode("a", True)])["overall"]
    records = [episode("a", True), episode("a", True), episode("b", False)]
    metrics = summarize(records)["overall"]
    assert metrics["strict_success"] == 0.5
    assert metrics["samples_per_task"] is None
    assert "pass^n" not in metrics
    assert summarize(list(reversed(records)))["overall"] == metrics
    with pytest.raises(ValueError):
        summarize([])


def test_task_manifest_hash_changes_with_public_task_content():
    @dataclass
    class Task:
        id: str
        template: str
        split: str
        seed: int
        instruction: str
        target_id: int
        expected: dict[str, str]

    task = Task("a", "change_status", "test", 1, "close issue", 2, {"status": "closed"})
    original = task_manifest_hash([task])
    assert len(original) == 64
    assert original == task_manifest_hash([task])
    assert task_manifest_hash([replace(task, seed=2)]) != original
    assert task_manifest_hash([replace(task, expected={"status": "open"})]) != original


def test_vllm_uses_public_observations_and_preserves_invalid_output():
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "not valid JSON"}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        })

    async def run():
        policy = VLLMPolicy("test-model", "http://localhost/v1", temperature=0.5)
        await policy.client.aclose()
        policy.client = httpx.AsyncClient(
            base_url="http://localhost/v1/", transport=httpx.MockTransport(respond),
        )
        task = SimpleNamespace(instruction="Change the matching issue", target_id="PRIVATE-TARGET", expected={"status": "PRIVATE-EXPECTED"})
        policy.reset(task, seed=42)
        obs = {
            "task": task.instruction, "url": "/", "text": "list", "elements": [],
            "steps_remaining": 12, "last_result": None, "private_state": "PRIVATE-STATE",
        }
        try:
            output = await policy.act(obs)
            assert output.raw_output == output.action == "not valid JSON"
            assert (output.tokens_in, output.tokens_out) == (7, 3)
            obs["last_result"] = "Invalid action"
            await policy.act(obs)
            policy.reset(task, seed=43)
            assert len(policy.messages) == 1
            await policy.act(obs)
            assert "decoding_seed" not in policy.metadata
        finally:
            await policy.aclose()

    asyncio.run(run())
    encoded = json.dumps(requests)
    assert "PRIVATE-TARGET" not in encoded
    assert "PRIVATE-EXPECTED" not in encoded
    assert "PRIVATE-STATE" not in encoded
    assert requests[0]["temperature"] == 0.5
    assert requests[0]["max_tokens"] == 128
    assert requests[0]["seed"] == requests[1]["seed"] == 42
    assert requests[2]["seed"] == 43
    assert len(requests[1]["messages"]) == 4
    assert requests[1]["messages"][2] == {"role": "assistant", "content": "not valid JSON"}
    assert "Invalid action" in requests[1]["messages"][3]["content"]


def test_vllm_transport_errors_propagate():
    def fail(request):
        raise httpx.ConnectError("Model server unavailable", request=request)

    async def run():
        policy = VLLMPolicy("test-model", "http://localhost/v1")
        await policy.client.aclose()
        policy.client = httpx.AsyncClient(
            base_url="http://localhost/v1/", transport=httpx.MockTransport(fail),
        )
        policy.reset(SimpleNamespace(instruction="Task"))
        try:
            with pytest.raises(httpx.ConnectError):
                await policy.act({
                    "url": "/", "text": "list", "elements": [],
                    "steps_remaining": 12, "last_result": None,
                })
        finally:
            await policy.aclose()

    asyncio.run(run())


def test_episode_records_decoding_seed_without_mutating_policy_metadata():
    class Env:
        max_steps = 12

        async def reset(self, task):
            return {}, {}

        async def step(self, action):
            return {}, 0.0, True, False, {"termination": "done", "action_valid": True}

        def grade(self):
            return SimpleNamespace(success=False, reward=0.0, missing=[], side_effects=[])

    class Policy:
        metadata = {"oracle": False, "name": "test"}

        def reset(self, task, *, seed=0):
            self.seed = seed

        async def act(self, obs):
            return PolicyOutput('{"type":"done"}', '{"type":"done"}')

    policy = Policy()
    task = SimpleNamespace(id="a", template="change_status", split="test", seed=1, instruction="close issue")
    trajectory = asyncio.run(run_episode(Env(), policy, task, decoding_seed=24))
    assert policy.seed == trajectory["policy"]["decoding_seed"] == 24
    assert "decoding_seed" not in policy.metadata
