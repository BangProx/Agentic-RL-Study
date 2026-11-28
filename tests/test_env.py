import asyncio
import json

import pytest

from agent.policy import ScriptedPolicy
from rollout.runner import run_episode
from webops_gym.env import WebOpsEnv
from webops_gym.tasks import make_task


def action(kind, **arguments):
    return json.dumps({"type": kind, **arguments})


async def replay(env, actions):
    return [await env.step(raw) for raw in actions]


@pytest.mark.parametrize(
    "template", ["change_status", "change_assignee", "triage_issue"]
)
def test_scripted_policy_completes_each_task_template(template):
    async def check():
        task = make_task(template, seed=7, split="train")
        async with WebOpsEnv() as env:
            episode = await run_episode(env, ScriptedPolicy(), task)
            assert episode["outcome"]["success"]
            assert episode["outcome"]["reward"] == 1.0
            assert episode["outcome"]["terminated"]
            assert not episode["outcome"]["truncated"]
            assert all(step["info"]["action_valid"] for step in episode["steps"])
            assert not env.grade().side_effects

    asyncio.run(check())


def test_reset_and_action_replay_are_deterministic():
    async def check():
        task = make_task("change_status", seed=3, split="train")
        actions = [
            action("click", id=f"issue-{task.target_id}"),
            action("select", id="status", value=task.expected["status"]),
            action("click", id="save"),
            action("done"),
        ]
        async with WebOpsEnv() as env:
            initial, info = await env.reset(task)
            first = await replay(env, actions)
            first_rows = env.store.rows()
            initial_again, info_again = await env.reset(task)
            second = await replay(env, actions)
            assert initial_again == initial
            assert info_again["state_hash"] == info["state_hash"]
            assert second == first
            assert env.store.rows() == first_rows
            assert second[-1][1] == 1.0

    asyncio.run(check())


def test_snapshot_restores_unsaved_forms_and_replay_result():
    async def check():
        task = make_task("change_status", seed=0, split="train")
        async with WebOpsEnv() as env:
            await env.reset(task)
            search_obs, *_ = await env.step(action("type", id="search", value="login"))
            search_snapshot = await env.snapshot()
            await env.step(action("type", id="search", value="unrelated query"))
            restored_search = await env.restore(search_snapshot)
            assert restored_search == search_obs
            search = next(e for e in restored_search["elements"] if e["id"] == "search")
            assert search["value"] == "login"

            await env.reset(task)
            await env.step(action("click", id=f"issue-{task.target_id}"))
            draft_obs, *_ = await env.step(
                action("select", id="status", value=task.expected["status"])
            )
            draft_rows = env.store.rows()
            assert not env.grade().success
            snapshot = await env.snapshot()
            suffix = [action("click", id="save"), action("done")]
            first = await replay(env, suffix)
            final_rows = env.store.rows()
            assert first[-1][1:4] == (1.0, True, False)

            restored = await env.restore(snapshot)
            assert restored == draft_obs
            assert env.store.rows() == draft_rows
            status = next(e for e in restored["elements"] if e["id"] == "status")
            assert status["value"] == task.expected["status"]
            assert not env.grade().success
            second = await replay(env, suffix)
            assert second == first
            assert env.store.rows() == final_rows

    asyncio.run(check())


@pytest.mark.parametrize(
    "raw",
    [
        "{not json",
        action("click", id="missing-element"),
        action("select", id="status", value="invalid-option"),
    ],
)
def test_invalid_actions_do_not_change_database(raw):
    async def check():
        task = make_task("change_status", seed=0, split="train")
        async with WebOpsEnv() as env:
            await env.reset(task)
            await env.step(action("click", id=f"issue-{task.target_id}"))
            before = env.store.rows()
            _, reward, terminated, truncated, info = await env.step(raw)
            assert not info["action_valid"]
            assert info["env_error"]
            assert reward == 0.0
            assert not terminated
            assert not truncated
            assert env.store.rows() == before

    asyncio.run(check())


def test_step_budget_truncation_is_distinct_from_done():
    async def check():
        task = make_task("change_status", seed=0, split="train")
        async with WebOpsEnv(max_steps=1) as env:
            await env.reset(task)
            obs, reward, terminated, truncated, info = await env.step(
                action("type", id="search", value="login")
            )
            assert not terminated
            assert truncated
            assert info["termination"] == "max_steps"
            assert obs["steps_remaining"] == 0
            assert reward == 0.0

            await env.reset(task)
            _, reward, terminated, truncated, info = await env.step(action("done"))
            assert terminated
            assert not truncated
            assert info["termination"] == "done"
            assert reward == 0.0

    asyncio.run(check())


def test_invalid_limit_counts_consecutive_invalid_actions():
    async def check():
        task = make_task("change_status", seed=0, split="train")
        async with WebOpsEnv(max_steps=12, invalid_limit=3) as env:
            await env.reset(task)
            invalid = action("click", id="missing-element")
            for _ in range(2):
                _, _, terminated, truncated, _ = await env.step(invalid)
                assert not terminated and not truncated

            _, _, terminated, truncated, info = await env.step(
                action("type", id="search", value="login")
            )
            assert info["action_valid"]
            assert not terminated and not truncated

            for _ in range(2):
                _, _, terminated, truncated, _ = await env.step(invalid)
                assert not terminated and not truncated
            _, reward, terminated, truncated, info = await env.step(invalid)
            assert not terminated
            assert truncated
            assert info["termination"] == "invalid_limit"
            assert reward == 0.0

    asyncio.run(check())


def test_strict_grader_rejects_side_effect_after_correct_target_edit():
    async def check():
        task = make_task("change_status", seed=0, split="train")
        async with WebOpsEnv() as env:
            await run_episode(env, ScriptedPolicy(), task)
            assert env.grade().success
            other = next(row for row in env.store.rows() if row["id"] != task.target_id)
            changed_status = "closed" if other["status"] != "closed" else "open"
            env.store.update(
                other["id"],
                status=changed_status,
                assignee=other["assignee"],
                label=other["label"],
            )
            grade = env.grade()
            assert not grade.success
            assert grade.reward == 0.0
            assert grade.side_effects

    asyncio.run(check())
