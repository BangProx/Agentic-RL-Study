"""Collect one episode without masking infrastructure errors."""

import uuid
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from webops_gym.env import WebOpsEnv
    from webops_gym.tasks import Task


async def run_episode(env: "WebOpsEnv", policy, task: "Task", *, decoding_seed: int = 0) -> dict:
    from webops_gym.env import ENV_VERSION

    policy.reset(task, seed=decoding_seed)
    obs, reset_info = await env.reset(task)
    trajectory = {
        "schema_version": 1,
        "traj_id": uuid.uuid4().hex,
        "task": {
            key: getattr(task, key)
            for key in ("id", "template", "split", "seed", "instruction")
        },
        "policy": dict(policy.metadata),
        "env": {"version": ENV_VERSION, "seed": task.seed, "max_steps": env.max_steps},
        "reset_info": reset_info,
        "steps": [],
    }
    if not policy.metadata["oracle"]:
        trajectory["policy"]["decoding_seed"] = decoding_seed
    while True:
        output = await policy.act(obs)
        next_obs, reward, terminated, truncated, info = await env.step(output.action)
        trajectory["steps"].append({
            "t": len(trajectory["steps"]),
            "obs": obs,
            "model_output": output.raw_output,
            "action": output.action,
            "reward": reward,
            "info": info,
            "latency_ms": output.latency_ms,
            "tokens_in": output.tokens_in,
            "tokens_out": output.tokens_out,
            "terminated": terminated,
            "truncated": truncated,
        })
        obs = next_obs
        if terminated or truncated:
            break
    grade = env.grade()
    trajectory["outcome"] = {
        "success": grade.success,
        "reward": grade.reward,
        "missing": grade.missing,
        "side_effects": grade.side_effects,
        "termination": info["termination"],
        "terminated": terminated,
        "truncated": truncated,
    }
    return trajectory
