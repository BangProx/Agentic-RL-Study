"""Sequential evaluation with task-cluster confidence intervals."""

import argparse
import asyncio
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean


def bootstrap_success_ci(task_rates: list[float], *, replicates: int = 2000, seed: int = 0) -> list[float]:
    """Resample tasks, keeping every task's repeated episodes in one cluster."""
    if not task_rates or replicates < 1:
        raise ValueError("Bootstrap needs at least one task and one replicate")
    rng = random.Random(seed)
    estimates = sorted(
        mean(rng.choices(task_rates, k=len(task_rates)))
        for _ in range(replicates)
    )

    def percentile(fraction: float) -> float:
        position = (len(estimates) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(estimates) - 1)
        return estimates[lower] + (estimates[upper] - estimates[lower]) * (position - lower)

    return [percentile(0.025), percentile(0.975)]


def _metrics(episodes: list[dict]) -> dict:
    by_task = defaultdict(list)
    for episode in episodes:
        by_task[episode["task"]["id"]].append(bool(episode["outcome"]["success"]))
    task_rates = [mean(by_task[key]) for key in sorted(by_task)]
    counts = {len(samples) for samples in by_task.values()}
    samples = next(iter(counts)) if len(counts) == 1 else None
    steps = [step for episode in episodes for step in episode["steps"]]
    tokens_in = sum(step["tokens_in"] for step in steps)
    tokens_out = sum(step["tokens_out"] for step in steps)
    success = mean(task_rates)
    metrics = {
        "num_tasks": len(by_task),
        "num_episodes": len(episodes),
        "samples_per_task": samples,
        "strict_success": success,
        "strict_success_ci95": bootstrap_success_ci(task_rates),
        "pass@1": success,
        "mean_steps": len(steps) / len(episodes),
        "invalid_action_rate": (
            sum(step["info"]["action_valid"] is False for step in steps) / len(steps)
            if steps else 0.0
        ),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "total_tokens": tokens_in + tokens_out,
    }
    if samples is not None and samples >= 2:
        metrics["pass^n"] = {"n": samples, "value": mean(all(values) for values in by_task.values())}
    return metrics


def summarize(episodes: list[dict], *, settings: dict | None = None, task_manifest_sha256: str | None = None) -> dict:
    if not episodes:
        raise ValueError("Cannot summarize an empty evaluation")
    by_template = defaultdict(list)
    for episode in episodes:
        by_template[episode["task"]["template"]].append(episode)
    return {
        "schema_version": 1,
        "task_manifest_sha256": task_manifest_sha256,
        "settings": settings or {},
        "bootstrap": {"unit": "task", "confidence": 0.95, "replicates": 2000, "seed": 0},
        "overall": _metrics(episodes),
        "per_template": {key: _metrics(by_template[key]) for key in sorted(by_template)},
    }


def task_manifest_hash(tasks) -> str:
    manifest = [asdict(task) for task in tasks]
    data = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


async def _run(args: argparse.Namespace) -> dict:
    from agent.policy import ScriptedPolicy, VLLMPolicy
    from rollout.runner import run_episode
    from webops_gym.env import WebOpsEnv
    from webops_gym.tasks import generate_tasks

    tasks = generate_tasks(args.split, count_per_template=args.count_per_template)
    summary_path = args.output.with_suffix(".summary.json")
    if summary_path.exists():
        raise FileExistsError(f"Summary already exists: {summary_path}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    policy = (
        ScriptedPolicy() if args.policy == "scripted"
        else VLLMPolicy(args.model, args.base_url, args.temperature)
    )
    episodes = []
    try:
        with args.output.open("x", encoding="utf-8") as sink:
            async with WebOpsEnv(max_steps=args.max_steps) as env:
                for task_index, task in enumerate(tasks):
                    for sample_index in range(args.samples):
                        decoding_seed = args.seed + task_index * args.samples + sample_index
                        episode = await run_episode(env, policy, task, decoding_seed=decoding_seed)
                        episode["sample_index"] = sample_index
                        sink.write(json.dumps(episode, ensure_ascii=False) + "\n")
                        sink.flush()
                        episodes.append(episode)
    finally:
        if isinstance(policy, VLLMPolicy):
            await policy.aclose()
    summary = summarize(
        episodes,
        settings={
            "split": args.split,
            "count_per_template": args.count_per_template,
            "samples": args.samples,
            "seed": args.seed,
            "max_steps": args.max_steps,
            "policy": dict(policy.metadata),
        },
        task_manifest_sha256=task_manifest_hash(tasks),
    )
    with summary_path.open("x", encoding="utf-8") as sink:
        json.dump(summary, sink, indent=2, ensure_ascii=False)
        sink.write("\n")
    return summary


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be at least 1")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("scripted", "vllm"), default="scripted")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--count-per-template", type=_positive_int, default=4)
    parser.add_argument("--samples", type=_positive_int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("reports/tracker-eval.jsonl"))
    parser.add_argument("--model")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-steps", type=_positive_int, default=12)
    args = parser.parse_args()
    if args.policy == "vllm" and not args.model:
        parser.error("--model is required with --policy vllm")
    try:
        summary = asyncio.run(_run(args))
    except FileExistsError as error:
        parser.error(str(error))
    overall = summary["overall"]
    print(
        f"{overall['num_episodes']} episodes; strict success {overall['strict_success']:.1%}; "
        f"mean steps {overall['mean_steps']:.2f}; tokens {overall['total_tokens']}"
    )
    print(f"Trajectories: {args.output}; summary: {args.output.with_suffix('.summary.json')}")


if __name__ == "__main__":
    main()
