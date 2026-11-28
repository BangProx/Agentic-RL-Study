import random
from dataclasses import dataclass

from webops_gym.store import ASSIGNEE_VALUES, STATUS_VALUES, fixture_rows


TEMPLATES = ("change_status", "change_assignee", "triage_issue")
SPLIT_SEEDS = {"train": 0, "val": 1_000_000, "test": 2_000_000}


@dataclass(frozen=True)
class Task:
    id: str
    template: str
    split: str
    seed: int
    instruction: str
    target_id: int
    expected: dict[str, str]


def make_task(template: str, seed: int, split: str = "train") -> Task:
    if template not in TEMPLATES:
        raise ValueError(f"Unknown template: {template}")
    if split not in SPLIT_SEEDS:
        raise ValueError(f"Unknown split: {split}")
    rng = random.Random(seed)
    rows = fixture_rows(seed)
    candidates = [row for row in rows if "Login" in row["title"]] if template == "triage_issue" else rows
    target = rng.choice(candidates)
    description = f'the issue "{target["title"]}" in project {target["project"]}'
    if template == "change_status":
        status = rng.choice([value for value in STATUS_VALUES if value != target["status"]])
        expected = {"status": status}
        instruction = f"Change the status of {description} to {status}."
    else:
        assignee = rng.choice([value for value in ASSIGNEE_VALUES if value != target["assignee"]])
        expected = {"assignee": assignee}
        if template == "change_assignee":
            instruction = f"Assign {description} to {assignee}."
        else:
            expected["label"] = "urgent"
            instruction = f"Find {description}, which is open. Assign it to {assignee} and set its label to urgent."
    instruction += " Leave all other issue fields unchanged."
    return Task(f"{split}-{template}-{seed}", template, split, seed, instruction, target["id"], expected)


def generate_tasks(split: str, count_per_template: int = 4) -> list[Task]:
    if split not in SPLIT_SEEDS:
        raise ValueError(f"Unknown split: {split}")
    if not 0 <= count_per_template <= 1_000_000:
        raise ValueError("count_per_template must be between 0 and 1000000")
    start = SPLIT_SEEDS[split]
    return [
        make_task(template, start + index, split)
        for template in TEMPLATES
        for index in range(count_per_template)
    ]
