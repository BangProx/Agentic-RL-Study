from dataclasses import dataclass

from webops_gym.tasks import Task


@dataclass(frozen=True)
class Grade:
    success: bool
    reward: float
    missing: list[str]
    side_effects: list[str]


def grade(task: Task, initial_rows: list[dict], current_rows: list[dict]) -> Grade:
    expected_rows = {row["id"]: dict(row) for row in initial_rows}
    expected_rows[task.target_id].update(task.expected)
    current = {row["id"]: row for row in current_rows}
    missing = []
    side_effects = []
    if len(current) != len(current_rows):
        side_effects.append("Duplicate issue IDs")
    for field, value in task.expected.items():
        if current.get(task.target_id, {}).get(field) != value:
            missing.append(f"Issue {task.target_id}: expected {field}={value}")
    for issue_id in sorted(expected_rows.keys() - current.keys()):
        side_effects.append(f"Issue {issue_id}: removed")
    for issue_id in sorted(current.keys() - expected_rows.keys()):
        side_effects.append(f"Issue {issue_id}: added")
    for issue_id in sorted(expected_rows.keys() & current.keys()):
        expected, actual = expected_rows[issue_id], current[issue_id]
        for field in sorted(expected.keys() | actual.keys()):
            if issue_id == task.target_id and field in task.expected:
                continue
            if field not in expected or field not in actual or actual[field] != expected[field]:
                side_effects.append(f"Issue {issue_id}: unexpected change to {field}")
    success = not missing and not side_effects
    return Grade(success, float(success), missing, side_effects)
