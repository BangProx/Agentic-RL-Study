from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from webops_gym.apps.tracker import create_app
from webops_gym.graders import grade
from webops_gym.store import ASSIGNEE_VALUES, STATUS_VALUES, Store, fixture_rows
from webops_gym.tasks import TEMPLATES, generate_tasks, make_task


@pytest.fixture
def store():
    instance = Store()
    instance.reset(17)
    yield instance
    instance.close()


def complete(task, rows):
    result = deepcopy(rows)
    next(row for row in result if row["id"] == task.target_id).update(task.expected)
    return result


def test_reset_and_restore_are_deterministic(store):
    original = store.rows()
    row = store.get(1)
    status = next(value for value in STATUS_VALUES if value != row["status"])
    store.update(1, status=status, assignee=row["assignee"], label=row["label"])
    assert store.rows() != original
    store.restore(original)
    assert store.rows() == original
    store.reset(17)
    assert store.rows() == original
    store.reset(18)
    assert store.rows() != original


def test_generated_tasks_are_reproducible_and_splits_disjoint():
    splits = {name: generate_tasks(name) for name in ("train", "val", "test")}
    assert splits["train"] == generate_tasks("train")
    for tasks in splits.values():
        assert len(tasks) == 12
        assert {task.template for task in tasks} == set(TEMPLATES)
        assert len({task.id for task in tasks}) == 12
        for task in tasks:
            target = next(row for row in fixture_rows(task.seed) if row["id"] == task.target_id)
            assert all(target[field] != value for field, value in task.expected.items())
            if task.template == "triage_issue":
                assert target["status"] == "open"
    seeds = {name: {task.seed for task in tasks} for name, tasks in splits.items()}
    assert seeds["train"].isdisjoint(seeds["val"])
    assert seeds["train"].isdisjoint(seeds["test"])
    assert seeds["val"].isdisjoint(seeds["test"])
    assert len({make_task("change_status", seed).target_id for seed in range(20)}) > 1


@pytest.mark.parametrize("template", TEMPLATES)
def test_grader_accepts_only_complete_expected_diff(template, store):
    task = make_task(template, 17)
    original = store.rows()
    target = store.get(task.target_id)
    assert all(target[field] != value for field, value in task.expected.items())
    assert not grade(task, original, original).success
    result = grade(task, original, complete(task, original))
    assert result.success and result.reward == 1.0
    assert result.missing == result.side_effects == []
    assert store.rows() == original


def test_grader_rejects_partial_completion_and_wrong_target(store):
    task = make_task("triage_issue", 17)
    original = store.rows()
    partial = deepcopy(original)
    target = next(row for row in partial if row["id"] == task.target_id)
    target["assignee"] = task.expected["assignee"]
    result = grade(task, original, partial)
    assert not result.success and result.reward == 0.0
    assert len(result.missing) == 1 and "label" in result.missing[0]
    wrong = deepcopy(original)
    next(row for row in wrong if row["id"] != task.target_id).update(task.expected)
    result = grade(task, original, wrong)
    assert not result.success and result.missing and result.side_effects


@pytest.mark.parametrize("change", ("other_issue", "target_field", "removed", "added", "duplicate"))
def test_grader_rejects_side_effects(change, store):
    task = make_task("change_status", 17)
    original = store.rows()
    current = complete(task, original)
    if change == "other_issue":
        row = next(row for row in current if row["id"] != task.target_id)
        row["assignee"] = next(value for value in ASSIGNEE_VALUES if value != row["assignee"])
    elif change == "target_field":
        next(row for row in current if row["id"] == task.target_id)["title"] += " edited"
    elif change == "removed":
        current.remove(next(row for row in current if row["id"] != task.target_id))
    elif change == "added":
        current.append({**current[0], "id": 99})
    else:
        current.append(dict(current[0]))
    result = grade(task, original, current)
    assert not result.success and result.reward == 0.0
    assert result.side_effects


def test_form_updates_and_invalid_form_preserves_database(store):
    client = TestClient(create_app(store))
    task = make_task("triage_issue", 17)
    row = store.get(task.target_id)
    fields = {field: row[field] for field in ("status", "assignee", "label")}
    original = store.rows()
    response = client.post(f"/issues/{task.target_id}", data={**fields, "status": "invalid"})
    assert response.status_code == 400
    assert store.rows() == original
    response = client.post(f"/issues/{task.target_id}", data={**fields, **task.expected}, follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == f"/issues/{task.target_id}"
    assert grade(task, original, store.rows()).success


def test_issue_search_and_html_escaping(store):
    original = store.rows()
    original[0]["title"] = '<script>alert("unsafe")</script>'
    store.restore(original)
    client = TestClient(create_app(store))
    for path in ("/", "/issues/1"):
        body = client.get(path).text
        assert '<script>alert("unsafe")</script>' not in body
        assert "&lt;script&gt;" in body
    response = client.get("/", params={"q": '"><script>'})
    assert 'value="&quot;&gt;&lt;script&gt;"' in response.text
    assert client.get("/", params={"q": "Boreal"}).text.count('data-eid="issue-') == 3
    assert client.get("/issues/99").status_code == 404
