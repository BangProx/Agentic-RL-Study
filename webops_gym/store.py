import random
import sqlite3


STATUS_VALUES = ("open", "in_progress", "closed")
ASSIGNEE_VALUES = ("Alex", "Mina", "Sam")
LABEL_VALUES = ("none", "urgent", "bug")
FIELDS = ("id", "project", "title", "status", "assignee", "label")


def fixture_rows(seed: int) -> list[dict]:
    rng = random.Random(seed)
    build = rng.randrange(1000, 10000)
    titles = ("Login button fails", "Invitation email delayed", "Export stalls")
    rows = []
    for project in ("Atlas", "Boreal"):
        for index, title in enumerate(titles):
            rows.append({
                "id": len(rows) + 1,
                "project": project,
                "title": f"{title} on build {build}",
                "status": "open" if index == 0 else rng.choice(STATUS_VALUES),
                "assignee": rng.choice(ASSIGNEE_VALUES),
                "label": rng.choice(("none", "bug") if index == 0 else LABEL_VALUES),
            })
    return rows


def validate_fields(status: str, assignee: str, label: str) -> None:
    for name, value, allowed in (
        ("status", status, STATUS_VALUES),
        ("assignee", assignee, ASSIGNEE_VALUES),
        ("label", label, LABEL_VALUES),
    ):
        if value not in allowed:
            raise ValueError(f"Invalid {name}: {value!r}")


class Store:
    def __init__(self):
        self._connection = sqlite3.connect(":memory:", check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute(
            "CREATE TABLE issues (id INTEGER PRIMARY KEY, project TEXT NOT NULL, "
            "title TEXT NOT NULL, status TEXT NOT NULL, assignee TEXT NOT NULL, "
            "label TEXT NOT NULL)"
        )

    def reset(self, seed: int) -> None:
        self.restore(fixture_rows(seed))

    def rows(self) -> list[dict]:
        return [dict(row) for row in self._connection.execute("SELECT * FROM issues ORDER BY id")]

    def get(self, issue_id: int) -> dict:
        row = self._connection.execute("SELECT * FROM issues WHERE id = ?", (issue_id,)).fetchone()
        if row is None:
            raise KeyError(issue_id)
        return dict(row)

    def restore(self, rows: list[dict]) -> None:
        values = []
        for row in rows:
            validate_fields(row["status"], row["assignee"], row["label"])
            values.append(tuple(row[field] for field in FIELDS))
        with self._connection:
            self._connection.execute("DELETE FROM issues")
            self._connection.executemany("INSERT INTO issues VALUES (?, ?, ?, ?, ?, ?)", values)

    def update(self, issue_id: int, *, status: str, assignee: str, label: str) -> None:
        validate_fields(status, assignee, label)
        with self._connection:
            cursor = self._connection.execute(
                "UPDATE issues SET status = ?, assignee = ?, label = ? WHERE id = ?",
                (status, assignee, label, issue_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(issue_id)

    def close(self) -> None:
        self._connection.close()
