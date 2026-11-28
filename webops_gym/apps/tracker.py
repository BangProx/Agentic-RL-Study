from html import escape
from urllib.parse import parse_qs

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from webops_gym.store import ASSIGNEE_VALUES, LABEL_VALUES, STATUS_VALUES, Store


def _page(title: str, content: str) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{escape(title)}</title></head><body>"
        f"{content}</body></html>"
    )


def _select(field: str, values: tuple[str, ...], selected: str) -> str:
    options = "".join(
        f'<option value="{escape(value)}"{" selected" if value == selected else ""}>{escape(value)}</option>'
        for value in values
    )
    return (
        f'<label for="{field}">{field.title()}</label>'
        f'<select id="{field}" name="{field}" data-eid="{field}" '
        f'aria-label="{field.title()}">{options}</select>'
    )


def create_app(store: Store) -> FastAPI:
    app = FastAPI()

    def get_issue(issue_id: int) -> dict:
        try:
            return store.get(issue_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Issue not found") from None

    @app.get("/", response_class=HTMLResponse)
    def index(q: str = ""):
        rows = [
            row for row in store.rows()
            if q.casefold() in " ".join(str(value) for value in row.values()).casefold()
        ]
        entries = "".join(
            f'<tr><td><a href="/issues/{row["id"]}" data-eid="issue-{row["id"]}">'
            f'{escape(row["title"])}</a></td>'
            + "".join(f"<td>{escape(row[field])}</td>" for field in ("project", "status", "assignee", "label"))
            + "</tr>"
            for row in rows
        )
        content = (
            '<h1>Issue tracker</h1><form method="get" action="/">'
            '<label for="search">Search issues</label>'
            f'<input id="search" type="text" name="q" value="{escape(q)}" data-eid="search" aria-label="Search issues">'
            '<button type="submit" data-eid="search-submit">Search</button></form>'
            '<table><thead><tr><th>Title</th><th>Project</th><th>Status</th><th>Assignee</th><th>Label</th></tr></thead>'
            f"<tbody>{entries}</tbody></table>"
            + ("<p>No issues found.</p>" if not rows else "")
        )
        return _page("Issue tracker", content)

    @app.get("/issues/{issue_id}", response_class=HTMLResponse)
    def detail(issue_id: int):
        row = get_issue(issue_id)
        content = (
            '<a href="/" data-eid="home">All issues</a>'
            f'<h1>Issue {issue_id}: {escape(row["title"])}</h1>'
            f'<p>Project: {escape(row["project"])}</p>'
            f'<p>Status: {escape(row["status"])}; Assignee: {escape(row["assignee"])}; Label: {escape(row["label"])}</p>'
            f'<form method="post" action="/issues/{issue_id}">'
            + _select("status", STATUS_VALUES, row["status"])
            + _select("assignee", ASSIGNEE_VALUES, row["assignee"])
            + _select("label", LABEL_VALUES, row["label"])
            + '<button type="submit" data-eid="save">Save changes</button></form>'
        )
        return _page(row["title"], content)

    @app.post("/issues/{issue_id}")
    async def update(issue_id: int, request: Request):
        get_issue(issue_id)
        form = parse_qs((await request.body()).decode("utf-8"), keep_blank_values=True)
        fields = ("status", "assignee", "label")
        if any(len(form.get(field, [])) != 1 for field in fields):
            raise HTTPException(status_code=400, detail="Provide status, assignee, and label once each")
        try:
            store.update(issue_id, **{field: form[field][0] for field in fields})
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        return RedirectResponse(f"/issues/{issue_id}", status_code=303)

    return app
