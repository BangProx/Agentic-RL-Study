import copy
import hashlib
import json
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx
from playwright.async_api import async_playwright

from webops_gym.apps.tracker import create_app
from webops_gym.graders import Grade, grade
from webops_gym.store import Store
from webops_gym.tasks import Task


ENV_VERSION = "tracker-v1"
ORIGIN = "http://webops.local"


@dataclass(frozen=True)
class EnvSnapshot:
    task: Task
    initial_rows: list[dict]
    rows: list[dict]
    url: str
    storage: dict
    form_values: dict[str, str]
    steps: int
    consecutive_invalid: int
    last_result: str
    terminated: bool
    truncated: bool
    termination: str | None


class WebOpsEnv:
    """One isolated SQLite tracker and browser; all HTTP stays in the ASGI app."""

    def __init__(self, max_steps: int = 12, invalid_limit: int = 3, action_timeout_ms: int = 2000):
        if min(max_steps, invalid_limit, action_timeout_ms) < 1:
            raise ValueError("Step, invalid action, and timeout limits must be positive")
        self.max_steps = max_steps
        self.invalid_limit = invalid_limit
        self.action_timeout_ms = action_timeout_ms
        self.store = Store()
        self.task = None
        self.context = None

    async def __aenter__(self):
        self._playwright = await async_playwright().start()
        self._playwright.selectors.set_test_id_attribute("data-eid")
        self._browser = await self._playwright.chromium.launch(headless=True)
        self._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(self.store)), base_url=ORIGIN,
        )
        return self

    async def __aexit__(self, *args):
        if self.context is not None:
            await self.context.close()
        await self._client.aclose()
        await self._browser.close()
        await self._playwright.stop()
        self.store.close()

    async def _route(self, route):
        request = route.request
        if urlsplit(request.url).netloc != urlsplit(ORIGIN).netloc:
            await route.abort()
            return
        response = await self._client.request(
            request.method, request.url, content=request.post_data_buffer,
            headers={"content-type": request.headers.get("content-type", "")},
            # Browser routing only intercepts the first request in a redirect chain.
            follow_redirects=True,
        )
        await route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

    async def _new_page(self, storage: dict | None = None):
        if self.context is not None:
            await self.context.close()
        self.context = await self._browser.new_context(storage_state=storage)
        await self.context.route("**/*", self._route)
        self.context.set_default_timeout(self.action_timeout_ms)
        self.page = await self.context.new_page()

    async def reset(self, task: Task) -> tuple[dict, dict]:
        self.task = task
        self.store.reset(task.seed)
        self.initial_rows = self.store.rows()
        self.steps = 0
        self.consecutive_invalid = 0
        self.last_result = "Episode started."
        self.terminated = self.truncated = False
        self.termination = None
        await self._new_page()
        await self.page.goto(ORIGIN, wait_until="domcontentloaded")
        obs = await self._observe()
        return obs, self._info()

    async def _observe(self) -> dict:
        elements = await self.page.locator("[data-eid]").evaluate_all("""nodes => nodes
            .filter(el => el.getClientRects().length && !el.disabled)
            .map(el => ({
                id: el.dataset.eid,
                role: el.getAttribute('role') || ({A:'link', BUTTON:'button',
                    SELECT:'combobox', INPUT:'textbox'})[el.tagName],
                name: el.getAttribute('aria-label') || el.innerText.trim(),
                value: ['INPUT', 'SELECT'].includes(el.tagName) ? el.value : null,
                options: el.tagName === 'SELECT' ? Array.from(el.options, o => o.value) : []
            }))""")
        parsed = urlsplit(self.page.url)
        url = parsed.path + ("?" + parsed.query if parsed.query else "")
        tree = await self.page.locator("body").aria_snapshot()
        references = []
        for element in elements:
            line = f'[{element["id"]}] {element["role"]} {element["name"]}'
            if element["value"] is not None:
                line += f' value={json.dumps(element["value"])}'
            if element["options"]:
                line += f' options={json.dumps(element["options"])}'
            references.append(line)
        obs = {
            "task": self.task.instruction,
            "url": url,
            "text": tree + "\nAction references:\n" + "\n".join(references),
            "elements": elements,
            "steps_remaining": max(0, self.max_steps - self.steps),
            "last_result": self.last_result,
        }
        state = {
            "task_id": self.task.id, "initial_rows": self.initial_rows,
            "rows": self.store.rows(), "obs": obs,
            "storage": await self.context.storage_state(),
            "consecutive_invalid": self.consecutive_invalid,
            "terminated": self.terminated, "truncated": self.truncated,
            "termination": self.termination,
        }
        self._state_hash = hashlib.sha256(
            json.dumps(state, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        self._last_obs = obs
        return obs

    def _info(self, action_valid: bool = True, env_error: str | None = None) -> dict:
        return {
            "state_hash": self._state_hash,
            "action_valid": action_valid,
            "env_error": env_error,
            "termination": self.termination,
        }

    def _parse_action(self, raw: str) -> dict:
        try:
            action = json.loads(raw)
        except (json.JSONDecodeError, TypeError) as error:
            raise ValueError("Action must be a JSON object") from error
        if not isinstance(action, dict):
            raise ValueError("Action must be a JSON object")
        kind = action.get("type")
        if not isinstance(kind, str) or kind not in ("click", "type", "select", "done"):
            raise ValueError("Action type must be click, type, select, or done")
        keys = {"type"} if kind == "done" else {"type", "id"}
        if kind in ("type", "select"):
            keys.add("value")
        if action.keys() != keys:
            raise ValueError(f"Expected exactly these fields: {sorted(keys)}")
        if kind == "done":
            return action
        if not isinstance(action["id"], str):
            raise ValueError("Element id must be a string")
        element = next((el for el in self._last_obs["elements"] if el["id"] == action["id"]), None)
        if element is None:
            raise ValueError(f'Unknown visible element: {action["id"]}')
        allowed_roles = {"click": ("link", "button"), "type": ("textbox",), "select": ("combobox",)}
        if element["role"] not in allowed_roles[kind]:
            raise ValueError(f'{kind} is not supported for {element["role"]}')
        if kind in ("type", "select") and not isinstance(action["value"], str):
            raise ValueError("Action value must be a string")
        if kind == "select" and action["value"] not in element["options"]:
            raise ValueError(f'Unknown option: {action["value"]}')
        return action

    async def step(self, raw: str) -> tuple[dict, float, bool, bool, dict]:
        if self.task is None or self.terminated or self.truncated:
            raise RuntimeError("Reset the environment before stepping")
        self.steps += 1
        error = None
        try:
            action = self._parse_action(raw)
        except ValueError as invalid:
            action = None
            error = str(invalid)
        if action is None:
            self.consecutive_invalid += 1
            self.last_result = "Invalid action: " + error
            if self.consecutive_invalid >= self.invalid_limit:
                self.truncated = True
                self.termination = "invalid_limit"
        else:
            self.consecutive_invalid = 0
            if action["type"] == "done":
                self.terminated = True
                self.termination = "done"
            else:
                element = self.page.get_by_test_id(action["id"])
                if action["type"] == "click":
                    await element.click()
                    await self.page.wait_for_load_state("domcontentloaded")
                elif action["type"] == "type":
                    await element.fill(action["value"])
                else:
                    await element.select_option(action["value"])
            self.last_result = "Action completed."
        if not self.terminated and not self.truncated and self.steps >= self.max_steps:
            self.truncated = True
            self.termination = "max_steps"
        obs = await self._observe()
        reward = self.grade().reward if self.terminated or self.truncated else 0.0
        return obs, reward, self.terminated, self.truncated, self._info(action is not None, error)

    def grade(self) -> Grade:
        if self.task is None:
            raise RuntimeError("Reset the environment before grading")
        return grade(self.task, self.initial_rows, self.store.rows())

    async def snapshot(self) -> EnvSnapshot:
        if self.task is None:
            raise RuntimeError("Reset the environment before taking a snapshot")
        return EnvSnapshot(
            task=copy.deepcopy(self.task), initial_rows=copy.deepcopy(self.initial_rows),
            rows=self.store.rows(), url=self._last_obs["url"],
            storage=await self.context.storage_state(),
            form_values={el["id"]: el["value"] for el in self._last_obs["elements"] if el["value"] is not None},
            steps=self.steps, consecutive_invalid=self.consecutive_invalid,
            last_result=self.last_result, terminated=self.terminated,
            truncated=self.truncated, termination=self.termination,
        )

    async def restore(self, snapshot: EnvSnapshot) -> dict:
        self.task = copy.deepcopy(snapshot.task)
        self.initial_rows = copy.deepcopy(snapshot.initial_rows)
        self.store.restore(snapshot.rows)
        self.steps = snapshot.steps
        self.consecutive_invalid = snapshot.consecutive_invalid
        self.last_result = snapshot.last_result
        self.terminated = snapshot.terminated
        self.truncated = snapshot.truncated
        self.termination = snapshot.termination
        await self._new_page(snapshot.storage)
        await self.page.goto(ORIGIN + snapshot.url, wait_until="domcontentloaded")
        for element_id, value in snapshot.form_values.items():
            element = self.page.get_by_test_id(element_id)
            if await element.evaluate("el => el.tagName") == "SELECT":
                await element.select_option(value)
            else:
                await element.fill(value)
        return await self._observe()
