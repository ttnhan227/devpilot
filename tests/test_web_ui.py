"""Tests for the built-in DevPilot Workbench Web UI and POST /api/v1/evals/run."""

from pathlib import Path
import re

from fastapi.testclient import TestClient

from app.main import app

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_web_ui_root_and_static_assets_serve_200() -> None:
    """GET /, /static/styles.css, and /static/app.js serve cleanly with expected MIME types."""
    with TestClient(app) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "text/html" in index_resp.headers["content-type"]
        assert "DevPilot Workbench" in index_resp.text
        assert 'role="tablist"' in index_resp.text
        assert index_resp.headers.get("X-Trace-Id")

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers["content-type"]

        js_resp = client.get("/static/app.js")
        assert js_resp.status_code == 200
        assert "javascript" in js_resp.headers["content-type"]


def test_evals_run_offline_endpoint_returns_100_percent_pass() -> None:
    """POST /api/v1/evals/run runs deterministic offline evaluations cleanly without an API key."""
    with TestClient(app) as client:
        resp = client.post("/api/v1/evals/run", json={"mode": "offline"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "offline"
    assert body["total_cases"] == 12
    assert body["passed_cases"] == 12
    assert body["failed_cases"] == 0
    assert body["pass_rate"] == 1.0


def test_web_ui_js_has_zero_innerhtml_sinks() -> None:
    """Ensure app/web/app.js never uses innerHTML or other unsafe DOM injection sinks."""
    js_source = (REPO_ROOT / "app" / "web" / "app.js").read_text(encoding="utf-8")
    for forbidden in (
        r"\binnerHTML\b",
        r"\bouterHTML\b",
        r"\binsertAdjacentHTML\b",
        r"\bdocument\.write\b",
        r"\beval\s*\(",
    ):
        assert re.search(forbidden, js_source) is None, f"Forbidden DOM sink matched: {forbidden}"
