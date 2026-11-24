"""Real Chrome regressions using the production UI, routes, SQL, and SSE code."""

import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import uuid

import httpx
import pytest
from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[2]
API_URL = "http://127.0.0.1:18080"
UI_URL = "http://127.0.0.1:15173"


def read_state():
    return httpx.get(API_URL + "/test/state", timeout=2, trust_env=False).json()


def wait_until(predicate, *, timeout=10, description="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.1)
    raise AssertionError(f"Timed out waiting for {description}")


def ensure_free_port(port):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))


@pytest.fixture(scope="module")
def local_servers(tmp_path_factory):
    ensure_free_port(18080)
    ensure_free_port(15173)
    run_id = uuid.uuid4().hex
    artifacts = ROOT / ".artifacts" / "browser" / run_id
    artifacts.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path_factory.mktemp("browser-db") / "chat.sqlite"
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": os.pathsep.join([str(ROOT / "backend"), str(ROOT)]),
        "BROWSER_TEST_DB": str(db_path),
        "BROWSER_TEST_RUN_ID": run_id,
        "VITE_API_URL": "",
        "BACKEND_PROXY_TARGET": API_URL,
    })
    processes = []
    log_files = []
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    def start(args, cwd, log_name):
        log = (artifacts / log_name).open("w", encoding="utf-8")
        log_files.append(log)
        process = subprocess.Popen(
            args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=creation_flags, shell=False,
        )
        processes.append(process)
        return process

    try:
        backend = start([
            sys.executable, "-m", "uvicorn", "tests.support.browser_app:app",
            "--host", "127.0.0.1", "--port", "18080", "--log-level", "info",
            "--no-access-log",
        ], ROOT, "backend.log")

        def backend_ready():
            assert backend.poll() is None, f"Backend exited; inspect {artifacts / 'backend.log'}"
            try:
                return read_state()["run_id"] == run_id
            except httpx.RequestError:
                return False

        wait_until(backend_ready, timeout=60, description="browser-test backend startup")
        node = shutil.which("node")
        assert node, "Node.js is required for browser regression tests"
        frontend = start([
            node, str(ROOT / "frontend" / "node_modules" / "vite" / "bin" / "vite.js"),
            "--host", "127.0.0.1", "--port", "15173", "--strictPort",
        ], ROOT / "frontend", "frontend.log")

        def frontend_ready():
            assert frontend.poll() is None, f"Vite exited; inspect {artifacts / 'frontend.log'}"
            try:
                return httpx.get(UI_URL, timeout=2, trust_env=False).status_code == 200
            except httpx.RequestError:
                return False

        wait_until(frontend_ready, timeout=60, description="Vite startup")
        yield artifacts
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        for log in log_files:
            log.close()


@pytest.fixture(scope="module")
def browser(local_servers):
    with sync_playwright() as playwright:
        # Set BROWSER_CHANNEL=chromium in CI after installing Playwright Chromium.
        channel = os.environ.get("BROWSER_CHANNEL", "chrome")
        instance = playwright.chromium.launch(channel=channel, headless=True)
        try:
            yield instance
        finally:
            instance.close()


@pytest.fixture
def chat_page(browser, local_servers, request):
    context = browser.new_context(viewport={"width": 1440, "height": 1100})
    page = context.new_page()
    console_errors = []
    page.on("console", lambda message: (
        console_errors.append(message.text) if message.type == "error" else None
    ))
    page.on("pageerror", lambda error: console_errors.append(str(error)))
    page.goto(UI_URL, wait_until="networkidle")
    expect(page.get_by_role(
        "textbox", name="Ask a question about Vietnamese financial news",
    )).to_be_enabled()
    try:
        yield page
        assert console_errors == [], f"Unexpected browser errors: {console_errors}"
        page.screenshot(path=str(local_servers / f"{request.node.name}.png"), full_page=True)
    finally:
        context.close()


def submit(page, question, answer="STABLE ANSWER"):
    page.get_by_role(
        "textbox", name="Ask a question about Vietnamese financial news",
    ).fill(question)
    page.get_by_role("button", name="Submit question", exact=True).click()
    if answer is not None:
        expect(page.locator(".answer-body")).to_have_text(answer, timeout=15000)
        expect(page.get_by_role("textbox", name="Ask a question about Vietnamese financial news")).to_be_enabled()


def new_chat(page):
    page.get_by_role("button", name="History", exact=False).click()
    page.get_by_role("button", name="New Chat Session", exact=False).click()


def test_fallback_displays_only_the_successful_attempt(chat_page):
    submit(chat_page, "fallback browser regression", answer="FINAL")

    expect(chat_page.locator(".answer-body")).to_have_text("FINAL")
    expect(chat_page.locator(".answer-body")).not_to_contain_text("FIRST_PART")


def test_history_load_more_deduplicates_and_stops_at_end(chat_page):
    from urllib.parse import parse_qs, urlparse
    calls = []
    rows = [{'session_id': str(uuid.uuid4()), 'first_question': f'History page item {i}',
             'updated_at': '2026-11-24T00:00:00Z'} for i in range(21)]
    def page_history(route):
        query = parse_qs(urlparse(route.request.url).query)
        offset = int(query.get('offset', ['0'])[0])
        calls.append(offset)
        assert query['limit'] == ['20']
        route.fulfill(json={'sessions': rows[:20] if offset == 0 else rows[19:]})
    chat_page.route('**/api/sessions?*', page_history)
    chat_page.get_by_role('button', name='History', exact=False).click()
    expect(chat_page.locator('.session-item')).to_have_count(20)
    chat_page.get_by_role('button', name='Load more history', exact=True).evaluate(
        '(button) => { button.click(); button.click(); }'
    )
    expect(chat_page.locator('.session-item')).to_have_count(21)
    expect(chat_page.get_by_role('button', name='Load more history', exact=True)).to_have_count(0)
    assert calls == [0, 20]


def test_history_page_failure_preserves_rows_and_retries_same_offset(chat_page):
    from urllib.parse import parse_qs, urlparse
    calls = []
    rows = [{'session_id': str(uuid.uuid4()), 'first_question': f'Retry history item {i}'}
            for i in range(21)]
    def page_history(route):
        offset = int(parse_qs(urlparse(route.request.url).query).get('offset', ['0'])[0])
        calls.append(offset)
        if calls == [0, 20]:
            route.fulfill(status=200, content_type='application/json', body='{')
        else:
            route.fulfill(json={'sessions': rows[:20] if offset == 0 else rows[20:]})
    chat_page.route('**/api/sessions?*', page_history)
    chat_page.get_by_role('button', name='History', exact=False).click()
    expect(chat_page.locator('.session-item')).to_have_count(20)
    chat_page.get_by_role('button', name='Load more history', exact=True).click()
    expect(chat_page.get_by_role('alert')).to_contain_text('Could not load history')
    expect(chat_page.locator('.session-item')).to_have_count(20)
    chat_page.get_by_role('button', name='Retry loading history', exact=True).click()
    expect(chat_page.locator('.session-item')).to_have_count(21)
    expect(chat_page.get_by_role('alert')).to_have_count(0)
    assert calls == [0, 20, 20]


def test_history_close_reopen_rejects_obsolete_page(chat_page):
    from playwright.sync_api import Error
    held = []
    fresh = {'session_id': str(uuid.uuid4()), 'first_question': 'Current history generation'}
    def page_history(route):
        if not held:
            held.append(route)
        else:
            route.fulfill(json={'sessions': [fresh]})
    chat_page.route('**/api/sessions?*', page_history)
    chat_page.get_by_role('button', name='History', exact=False).click()
    expect(chat_page.get_by_text('Loading sessions...', exact=True)).to_be_visible()
    chat_page.wait_for_function("document.querySelector('.sidebar-close-btn') !== null")
    # Pump browser events until the intercepted request is observable.
    expect(chat_page.get_by_role('button', name='Loading history...', exact=True)).to_be_disabled()
    assert held
    chat_page.locator('.sidebar-close-btn').click()
    chat_page.get_by_role('button', name='History', exact=False).click()
    expect(chat_page.locator('.session-item')).to_have_count(1)
    try:
        held[0].fulfill(json={'sessions': [{'session_id': str(uuid.uuid4()), 'first_question': 'Obsolete history'}]})
    except Error:
        pass  # Aborting the old request can invalidate its intercepted route.
    expect(chat_page.locator('.session-item')).to_have_text('Current history generation')


def test_selecting_history_continues_the_original_session(chat_page):
    before = len(read_state()["observed_asks"])
    first_question = "first session browser regression"
    second_question = "second session browser regression"
    submit(chat_page, first_question)
    first_session = read_state()["observed_asks"][before]["session_id"]

    new_chat(chat_page)
    submit(chat_page, second_question)
    second_session = read_state()["observed_asks"][before + 1]["session_id"]
    assert first_session != second_session

    chat_page.get_by_role("button", name="History", exact=False).click()
    chat_page.locator(".session-item").filter(has_text=first_question).click()
    expect(chat_page.get_by_text(first_question, exact=False)).to_be_visible()

    submit(chat_page, "follow-up on the original conversation")
    observed = read_state()["observed_asks"]
    assert observed[-1]["session_id"] == first_session
    assert observed[-1]["session_id"] != second_session


def test_new_chat_aborts_the_previous_stream_and_discards_old_tokens(chat_page):
    submit(chat_page, "slow browser regression", answer=None)
    expect(chat_page.locator(".answer-body")).to_have_text("OLD_PARTIAL")
    wait_until(
        lambda: read_state()["active_slow_streams"] == 1,
        description="the slow provider stream to start",
    )

    new_chat(chat_page)
    wait_until(
        lambda: read_state()["active_slow_streams"] == 0,
        timeout=5,
        description="History/New Chat to cancel the underlying provider stream",
    )
    submit(chat_page, "a fresh question after cancellation")
    expect(chat_page.locator(".answer-body")).to_have_text("STABLE ANSWER")
    expect(chat_page.locator(".answer-body")).not_to_contain_text("OLD_PARTIAL")
    expect(chat_page.locator(".answer-body")).not_to_contain_text("OLD_TAIL")
