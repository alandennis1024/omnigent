"""LIVE VERIFICATION (task-bd520f03): qwen-native permission-mirror loser release.

Drives the real ``qwen`` TUI (in tmux, wired to the e2e mock LLM through
``OPENAI_API_KEY``/``OPENAI_BASE_URL``/``OPENAI_MODEL`` with an isolated HOME so
ambient ``~/.qwen/settings.json`` can't override the mock provider) and the REAL
``supervise_qwen_approval_mirror`` against a stub server that stands in for the
two server endpoints the mirror uses (the ``native-permission-request`` hook
that parks the web card, and ``/v1/sessions/{id}/events`` that receives
``external_elicitation_resolved``). The mock LLM answers the turn with a
``run_shell_command`` tool call for a harmless ``rm -rf`` of a scratch dir, which
qwen's ``--approval-mode default`` gate holds for approval — the probe-verified
way to force a ``can_use_tool`` control_request.

Two scenarios, each under a real qwen turn:

* **TUI answers first** — the stub holds the parked card; the test answers the
  in-terminal prompt (Enter selects "Yes, allow once"). The observed
  requirements: qwen emits ``control_response`` while the card is still parked,
  the mirror POSTs ``external_elicitation_resolved`` so the card clears, and no
  ``confirmation_response`` is written to the input file (the stale
  confirmation is skipped).
* **Card answers first** — the stub answers the parked hook with
  ``{"action": "accept"}`` after a short delay (longer than the mirror's poll
  interval, so the card is parked before the verdict). The observed
  requirements: the mirror writes ``confirmation_response`` (allowed=True) to
  the input file before any ``control_response`` appears, and the later
  ``control_response`` only cleans up — no ``external_elicitation_resolved`` is
  POSTed.

The verdicts are OBSERVED, not assumed: each test fails if the approval never
parked, the answer never landed, or the turn never completed. A verdict JSON is
printed (run with -s) and written into the pytest tmp dir for the board
artifact.

Opt in with ``OMNIGENT_E2E_QWEN_MIRROR=1``; needs the ``qwen`` CLI and
``tmux``. Excluded from default ``pytest`` runs (``--ignore=tests/e2e``)::

    OMNIGENT_E2E_QWEN_MIRROR=1 uv run --no-sync pytest \
        tests/e2e/test_qwen_native_permission_mirror_live.py -v -s --timeout=1800
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from omnigent.harnesses.qwen_native import permissions as qnp
from omnigent.harnesses.qwen_native.bridge import (
    events_file_path,
    input_file_path,
    prepare_bridge_files,
    submit_user_message,
    wait_for_ready,
)
from tests.e2e.conftest import (
    configure_mock_llm,
    reset_mock_llm,
    set_fallback_mock_llm,
)

# Generous on purpose: these run on loaded multi-agent hosts where a node TUI
# can sit in the runqueue for many minutes before its watcher comes up
# (observed: load ~130 starves qwen's boot past 600s).
_BOOT_TIMEOUT_S = 1800.0
_PARK_TIMEOUT_S = 900.0
_ANSWER_TIMEOUT_S = 300.0
_COMPLETION_TIMEOUT_S = 900.0
_POST_ANSWER_SETTLE_S = 3.0
_POLL_S = 0.25
_TMUX_TIMEOUT_S = 60.0

pytestmark = [
    pytest.mark.timeout(5400, method="signal"),
    pytest.mark.skipif(
        os.environ.get("OMNIGENT_E2E_QWEN_MIRROR") != "1"
        or shutil.which("qwen") is None
        or shutil.which("tmux") is None,
        reason="live qwen permission-mirror verification needs OMNIGENT_E2E_QWEN_MIRROR=1, qwen, tmux",
    ),
]


def _run_tmux(socket_path: str, *args: str) -> None:
    proc = subprocess.run(
        ["tmux", "-S", socket_path, *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=_TMUX_TIMEOUT_S,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "<no output>"
        raise RuntimeError(f"tmux {args[0] if args else ''} failed: {detail}")


def _capture(socket_path: str, target: str) -> str:
    try:
        proc = subprocess.run(
            ["tmux", "-S", socket_path, "capture-pane", "-t", target, "-p"],
            check=False,
            capture_output=True,
            text=True,
            timeout=_TMUX_TIMEOUT_S,
        )
    except (subprocess.TimeoutExpired, OSError):
        return ""
    return proc.stdout if proc.returncode == 0 else ""


def _wait_for(predicate, timeout_s: float, poll_s: float = _POLL_S) -> tuple[bool, float | None]:
    """Poll *predicate*; return (hit, monotonic timestamp of the hit)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True, time.monotonic()
        time.sleep(poll_s)
    return False, None


def _control_events(bridge_dir: Path) -> list[tuple[str, str]]:
    """All control-plane (request_id, kind) pairs in the events file."""
    events, _ = qnp._read_new_control_events(events_file_path(bridge_dir), 0)
    return [(ev.request_id, ev.kind) for ev in events]


def _input_commands(bridge_dir: Path) -> list[dict]:
    path = input_file_path(bridge_dir)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip() and '"confirmation_response"' in line
    ]


class _StubServer:
    """Stands in for the two omnigent server endpoints the mirror calls.

    * ``POST .../hooks/native-permission-request`` — records the parked card.
      In "park" mode the handler holds the POST open (the parked card) until
      :meth:`release_park`; in "verdict" mode it sleeps *verdict_delay_s* and
      answers ``{"action": "accept"}``.
    * ``POST /v1/sessions/{id}/events`` — records ``external_elicitation_resolved``.
    """

    def __init__(self, mode: str, verdict_delay_s: float = 0.0) -> None:
        self.mode = mode
        self.verdict_delay_s = verdict_delay_s
        self.posts: list[tuple[str, dict, float]] = []
        self.park_held = threading.Event()  # set while a park POST is held open
        self._release = threading.Event()
        self._lock = threading.Lock()

        state = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def _send(self, code: int, body: dict | None = None) -> None:
                data = json.dumps(body).encode() if body is not None else b""
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw) if raw else {}
                except ValueError:
                    body = {"_raw": raw.decode("utf-8", "replace")}
                with state._lock:
                    state.posts.append((self.path, body, time.monotonic()))
                if self.path.endswith("/hooks/native-permission-request"):
                    if state.mode == "park":
                        state.park_held.set()
                        state._release.wait(timeout=_COMPLETION_TIMEOUT_S + 600)
                        self._send(200, None)  # empty 2xx → resolved elsewhere
                        return
                    if state.verdict_delay_s:
                        time.sleep(state.verdict_delay_s)
                    self._send(200, {"action": "accept"})
                    return
                if self.path.endswith("/events"):
                    self._send(200, {"ok": True})
                    return
                self._send(404, {"detail": "unknown"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def hook_posts(self) -> list[tuple[str, dict, float]]:
        with self._lock:
            return [p for p in self.posts if p[0].endswith("/hooks/native-permission-request")]

    def event_posts(self) -> list[tuple[str, dict, float]]:
        with self._lock:
            return [p for p in self.posts if p[0].endswith("/events")]

    def release_park(self) -> None:
        self._release.set()

    def close(self) -> None:
        self._release.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=10)


class _MirrorThread:
    """Run the real ``supervise_qwen_approval_mirror`` on its own event loop."""

    def __init__(self, base_url: str, session_id: str, bridge_dir: Path) -> None:
        self._loop = asyncio.new_event_loop()
        self._base_url = base_url
        self._session_id = session_id
        self._bridge_dir = bridge_dir
        self._started = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        assert self._started.wait(timeout=30), "approval mirror never started"

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        task = self._loop.create_task(
            qnp.supervise_qwen_approval_mirror(
                base_url=self._base_url,
                headers={},
                session_id=self._session_id,
                bridge_dir=self._bridge_dir,
                poll_interval_s=0.1,
            )
        )
        self._started.set()
        with contextlib.suppress(asyncio.CancelledError):
            self._loop.run_until_complete(task)

    def close(self) -> None:
        if self._thread is None:
            return
        # Cancel the supervisor from within its own loop.
        for task in asyncio.all_tasks(self._loop):
            self._loop.call_soon_threadsafe(task.cancel)
        self._thread.join(timeout=15)


class _QwenMirrorStack:
    """A live qwen TUI + bridge + real approval mirror + stub server."""

    def __init__(self, mock_url: str, tmp_path: Path, session_id: str, qwen_session_id: str) -> None:
        self.mock_url = mock_url
        self.session_id = session_id
        self.workspace = tmp_path / f"ws-{session_id}"
        self.workspace.mkdir()
        self.bridge_dir = tmp_path / f"bridge-{session_id}"
        prepare_bridge_files(self.bridge_dir)
        self.stub: _StubServer | None = None
        self.mirror: _MirrorThread | None = None
        self._socket_dir: Path | None = None
        self.socket_path = ""
        self.target = "qwen:0.0"
        self._qwen_session_id = qwen_session_id

    def start(self, stub_mode: str, verdict_delay_s: float = 0.0) -> None:
        self.stub = _StubServer(stub_mode, verdict_delay_s)
        home = self.bridge_dir.parent / f"home-{self.session_id}"
        home.mkdir(exist_ok=True)

        self._socket_dir = Path(tempfile.mkdtemp(prefix="oqwen-mirror-"))
        self.socket_path = str(self._socket_dir / "s")

        env = {
            **os.environ,
            # qwen prefers ~/.qwen/settings.json over env auth, so HOME is
            # redirected to an empty dir: the env provider below is authoritative.
            "HOME": str(home),
            "OPENAI_API_KEY": "mock-key",
            "OPENAI_BASE_URL": f"{self.mock_url}/v1",
            "OPENAI_MODEL": "mock-qwen-mirror",
            "QWEN_MODEL": "mock-qwen-mirror",
            "QWEN_CODE_DISABLE_UPDATE_CHECK": "1",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "TMUX", "TMUX_PANE"):
            env.pop(var, None)

        launch = subprocess.run(
            [
                "tmux",
                "-S",
                self.socket_path,
                "new-session",
                "-d",
                "-s",
                "qwen",
                "-x",
                "200",
                "-y",
                "50",
                "qwen",
                "--approval-mode",
                "default",
                "--session-id",
                self._qwen_session_id,
                "--input-file",
                str(input_file_path(self.bridge_dir)),
                "--json-file",
                str(events_file_path(self.bridge_dir)),
            ],
            cwd=str(self.workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=_TMUX_TIMEOUT_S,
        )
        if launch.returncode != 0:
            detail = launch.stderr.strip() or launch.stdout.strip() or "<no output>"
            raise RuntimeError(f"tmux new-session for qwen failed: {detail}")

        ready = wait_for_ready(self.bridge_dir, timeout_s=_BOOT_TIMEOUT_S)
        assert ready, (
            "qwen TUI never booted its input watcher (no system event in the events file).\n"
            f"Pane:\n{_capture(self.socket_path, self.target)}"
        )

        self.mirror = _MirrorThread(self.stub.base_url, self.session_id, self.bridge_dir)
        self.mirror.start()

    def submit(self, text: str) -> None:
        submit_user_message(self.bridge_dir, content=text)

    def close(self) -> None:
        if self.mirror is not None:
            self.mirror.close()
        if self.stub is not None:
            self.stub.close()
        if self._socket_dir is not None:
            with contextlib.suppress(Exception):
                subprocess.run(
                    ["tmux", "-S", self.socket_path, "kill-server"],
                    capture_output=True,
                    timeout=_TMUX_TIMEOUT_S,
                )
            shutil.rmtree(self._socket_dir, ignore_errors=True)


@pytest.fixture
def proxy_blind_client() -> Iterator[httpx.Client]:
    with httpx.Client(trust_env=False, timeout=10.0) as client:
        yield client


@pytest.fixture
def stack_factory(
    mock_llm_server_url: str | None, tmp_path: Path
) -> Iterator[Callable[[str], _QwenMirrorStack]]:
    """Build a fresh qwen+mirror+stub stack per test (qwen boot is the slow part)."""
    stacks: list[_QwenMirrorStack] = []
    uuid_seq = itertools.count(0x2E7A9C4D1000)

    def _factory(session_id: str) -> _QwenMirrorStack:
        if mock_llm_server_url is None:
            pytest.skip("mock LLM server required (run without --llm-api-key)")
        qwen_session_id = f"1c6f8a24-9d3e-4c1a-8b5d-{next(uuid_seq):012x}"
        s = _QwenMirrorStack(mock_llm_server_url, tmp_path, session_id, qwen_session_id)
        stacks.append(s)
        return s

    yield _factory
    for s in stacks:
        s.close()


def _configure_tool_call_turn(mock_url: str, token: str, command: str) -> None:
    reset_mock_llm(mock_url)
    set_fallback_mock_llm(mock_url, "default", f"{token}-fallback-done")
    configure_mock_llm(
        mock_url,
        [
            {
                "text": "",
                "tool_calls": [
                    {
                        "call_id": f"call-{token}",
                        "name": "run_shell_command",
                        "arguments": json.dumps({"command": command}),
                    }
                ],
            }
        ],
        match=token,
        required_tools=["run_shell_command"],
    )


def _turn_completed(client: httpx.Client, mock_url: str, token: str, min_requests: int = 2) -> bool:
    """The tool ran and the post-tool-result model request reached the mock."""
    try:
        requests = client.get(f"{mock_url}/mock/requests").json().get("requests", [])
    except httpx.HTTPError:
        return False
    return len([r for r in requests if token in json.dumps(r)]) >= min_requests


def test_permission_mirror_tui_answers_first(
    stack_factory: Callable[[str], _QwenMirrorStack],
    proxy_blind_client: httpx.Client,
    mock_llm_server_url: str | None,
    tmp_path: Path,
) -> None:
    """TUI answers first: control_response lands while the card is parked.

    The mirror must POST external_elicitation_resolved (card clears) and skip
    the stale confirmation_response (nothing written to the input file).
    """
    assert mock_llm_server_url is not None
    stack = stack_factory("conv_mirror_tui_first")
    stack.start(stub_mode="park")

    token = "QWEN_MIRROR_TUI_FIRST_TOKEN"
    scratch = "mirror-tui-first-scratch"
    (stack.workspace / scratch).mkdir()
    _configure_tool_call_turn(mock_url=mock_llm_server_url, token=token, command=f"rm -rf {scratch}")

    stack.submit(f"Please run this command for me. {token}")

    # 1. The mirror parks the card at the stub (hook POST recorded).
    parked, park_at = _wait_for(lambda: bool(stack.stub.hook_posts()), _PARK_TIMEOUT_S)
    assert parked, (
        "web card never parked: mirror did not POST the can_use_tool control_request.\n"
        f"Pane:\n{_capture(stack.socket_path, stack.target)}"
    )
    park_path, park_body, _ = stack.stub.hook_posts()[0]
    assert park_path == f"/v1/sessions/{stack.session_id}/hooks/native-permission-request"
    assert park_body["agent"] == "qwen"
    assert park_body["policy_name"] == "qwen_native_permission"
    assert park_body["operation_type"] == "run_shell_command"
    assert park_body["content_preview"] == f"rm -rf {scratch}"
    elicitation_id = park_body["elicitation_id"]
    request_ids = [rid for rid, kind in _control_events(stack.bridge_dir) if kind == "request"]
    assert request_ids, "control_request never reached the events file"
    request_id = request_ids[-1]
    assert elicitation_id == qnp.qwen_permission_elicitation_id(stack.session_id, request_id)

    # 2. The TUI shows its approval prompt before we answer.
    prompt_seen, prompt_at = _wait_for(
        lambda: "Allow execution of" in _capture(stack.socket_path, stack.target),
        _ANSWER_TIMEOUT_S,
    )
    assert prompt_seen, (
        "qwen never showed its in-terminal approval prompt.\n"
        f"Pane:\n{_capture(stack.socket_path, stack.target)}"
    )

    # 3. Answer in the TUI: Enter selects "Yes, allow once".
    _run_tmux(stack.socket_path, "send-keys", "-t", stack.target, "Enter")

    # 4. qwen emits control_response while the stub card is still parked.
    control_response_seen: float | None = None
    deadline = time.monotonic() + _ANSWER_TIMEOUT_S
    while time.monotonic() < deadline:
        kinds = dict(_control_events(stack.bridge_dir))
        if request_id in kinds and kinds[request_id] == "response":
            control_response_seen = time.monotonic()
            break
        time.sleep(_POLL_S)
    assert control_response_seen is not None, (
        "control_response never arrived after the TUI answer.\n"
        f"Pane:\n{_capture(stack.socket_path, stack.target)}"
    )
    assert stack.stub.park_held.is_set() and not stack.stub._release.is_set(), (
        "control_response arrived only after the parked card was released — "
        "the card was no longer parked, so this is not the loser-release path"
    )

    # 5. The mirror clears the parked card via external_elicitation_resolved.
    resolved, resolved_at = _wait_for(
        lambda: any(
            body.get("type") == "external_elicitation_resolved"
            and body.get("data", {}).get("elicitation_id") == elicitation_id
            for _, body, _ in stack.stub.event_posts()
        ),
        _ANSWER_TIMEOUT_S,
    )
    assert resolved, "external_elicitation_resolved never reached the stub (card never cleared)"

    # 6. The stale confirmation_response is skipped: input file holds no confirmation.
    assert _input_commands(stack.bridge_dir) == [], (
        "a confirmation_response was written even though the TUI answered first"
    )

    # 7. Let the parked hook return (empty 2xx → resolved elsewhere) and the
    #    turn finish: the tool executes and the follow-up model request fires.
    stack.stub.release_park()
    completed, _ = _wait_for(
        lambda: _turn_completed(proxy_blind_client, mock_llm_server_url, token),
        _COMPLETION_TIMEOUT_S,
    )
    assert completed, (
        "turn never completed after the TUI approval.\n"
        f"Pane:\n{_capture(stack.socket_path, stack.target)}"
    )

    verdict = {
        "scenario": "tui_answers_first",
        "request_id": request_id,
        "elicitation_id": elicitation_id,
        "card_parked_at": park_at,
        "tui_prompt_seen_at": prompt_at,
        "control_response_seen_at": control_response_seen,
        "external_elicitation_resolved_at": resolved_at,
        "card_still_parked_when_control_response_landed": True,
        "stale_confirmation_skipped": True,
        "turn_completed": completed,
        "control_events": _control_events(stack.bridge_dir),
        "input_confirmations": _input_commands(stack.bridge_dir),
        "stub_event_posts": [(p, b) for p, b, _ in stack.stub.event_posts()],
        "pane_tail": _capture(stack.socket_path, stack.target)[-2000:],
    }
    out = tmp_path / "qwen_permission_mirror_tui_first_verdict.json"
    out.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(f"\nQWEN_MIRROR_VERDICT {json.dumps({'scenario': 'tui_answers_first', 'path': str(out)})}")


def test_permission_mirror_card_answers_first(
    stack_factory: Callable[[str], _QwenMirrorStack],
    proxy_blind_client: httpx.Client,
    mock_llm_server_url: str | None,
    tmp_path: Path,
) -> None:
    """Card answers first: confirmation_response goes to qwen, control_response only cleans up.

    The stub answers the parked hook with accept after a delay longer than the
    mirror's poll interval, so the card is genuinely parked before the verdict.
    The observed requirements: the mirror writes confirmation_response
    (allowed=True) to the input file before any control_response appears, and
    the later control_response triggers no external_elicitation_resolved.
    """
    assert mock_llm_server_url is not None
    stack = stack_factory("conv_mirror_card_first")
    # Delay > mirror poll interval (0.1s) so parking happens before the verdict.
    stack.start(stub_mode="verdict", verdict_delay_s=1.5)

    token = "QWEN_MIRROR_CARD_FIRST_TOKEN"
    scratch = "mirror-card-first-scratch"
    (stack.workspace / scratch).mkdir()
    _configure_tool_call_turn(mock_url=mock_llm_server_url, token=token, command=f"rm -rf {scratch}")

    stack.submit(f"Please run this command for me. {token}")

    parked, park_at = _wait_for(lambda: bool(stack.stub.hook_posts()), _PARK_TIMEOUT_S)
    assert parked, (
        "web card never parked: mirror did not POST the can_use_tool control_request.\n"
        f"Pane:\n{_capture(stack.socket_path, stack.target)}"
    )
    park_body = stack.stub.hook_posts()[0][1]
    elicitation_id = park_body["elicitation_id"]
    request_ids = [rid for rid, kind in _control_events(stack.bridge_dir) if kind == "request"]
    assert request_ids, "control_request never reached the events file"
    request_id = request_ids[-1]

    # The TUI prompt is up (the TUI did NOT answer — the card will).
    prompt_seen, _ = _wait_for(
        lambda: "Allow execution of" in _capture(stack.socket_path, stack.target),
        _ANSWER_TIMEOUT_S,
    )
    assert prompt_seen, (
        "qwen never showed its in-terminal approval prompt.\n"
        f"Pane:\n{_capture(stack.socket_path, stack.target)}"
    )

    # 1. The mirror writes confirmation_response (allowed=True) for the request.
    confirmation_seen: float | None = None
    deadline = time.monotonic() + _ANSWER_TIMEOUT_S
    while time.monotonic() < deadline:
        confirmations = _input_commands(stack.bridge_dir)
        if confirmations:
            confirmation_seen = time.monotonic()
            break
        time.sleep(_POLL_S)
    assert confirmation_seen is not None, (
        "mirror never wrote confirmation_response to the input file after the accept verdict"
    )
    assert confirmations == [
        {"type": "confirmation_response", "request_id": request_id, "allowed": True}
    ]

    # 2. The card answered first: no control_response yet when the confirmation
    #    was written.
    kinds_at_confirmation = dict(_control_events(stack.bridge_dir))
    assert kinds_at_confirmation.get(request_id) != "response", (
        "control_response landed before the card's confirmation_response — "
        "this is not the card-answers-first path"
    )

    # 3. qwen consumes the confirmation and emits control_response; the mirror
    #    treats it as cleanup only.
    control_response_seen: float | None = None
    deadline = time.monotonic() + _ANSWER_TIMEOUT_S
    while time.monotonic() < deadline:
        kinds = dict(_control_events(stack.bridge_dir))
        if kinds.get(request_id) == "response":
            control_response_seen = time.monotonic()
            break
        time.sleep(_POLL_S)
    assert control_response_seen is not None, (
        "control_response never arrived after the confirmation_response.\n"
        f"Pane:\n{_capture(stack.socket_path, stack.target)}"
    )

    # Give the mirror several poll cycles to (incorrectly) release the card.
    time.sleep(_POST_ANSWER_SETTLE_S)
    resolved_posts = [
        body
        for _, body, _ in stack.stub.event_posts()
        if body.get("type") == "external_elicitation_resolved"
    ]
    assert resolved_posts == [], (
        f"external_elicitation_resolved posted even though the card answered first: {resolved_posts}"
    )

    # 4. Exactly one confirmation ever written; the turn completes.
    completed, _ = _wait_for(
        lambda: _turn_completed(proxy_blind_client, mock_llm_server_url, token),
        _COMPLETION_TIMEOUT_S,
    )
    assert completed, (
        "turn never completed after the card approval.\n"
        f"Pane:\n{_capture(stack.socket_path, stack.target)}"
    )
    assert _input_commands(stack.bridge_dir) == [
        {"type": "confirmation_response", "request_id": request_id, "allowed": True}
    ]

    verdict = {
        "scenario": "card_answers_first",
        "request_id": request_id,
        "elicitation_id": elicitation_id,
        "card_parked_at": park_at,
        "confirmation_written_at": confirmation_seen,
        "control_response_seen_at": control_response_seen,
        "card_answered_before_control_response": True,
        "control_response_cleanup_only": True,
        "external_elicitation_resolved_posts": resolved_posts,
        "turn_completed": completed,
        "control_events": _control_events(stack.bridge_dir),
        "input_confirmations": _input_commands(stack.bridge_dir),
        "pane_tail": _capture(stack.socket_path, stack.target)[-2000:],
    }
    out = tmp_path / "qwen_permission_mirror_card_first_verdict.json"
    out.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(f"\nQWEN_MIRROR_VERDICT {json.dumps({'scenario': 'card_answers_first', 'path': str(out)})}")
