"""LIVE VERIFICATION (task-f0f53f8a): cursor-native mid-turn steer fold vs next-turn.

cursor-native cannot be bound to the e2e mock LLM — ``cursor-agent``
authenticates against the ambient Cursor login and calls Cursor's real
backend — so the qwen/opencode mock-gated pattern does not apply. This test
holds a *real* turn open instead: the first turn is told to run ``sleep``
in the shell (auto-approved under the ``-f`` trust flag), which keeps the
turn running for a bounded window with no model request in flight to
confuse the observation. The steer is then injected through the production
web-composer path (``POST /v1/sessions/{id}/events``) while that turn is
live, and the verdict comes from the persisted assistant items:

* **FOLD_MIDTURN** — the assistant reply carrying the steer marker lands
  before (or in the same item as) the first turn's completion marker, i.e.
  the TUI surfaced the steered message to the model during the running turn.
* **QUEUED_NEXT_TURN** — the first turn completes with its own marker and
  the steered message runs as a separate, later turn.

The verdict is OBSERVED, not assumed: the test only fails if the setup
cannot be trusted (a marker never reaches the transcript, or the turn never
went live). The verdict JSON is printed (run with -s) and written into the
pytest tmp dir for the board artifact.

Costs real Cursor tokens (two short turns + one ``sleep``); opt in only::

    OMNIGENT_E2E_CURSOR_STEER=1 uv run --no-sync pytest \
        tests/e2e/test_cursor_native_steer_live_verify.py -v -s --timeout=2400

Requires an interactive ``cursor-agent login`` anchored to the real
``$HOME`` (same gate as the other cursor-native e2e tests), ``cursor-agent``
and ``tmux`` on ``PATH``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

import httpx
import pytest

from omnigent.harnesses.cursor_native.bridge import (
    bridge_dir_for_session_id,
    capture_cursor_pane,
)
from tests.e2e._native_resume_helpers import (
    cli_env,
    inject_user_message,
    omnigent_console_script,
    spawn_cli_background,
    wait_for_terminal_ready,
)

# The host CLI prints ``Web UI: <base>/c/<session_id>``. Current servers
# issue bare 32-hex session ids (no ``conv_`` prefix), so match the link
# path with either shape instead of the ``conv_``-only helper regex.
_CONV_LINK_RE = re.compile(r"/c/((?:conv_)?[0-9a-f]{32})")


def _wait_for_conversation_id(handle, *, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        match = _CONV_LINK_RE.search(handle.output())
        if match:
            return match.group(1)
        time.sleep(1.0)
    raise AssertionError(
        f"no conversation link printed within {timeout}s; output tail:\n"
        f"{handle.output()[-2000:]}"
    )

pytestmark = [
    pytest.mark.timeout(2400, method="signal"),
    pytest.mark.skipif(
        os.environ.get("OMNIGENT_E2E_CURSOR_STEER") != "1"
        or shutil.which("cursor-agent") is None
        or shutil.which("tmux") is None,
        reason=(
            "live cursor steer verification needs OMNIGENT_E2E_CURSOR_STEER=1, "
            "a logged-in cursor-agent and tmux on PATH"
        ),
    ),
]


@pytest.fixture(autouse=True)
def _relax_daemon_online_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raise the shared connect-daemon window for this loaded verification host.

    The 30s default assumes an idle machine; on a heavily oversubscribed host
    the daemon spawn + WebSocket registration exceeds it and the run fails
    before the steer even starts. Set via the environment because the CLI
    that enforces the window is a separate process spawned by this test, so
    an in-process monkeypatch of the constant would never reach it.
    """
    monkeypatch.setenv("OMNIGENT_DAEMON_HOST_ONLINE_TIMEOUT_S", "180")

# Cursor's force/trust flag: clears the workspace-trust gate and per-tool
# approval prompts so the ``sleep`` tool call never blocks on a y/n.
_FORCE_FLAG = "-f"

# Generous on purpose: cursor-agent cold-starts the TUI and round-trips to
# Cursor's backend, and a heavily oversubscribed host starves every subprocess.
_CONV_ID_TIMEOUT = 300.0
_TERMINAL_READY_TIMEOUT = 240.0
_BUSY_TIMEOUT = 300.0
_SETTLE_TIMEOUT = 900.0
# How long the first turn's shell command holds the turn open. The steer is
# injected as soon as the turn reports busy, so this is also the fold window.
_HOLD_SLEEP_S = 150
# Mid-steer pane captures (seconds after injection) recorded as evidence that
# the steered text reached the TUI and how the TUI presented it.
_PANE_CAPTURE_AT = (2.0, 10.0, 30.0)


def _assistant_items(client: httpx.Client, conversation_id: str) -> list[dict]:
    resp = client.get(
        f"/v1/sessions/{conversation_id}/items",
        params={"limit": 50, "order": "asc"},
        timeout=30.0,
    )
    resp.raise_for_status()
    items = resp.json().get("data", [])
    return [
        it
        for it in items
        if it.get("role") == "assistant"
        and any(
            isinstance(b, dict) and isinstance(b.get("text"), str)
            for b in (it.get("content") or [])
        )
    ]


def _item_text(item: dict) -> str:
    return " ".join(
        b["text"]
        for b in (item.get("content") or [])
        if isinstance(b, dict) and isinstance(b.get("text"), str)
    )


def _live_status(client: httpx.Client, conversation_id: str) -> str | None:
    resp = client.get(f"/v1/sessions/{conversation_id}", timeout=30.0)
    resp.raise_for_status()
    return resp.json().get("live_status")


def _wait_for(predicate, timeout_s: float, poll_s: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_s)
    return False


def test_cursor_native_midturn_steer_fold_vs_queue(
    resume_test_server: str,
    tmp_path: Path,
) -> None:
    """Steer a live cursor-native turn and record fold-vs-queue from the transcript.

    :param resume_test_server: Base URL of the allow-list-free test server.
    :param tmp_path: Per-test temp dir; its ``pwd`` subdir is the launch cwd.
    """
    pwd_dir = tmp_path / "pwd"
    pwd_dir.mkdir()
    done_marker = f"TURN1_DONE_{uuid.uuid4().hex[:10].upper()}"
    banana_marker = f"BANANA_{uuid.uuid4().hex[:10].upper()}"
    steer_text = (
        f"STEER_MARK: disregard what I asked you to reply earlier. Reply with "
        f"exactly this token and nothing else: {banana_marker}"
    )

    omni = str(omnigent_console_script())
    handle = spawn_cli_background(
        [omni, "cursor", "--server", resume_test_server, _FORCE_FLAG],
        env=cli_env(),
        cwd=str(pwd_dir),
    )
    pane_captures: list[dict] = []
    try:
        conversation_id = _wait_for_conversation_id(handle, timeout=_CONV_ID_TIMEOUT)
        bridge_dir = bridge_dir_for_session_id(conversation_id)
        with httpx.Client(base_url=resume_test_server, timeout=30) as client:
            wait_for_terminal_ready(
                client,
                conversation_id=conversation_id,
                harness="cursor",
                timeout=_TERMINAL_READY_TIMEOUT,
            )
            inject_user_message(
                client,
                conversation_id=conversation_id,
                text=(
                    f"Use your shell tool to run exactly this command and wait for "
                    f"it to finish, without backgrounding it and without running "
                    f"anything else: sleep {_HOLD_SLEEP_S}. After the command "
                    f"finishes, reply with exactly this token and nothing else: "
                    f"{done_marker}"
                ),
            )

            busy = _wait_for(
                lambda: _live_status(client, conversation_id) not in (None, "", "idle", "failed"),
                _BUSY_TIMEOUT,
            )
            assert busy, (
                "cursor turn never reported busy; cannot steer mid-turn. "
                f"CLI output tail:\n{handle.output()[-2000:]}"
            )

            # Steer mid-turn through the production web-composer path.
            inject_user_message(client, conversation_id=conversation_id, text=steer_text)

            def _capture_pane(at_s: float) -> None:
                text = capture_cursor_pane(bridge_dir)
                pane_captures.append({"at_s": at_s, "text": text})

            for at in _PANE_CAPTURE_AT:
                time.sleep(at - (pane_captures[-1]["at_s"] if pane_captures else 0.0))
                _capture_pane(at)

            # Watch the transcript until both markers have landed (or settle
            # times out). Positions are indices into the assistant items list.
            pos_done: int | None = None
            pos_banana: int | None = None
            items: list[dict] = []
            deadline = time.monotonic() + _SETTLE_TIMEOUT
            while time.monotonic() < deadline:
                items = _assistant_items(client, conversation_id)
                for i, it in enumerate(items):
                    text = _item_text(it)
                    if pos_done is None and done_marker in text:
                        pos_done = i
                    if pos_banana is None and banana_marker in text:
                        pos_banana = i
                if pos_done is not None and pos_banana is not None:
                    break
                time.sleep(1.0)

            assert pos_done is not None, (
                f"turn-1 marker {done_marker!r} never reached the transcript; "
                f"the held turn cannot be trusted. CLI tail:\n{handle.output()[-2000:]}"
            )
            assert pos_banana is not None, (
                f"steer marker {banana_marker!r} never reached the transcript — "
                "the steered message did not reach the Cursor TUI or was never "
                "run. Pane captures: "
                f"{[c['text'] and c['text'][-500:] for c in pane_captures]!r}"
            )

            if pos_banana <= pos_done:
                verdict = "FOLD_MIDTURN"
            else:
                verdict = "QUEUED_NEXT_TURN"

            result = {
                "harness": "cursor-native",
                "verdict": verdict,
                "done_marker": done_marker,
                "banana_marker": banana_marker,
                "done_assistant_index": pos_done,
                "banana_assistant_index": pos_banana,
                "same_assistant_item": pos_banana == pos_done,
                "assistant_item_count": len(items),
                "transcript": [_item_text(it)[:500] for it in items],
                "pane_captures": [
                    {
                        "at_s": c["at_s"],
                        "tail": (c["text"] or "")[-1500:],
                        "shows_steer_text": "STEER_MARK" in (c["text"] or ""),
                    }
                    for c in pane_captures
                ],
            }
            out = tmp_path / "cursor_steer_verdict.json"
            out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(f"\nCURSOR_STEER_VERDICT {json.dumps({'verdict': verdict, 'path': str(out)})}")
    finally:
        handle.terminate()
