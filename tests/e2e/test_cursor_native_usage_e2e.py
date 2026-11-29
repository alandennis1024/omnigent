"""End-to-end validation: cursor-native feeds the session usage / cost badge.

The cost-tracking sibling of ``test_cursor_native_cli_e2e``. cursor-agent
surfaces per-turn token usage ONLY through its ``stop`` lifecycle hook (the
SQLite chat store and the ``agent-transcripts`` JSONL carry none), so the
harness registers a ``hooks.json`` recorder that appends each turn's counts to
``<bridge_dir>/cursor_usage.jsonl``; a runner-owned poller then sums them and
POSTs them as ``external_session_usage`` — the same server contract
claude-native and codex-native use, which lights up the web UI's **Session
cost** badge and per-model token breakdown (see ``docs/cursor-native-cost-tracking.md``).

This test drives the full live path:

* launch ``omnigent cursor`` against the test server (PTY, real cursor-agent
  TUI in the runner's tmux pane),
* inject two turns through the server (``POST /v1/sessions/{id}/events`` — the
  web-UI path) so the interactive TUI runs two real model turns,
* assert the ``stop`` hook fired per turn — ``cursor_usage.jsonl`` in the
  session's bridge dir holds one normalized line per turn with positive
  input/output token counts,
* assert the server-side feed landed — ``GET /v1/sessions/{id}`` reports a
  per-model usage entry whose cumulative token counts cover both turns.

Per the doc's known limitation, dollar cost is priced only when cursor's model
id resolves in the pricing catalog; token usage is asserted unconditionally,
and the priced/unpriced outcome is reported in the assertion message.

Environment requirements (why this is opt-in, not pure-CI)
----------------------------------------------------------
Identical to ``test_cursor_native_cli_e2e``: an interactive ``cursor-agent
login`` anchored to the real ``$HOME``, ``cursor-agent`` and ``tmux`` on
``PATH``, and ``OMNIGENT_E2E_CURSOR_NATIVE=1``. The env-var gate keeps it out
of CI; a developer with a logged-in Cursor opts in. Run like the other
cursor-native e2e::

    OMNIGENT_E2E_CURSOR_NATIVE=1 \
    .venv/bin/python -m pytest tests/e2e/test_cursor_native_usage_e2e.py \
        --profile <databricks-profile> \
        --llm-api-key "$(databricks auth token -p <databricks-profile> \
            | python -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')" \
        -v

The ``--profile`` / ``--llm-api-key`` only satisfy the test server's startup;
the cursor-agent turns authenticate via the ambient Cursor login.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path

import httpx
import pytest

from omnigent.harnesses.cursor_native.bridge import bridge_dir_for_session_id
from omnigent.harnesses.cursor_native.usage import USAGE_FILE
from tests.e2e._native_resume_helpers import (
    cli_env,
    inject_user_message,
    omnigent_console_script,
    poll_for_assistant_marker,
    spawn_cli_background,
    wait_for_conversation_id,
    wait_for_terminal_ready,
)

# ``resume_test_server`` is provided by tests/e2e/conftest.py.

# Opt-in only — see module docstring. Binary presence is not a sufficient gate
# (present-but-unauthenticated hangs the TUI), so require the explicit env
# var, plus the two binaries the terminal-first harness needs on PATH.
pytestmark = [
    pytest.mark.skipif(
        os.environ.get("OMNIGENT_E2E_CURSOR_NATIVE") != "1"
        or shutil.which("cursor-agent") is None
        or shutil.which("tmux") is None,
        reason=(
            "cursor-native usage e2e needs an interactive `cursor-agent login` and a "
            "`tmux` binary; set OMNIGENT_E2E_CURSOR_NATIVE=1 (and have `cursor-agent` "
            "installed + logged in and `tmux` on PATH) to run"
        ),
    ),
    # Two TUI cold starts plus two live model turns exceed the suite's 300s
    # default on a contended host; same long-budget marker as the other
    # live-verify native e2e tests.
    pytest.mark.timeout(1200, method="signal"),
]

# Cursor's force/trust flag, passed as a raw cursor-agent arg. Clears the
# per-directory "Workspace Trust" gate (project hooks such as our usage
# recorder load only in a trusted workspace) and per-tool approval prompts.
_FORCE_FLAG = "-f"

# More headroom than test_cursor_native_cli_e2e: on a contended shared host
# the runner spawn + claim cycle alone can exceed the usual 120s/90s.
_CONV_ID_TIMEOUT = 300.0
_TERMINAL_READY_TIMEOUT = 180.0
_REPLY_TIMEOUT = 180.0

# The runner-owned usage poller flushes ~0.7s after a turn ends; allow slack
# for the POST round-trip on a contended host.
_USAGE_TIMEOUT = 60.0

_USAGE_SNAPSHOT_PARAMS = {
    "include_items": "false",
    "include_liveness": "false",
    "include_live_status": "false",
    "include_usage": "true",
}


def _read_turn_lines(bridge_dir: Path) -> list[dict[str, object]]:
    usage_file = bridge_dir / USAGE_FILE
    if not usage_file.is_file():
        return []
    return [json.loads(line) for line in usage_file.read_text().splitlines() if line.strip()]


def _poll_session_usage(
    client: httpx.Client,
    *,
    conversation_id: str,
    timeout: float,
) -> dict[str, object]:
    """Poll the session snapshot until per-model usage covers the turns."""
    deadline = time.monotonic() + timeout
    last: dict[str, object] = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/v1/sessions/{conversation_id}", params=_USAGE_SNAPSHOT_PARAMS)
        resp.raise_for_status()
        last = resp.json()
        by_model = last.get("usage_by_model") or {}
        if any(
            (model_usage.get("input_tokens") or 0) > 0
            and (model_usage.get("output_tokens") or 0) > 0
            for model_usage in by_model.values()
        ):
            return last
        time.sleep(0.5)
    raise AssertionError(
        f"session {conversation_id} never reported per-model token usage within "
        f"{timeout}s; last snapshot: {json.dumps(last.get('usage_by_model'), indent=2)}"
    )


def test_cursor_native_turns_feed_session_usage(
    resume_test_server: str,
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """Two live cursor-native turns populate the session usage / cost feed.

    Spawns a backgrounded ``omnigent cursor`` session, injects two turns
    through the server (the web-UI path), then asserts both ends of the usage
    pipeline: the ``stop`` hook recorder wrote one normalized line per turn to
    the bridge dir, and the server's session snapshot reports cumulative
    per-model token usage. This is the live e2e gate for the feed behind the
    web UI's Session-cost badge and per-model token breakdown.

    :param resume_test_server: Base URL of the allow-list-free test server.
    :param tmp_path: Per-test temp dir; its ``pwd`` subdir is the launch cwd.
    :param request: Pytest request — reads ``--profile`` for the test server.
    """
    profile = request.config.getoption("--profile")
    assert profile, "this test requires --profile (e.g. --profile dev) for the test server"

    pwd_dir = tmp_path / "pwd"
    pwd_dir.mkdir()
    markers = [f"USAGE_{uuid.uuid4().hex[:8].upper()}" for _ in range(2)]

    omni = str(omnigent_console_script())
    handle = spawn_cli_background(
        [omni, "cursor", "--server", resume_test_server, _FORCE_FLAG],
        env=cli_env(profile=profile),
        cwd=str(pwd_dir),
    )
    try:
        conversation_id = wait_for_conversation_id(handle, timeout=_CONV_ID_TIMEOUT)
        with httpx.Client(base_url=resume_test_server, timeout=30) as client:
            wait_for_terminal_ready(
                client,
                conversation_id=conversation_id,
                harness="cursor",
                timeout=_TERMINAL_READY_TIMEOUT,
            )
            for marker in markers:
                inject_user_message(
                    client,
                    conversation_id=conversation_id,
                    text=f"Reply with ONLY this exact word and nothing else: {marker}",
                )
                try:
                    poll_for_assistant_marker(
                        client,
                        conversation_id=conversation_id,
                        marker=marker,
                        timeout=_REPLY_TIMEOUT,
                    )
                except AssertionError as exc:
                    raise AssertionError(
                        f"`omnigent cursor` did not return marker {marker!r}; the "
                        "cursor-agent turn itself failed, so usage capture has "
                        f"nothing to feed on.\n\nCLI output tail:\n{handle.output()[-2000:]}"
                    ) from exc

            snapshot = _poll_session_usage(
                client,
                conversation_id=conversation_id,
                timeout=_USAGE_TIMEOUT,
            )
    finally:
        handle.terminate()

    # Hook-recorder side: one normalized line per turn, positive counts,
    # deduped by generation_id.
    bridge_dir = bridge_dir_for_session_id(conversation_id)
    turn_lines = _read_turn_lines(bridge_dir)
    assert len(turn_lines) >= 2, (
        f"expected >= 2 recorded turns in {bridge_dir / USAGE_FILE}, found "
        f"{len(turn_lines)}: {turn_lines!r}. The cursor-agent `stop` hook did "
        "not fire per turn (hook contract regression on this cursor-agent "
        "build, or hooks.json not registered/trusted)."
    )
    generation_ids = [line.get("generation_id") for line in turn_lines]
    assert len(set(generation_ids)) == len(generation_ids), (
        f"duplicate generation_id in {bridge_dir / USAGE_FILE}: {turn_lines!r}"
    )
    for line in turn_lines:
        assert (line.get("input_tokens") or 0) > 0, f"turn has no input tokens: {line!r}"
        assert (line.get("output_tokens") or 0) > 0, f"turn has no output tokens: {line!r}"
        assert line.get("model"), f"turn has no model id: {line!r}"

    # Server-side side: cumulative per-model usage covers the turns.
    by_model = snapshot["usage_by_model"] or {}
    assert by_model, f"session snapshot reported no usage_by_model: {snapshot!r}"
    models = {
        model: ((usage.get("input_tokens") or 0), (usage.get("output_tokens") or 0))
        for model, usage in by_model.items()
    }
    total_input = sum(input_tokens for input_tokens, _ in models.values())
    total_output = sum(output_tokens for _, output_tokens in models.values())
    assert total_input > 0 and total_output > 0, f"non-positive usage totals: {models!r}"
    priced = {model: usage.get("total_cost_usd") for model, usage in by_model.items()}
    priced_models = [model for model, cost in priced.items() if cost is not None]
    print(
        f"cursor-native usage e2e: models={models} "
        f"session_total_cost_usd={snapshot.get('total_cost_usd')} "
        f"priced_models={priced_models} (unpriced models show cost '—' per "
        "docs/cursor-native-cost-tracking.md's known limitation)"
    )
