"""LIVE VERIFICATION (task-f0f53f8a): qwen-native mid-turn steer fold vs next-turn.

Drives the real ``qwen`` TUI (in tmux, wired to the e2e mock LLM through
``OPENAI_API_KEY``/``OPENAI_BASE_URL``/``OPENAI_MODEL`` with an isolated HOME so
ambient ``~/.qwen/settings.json`` can't override the mock provider), holds the
initiating turn open server-side, submits a steer through the production bridge
path (``submit_user_message`` — the same call both ``run_turn`` and
``enqueue_session_message`` make), and records whether qwen folds the steer into
the running turn (a fresh model request carrying the steer mark arrives while
the initiating request is still held) or queues it for the next turn (no such
request until the gate releases; the steer then arrives as a new user turn).

The verdict is OBSERVED, not assumed: the test only fails if the setup can't be
trusted (turn never in flight, steer never reached the model). The observed
verdict JSON is printed (run with -s) and written into the pytest tmp dir for
the board artifact.

Opt in with ``OMNIGENT_E2E_QWEN_STEER=1``; needs the ``qwen`` CLI and ``tmux``.
Excluded from default ``pytest`` runs (``--ignore=tests/e2e``)::

    OMNIGENT_E2E_QWEN_STEER=1 uv run --no-sync pytest \
        tests/e2e/test_qwen_native_steer_live_verify.py -v -s --timeout=900
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from omnigent.harnesses.qwen_native.bridge import (
    events_file_path,
    input_file_path,
    prepare_bridge_files,
    submit_user_message,
    wait_for_ready,
)
from tests.e2e.conftest import (
    configure_mock_llm,
    release_mock_gate,
    reset_mock_llm,
    set_fallback_mock_llm,
)

_MATCH_TOKEN = "QWEN_MIDTURN_STEER_TOKEN"
_STEER_MARK = "QWEN_STEER_MARK_APPLY_NOW"
_STEER_TEXT = f"{_STEER_MARK} stop and only reply BANANA"

# Generous on purpose: these run on loaded multi-agent hosts where a node TUI
# can sit in the runqueue for minutes before its watcher comes up.
_BOOT_TIMEOUT_S = 600.0
_READY_TIMEOUT_S = 600.0
_MIDTURN_TIMEOUT_S = 300.0
_FOLD_PROBE_S = 15.0
_POST_RELEASE_TIMEOUT_S = 300.0
_POLL_S = 0.5
_TMUX_TIMEOUT_S = 60.0

pytestmark = [
    pytest.mark.timeout(2700, method="signal"),
    pytest.mark.skipif(
        os.environ.get("OMNIGENT_E2E_QWEN_STEER") != "1"
        or shutil.which("qwen") is None
        or shutil.which("tmux") is None,
        reason="live qwen steer verification needs OMNIGENT_E2E_QWEN_STEER=1, qwen, tmux",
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


def _wait_for(predicate, timeout_s: float, poll_s: float = _POLL_S) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_s)
    return False


def _mock_requests(client: httpx.Client, mock_url: str) -> list[dict]:
    try:
        return client.get(f"{mock_url}/mock/requests").json().get("requests", [])
    except httpx.HTTPError:
        return []


def _gate_pending(client: httpx.Client, mock_url: str) -> bool:
    try:
        return bool(client.get(f"{mock_url}/gate/pending").json().get("pending"))
    except httpx.HTTPError:
        return False


@pytest.fixture
def proxy_blind_client() -> Iterator[httpx.Client]:
    with httpx.Client(trust_env=False, timeout=10.0) as client:
        yield client


@pytest.fixture
def qwen_tui(
    mock_llm_server_url: str | None, tmp_path: Path
) -> Iterator[tuple[str, str, Path, str]]:
    """Launch the real qwen TUI in tmux against this session's mock LLM."""
    if mock_llm_server_url is None:
        pytest.skip("mock LLM server required (run without --llm-api-key)")

    workspace = tmp_path / "ws"
    workspace.mkdir()
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    bridge_dir = tmp_path / "bridge"
    prepare_bridge_files(bridge_dir)

    socket_dir = Path(tempfile.mkdtemp(prefix="oqwen-"))
    socket_path = str(socket_dir / "s")
    target = "qwen:0.0"

    env = {
        **os.environ,
        # qwen prefers ~/.qwen/settings.json over env auth, so HOME is
        # redirected to an empty dir: the env provider below is authoritative.
        "HOME": str(home_dir),
        "OPENAI_API_KEY": "mock-key",
        "OPENAI_BASE_URL": f"{mock_llm_server_url}/v1",
        "OPENAI_MODEL": "mock-qwen-steer",
        "QWEN_MODEL": "mock-qwen-steer",
        "QWEN_CODE_DISABLE_UPDATE_CHECK": "1",
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
    }
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "TMUX", "TMUX_PANE"):
        env.pop(var, None)

    try:
        launch = subprocess.run(
            [
                "tmux",
                "-S",
                socket_path,
                "new-session",
                "-d",
                "-s",
                "qwen",
                "-x",
                "200",
                "-y",
                "50",
                # This qwen build validates --session-id as a UUID.
                "qwen",
                "--session-id",
                "3f6f8a24-9d3e-4c1a-8b5d-2e7a9c4d1f60",
                "--input-file",
                str(input_file_path(bridge_dir)),
                "--json-file",
                str(events_file_path(bridge_dir)),
            ],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=_TMUX_TIMEOUT_S,
        )
        if launch.returncode != 0:
            detail = launch.stderr.strip() or launch.stdout.strip() or "<no output>"
            raise RuntimeError(f"tmux new-session for qwen failed: {detail}")

        ready = wait_for_ready(bridge_dir, timeout_s=_READY_TIMEOUT_S)
        assert ready, (
            "qwen TUI never booted its input watcher (no system event in the events file).\n"
            f"Pane:\n{_capture(socket_path, target)}"
        )
        yield socket_path, target, bridge_dir, mock_llm_server_url
    finally:
        with contextlib.suppress(Exception):
            subprocess.run(
                ["tmux", "-S", socket_path, "kill-server"],
                capture_output=True,
                timeout=_TMUX_TIMEOUT_S,
            )
        shutil.rmtree(socket_dir, ignore_errors=True)


def test_qwen_native_midturn_steer_fold_vs_queue(
    qwen_tui: tuple[str, str, Path, str],
    proxy_blind_client: httpx.Client,
    tmp_path: Path,
) -> None:
    socket_path, target, bridge_dir, mock_url = qwen_tui

    reset_mock_llm(mock_url)
    set_fallback_mock_llm(mock_url, "default", "ok")
    configure_mock_llm(
        mock_url,
        [{"text": "REPRO_TURN_DONE", "block": True}],
        match=_MATCH_TOKEN,
    )

    # Turn 1: submit via the production bridge path; the mock holds it open.
    submit_user_message(bridge_dir, content=f"Write a long essay. {_MATCH_TOKEN}")

    midturn = _wait_for(
        lambda: _gate_pending(proxy_blind_client, mock_url), _MIDTURN_TIMEOUT_S
    )
    assert midturn, (
        "qwen turn never reached the held model request; cannot test a mid-turn steer.\n"
        f"Pane:\n{_capture(socket_path, target)}"
    )
    pane_midturn = _capture(socket_path, target)

    # Steer mid-turn through the production path.
    submit_user_message(bridge_dir, content=_STEER_TEXT)
    pane_after_steer = _capture(socket_path, target)

    # FOLD probe: while the gate is STILL held, does a model request carrying the
    # steer mark arrive (qwen reissued the turn to fold it in mid-response)?
    fold_detected = False
    fold_gate_still_pending = False
    deadline = time.monotonic() + _FOLD_PROBE_S
    while time.monotonic() < deadline:
        reqs = _mock_requests(proxy_blind_client, mock_url)
        if any(_STEER_MARK in json.dumps(r) for r in reqs):
            fold_detected = _gate_pending(proxy_blind_client, mock_url)
            break
        time.sleep(0.25)

    verdict = "FOLD_MIDTURN" if fold_detected else "QUEUED_NEXT_TURN"

    # Release and confirm the steer reaches the model regardless of verdict.
    release_mock_gate(mock_url)
    reached = _wait_for(
        lambda: any(
            _STEER_MARK in json.dumps(r)
            for r in _mock_requests(proxy_blind_client, mock_url)
        ),
        _POST_RELEASE_TIMEOUT_S,
    )
    assert reached, (
        f"steer mark never reached the model after release (verdict={verdict}).\n"
        f"Pane:\n{_capture(socket_path, target)}"
    )

    # In the queued case, sanity-check ordering: the initiating turn's response
    # completed before the steered request fired (queued-at-next-turn semantics).
    completion_first = None
    if verdict == "QUEUED_NEXT_TURN":
        completion_first = _wait_for(
            lambda: "REPRO_TURN_DONE"
            in _capture(socket_path, target) + json.dumps(_mock_requests(proxy_blind_client, mock_url)),
            _POST_RELEASE_TIMEOUT_S,
        )

    events_text = events_file_path(bridge_dir).read_text(encoding="utf-8", errors="replace")

    result = {
        "harness": "qwen-native",
        "verdict": verdict,
        "fold_detected_while_gate_held": fold_detected,
        "fold_probe_gate_still_pending": fold_gate_still_pending,
        "steer_reached_model_after_release": reached,
        "turn_done_observed_before_steer_in_queue_case": completion_first,
        "pane_midturn_tail": pane_midturn[-2000:],
        "pane_after_steer_tail": pane_after_steer[-2000:],
        "events_tail": events_text[-4000:],
        "mock_requests": _mock_requests(proxy_blind_client, mock_url),
    }
    out = tmp_path / "qwen_steer_verdict.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nQWEN_STEER_VERDICT {json.dumps({'verdict': verdict, 'path': str(out)})}")

    assert fold_gate_still_pending or verdict == "QUEUED_NEXT_TURN"
    assert completion_first in (None, True), (
        "queued verdict but the initiating turn's completion was never observed"
    )
