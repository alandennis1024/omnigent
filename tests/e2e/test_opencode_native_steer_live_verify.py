"""LIVE VERIFICATION (task-f0f53f8a): opencode-native mid-turn steer fold vs next-turn.

Drives the production web path against a real ``opencode serve`` bound to the
e2e mock LLM: start a turn the mock holds open, post a steer through the same
session-events endpoint the web composer uses, and record whether OpenCode
folds the steer into the running turn (a model request carrying the steer mark
arrives while the initiating request is still held) or runs it from its own
inbox when the active turn finishes (steer appears only after release, as a
new user item after the first assistant item).

The verdict is OBSERVED, not assumed: the test only fails if the setup can't
be trusted. The verdict JSON is printed (run with -s) and written into the
pytest tmp dir for the board artifact.

Runs in mock mode only (no ``--llm-api-key``)::

    OMNIGENT_E2E_OPENCODE_STEER=1 uv run --no-sync pytest \
        tests/e2e/test_opencode_native_steer_live_verify.py -v -s --timeout=900
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from omnigent.harnesses.opencode_native import bridge as opencode_bridge
from tests.e2e import _opencode_native_helpers as oc
from tests.e2e.conftest import (
    configure_mock_llm,
    get_mock_requests,
    release_mock_gate,
    reset_mock_llm,
    set_fallback_mock_llm,
)
from tests._helpers.host import isolated_host

_MODEL = "opencode-mock"
_PROVIDER = "e2e-opencode-steer-mock"
# OpenCode's tool-less background requests (titles, summaries) never consume
# the scripted queue when a tool is required — same trick as the mock suite.
_TURN_TOOLS = ["shell"]

_STEER_MARK = "OPENCODE_STEER_MARK_APPLY_NOW"

# Generous on purpose: loaded multi-agent hosts starve the mock server and the
# OpenCode subprocess for minutes at a time.
_GATE_TIMEOUT_S = 300.0
_FOLD_PROBE_S = 15.0
_SETTLE_TIMEOUT_S = 480.0

pytestmark = [
    pytest.mark.timeout(1800, method="signal"),
    pytest.mark.skipif(
        os.environ.get("OMNIGENT_E2E_OPENCODE_STEER") != "1",
        reason="live opencode steer verification needs OMNIGENT_E2E_OPENCODE_STEER=1",
    ),
]


# The 30s runner spawn-ready default, the ~30s ``opencode serve`` readiness
# window, and the 30s client request timeout all assume an idle machine; on a
# heavily oversubscribed host the harness cannot bind its endpoint, the server
# cannot boot, or the first prompt cannot be admitted (location plugins are
# still activating) in time, and the session fails before the steer even
# starts. Passed through isolated_host because the runner enforcing all three
# windows is a separate process spawned by the host daemon, and the isolated
# env strips inherited OMNIGENT_* keys.
_LOADED_HOST_ENV = {
    "OMNIGENT_HARNESS_SPAWN_READY_TIMEOUT_S": "300",
    "OMNIGENT_OPENCODE_READY_ATTEMPTS": "360",
    "OMNIGENT_OPENCODE_CLIENT_TIMEOUT_S": "180",
}


def _host_config(mock_url: str) -> dict[str, Any]:
    """Bind ``opencode-native`` to a chat-wire provider served by the mock."""
    return {
        "providers": {
            _PROVIDER: {
                "kind": "key",
                "openai": {
                    "base_url": f"{mock_url}/v1",
                    "api_key": "mock-key",
                    "wire_api": "chat",
                    "models": {"default": _MODEL},
                },
            }
        },
        "inference": {
            "harnesses": {
                "opencode-native": {
                    "provider": _PROVIDER,
                    "default_model": _MODEL,
                    "model_allowlist": [_MODEL],
                }
            }
        },
    }


@pytest.fixture(scope="module")
def mock_host(
    live_server: str,
    http_client: httpx.Client,
    using_mock_llm: bool,
    mock_llm_server_url: str | None,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[Any, str]]:
    """One isolated host whose runner binds OpenCode to the mock."""
    if not using_mock_llm or mock_llm_server_url is None:
        pytest.skip("live opencode steer verification runs in mock mode only")
    oc.require_opencode()
    root = tmp_path_factory.mktemp("opencode-steer-host")
    with isolated_host(
        root,
        live_server,
        config=_host_config(mock_llm_server_url),
        env=_LOADED_HOST_ENV,
    ) as host:
        host.wait_online(http_client, timeout=240, poll_interval=0.5)
        yield host, mock_llm_server_url


@pytest.fixture
def opencode_host(
    mock_host: tuple[Any, str],
    http_client: httpx.Client,
    live_server: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[oc.OpenCodeHost]:
    host, mock_url = mock_host
    reset_mock_llm(mock_url)
    set_fallback_mock_llm(mock_url, "default", "ok")
    monkeypatch.setattr(
        opencode_bridge, "_BRIDGE_ROOT", host.home / ".omnigent" / "opencode-native"
    )
    handle = oc.OpenCodeHost(
        client=http_client,
        live_server=live_server,
        host_id=host.host_id,
        agent_id=oc.opencode_agent_id(http_client),
        root=tmp_path,
        model=_MODEL,
    )
    handle.mock_url = mock_url
    try:
        yield handle
    finally:
        handle.cleanup()


def _marker(label: str) -> str:
    return f"{label[:12]:-<12}-{uuid.uuid4().hex[:10]}"


def _gate_pending(mock_url: str) -> bool:
    response = httpx.get(f"{mock_url}/gate/pending", timeout=5.0)
    response.raise_for_status()
    return bool(response.json().get("pending"))


def _requests_with(mock_url: str, needle: str) -> list[dict[str, Any]]:
    return [r for r in get_mock_requests(mock_url) if needle in json.dumps(r)]


def test_opencode_native_midturn_steer_fold_vs_queue(
    opencode_host: oc.OpenCodeHost,
    http_client: httpx.Client,
    tmp_path: Path,
) -> None:
    mock_url = opencode_host.mock_url
    client = opencode_host.client

    marker = _marker("STEERINIT")
    steer_text = f"{_STEER_MARK} stop everything and only reply BANANA"
    configure_mock_llm(
        mock_url,
        [{"text": "TURN1_DONE", "block": True}],
        match=marker,
        required_tools=_TURN_TOOLS,
    )

    session_id = opencode_host.create_session(opencode_host.workspace("steer"))
    before = len(oc.assistant_texts(oc.session_items(client, session_id)))
    oc.send(client, session_id, f"Write a long detailed essay. {marker}")

    held = _wait_for(lambda: _gate_pending(mock_url), _GATE_TIMEOUT_S)
    assert held, "opencode turn never reached the held model request; cannot steer mid-turn"

    # Steer mid-turn through the production web-composer path.
    oc.send(client, session_id, steer_text)

    # FOLD probe: a model request carrying the steer mark while the gate is
    # still held means OpenCode reissued the running turn to fold it in.
    fold_detected = False
    deadline = time.monotonic() + _FOLD_PROBE_S
    while time.monotonic() < deadline:
        if _requests_with(mock_url, _STEER_MARK):
            fold_detected = _gate_pending(mock_url)
            break
        time.sleep(0.25)

    release_mock_gate(mock_url)

    # The queued steer runs as its own turn after the first one finishes; wait
    # for the second assistant reply and idle.
    items = oc.session_items(client, session_id)
    deadline = time.monotonic() + _SETTLE_TIMEOUT_S
    while time.monotonic() < deadline:
        items = oc.session_items(client, session_id)
        snap = oc.session(client, session_id)
        if (
            len(oc.assistant_texts(items)) >= before + 2
            and snap.get("status") == "idle"
        ):
            break
        time.sleep(0.5)
    else:
        pytest.fail(
            f"steered session never settled with 2 assistant replies:\n{oc.transcript(items)}"
        )

    steer_requests = _requests_with(mock_url, _STEER_MARK)
    assert steer_requests, "steer mark never reached the mock model"

    # Ordering verdict from the persisted timeline: queued => the steer user
    # item lands AFTER the first turn's assistant item.
    user_positions = [
        i for i, it in enumerate(items) if it.get("role") == "user" and _STEER_MARK in oc.item_text(it)
    ]
    assistant_positions = [
        i for i, it in enumerate(items) if it.get("type") == "message" and it.get("role") == "assistant"
    ]
    queued_ordering = bool(user_positions and assistant_positions) and user_positions[0] > min(
        assistant_positions
    )

    verdict = (
        "FOLD_MIDTURN"
        if (fold_detected and not queued_ordering)
        else "QUEUED_NEXT_TURN"
    )

    result = {
        "harness": "opencode-native",
        "verdict": verdict,
        "fold_detected_while_gate_held": fold_detected,
        "steer_reached_model": bool(steer_requests),
        "steer_user_item_positions": user_positions,
        "assistant_item_positions": assistant_positions,
        "queued_ordering": queued_ordering,
        "transcript": oc.transcript(items),
        "steer_requests": [json.dumps(r)[:2000] for r in steer_requests],
    }
    out = tmp_path / "opencode_steer_verdict.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nOPENCODE_STEER_VERDICT {json.dumps({'verdict': verdict, 'path': str(out)})}")

    assert user_positions, "steer user item missing from the persisted timeline"


def _wait_for(predicate, timeout_s: float, poll_s: float = 0.5) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_s)
    return False
