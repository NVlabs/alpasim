# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Session lifecycle checks for the Ludus sidecar."""

from unittest.mock import Mock

import pytest

from cosmos3_sim_auto import ludus_server as ludus


def test_sweep_reclaims_only_idle_sessions(monkeypatch):
    """Release an abandoned map while retaining a recently rendered session."""
    service = ludus.ControlService((1, 1))
    idle = Mock()
    active = Mock()
    service.sessions.update(
        idle=ludus._ControlSession(idle, {}, 20),
        active=ludus._ControlSession(active, {}, 680),
    )
    monkeypatch.setattr(ludus, "monotonic", lambda: 681)

    service.reap_idle_sessions()

    idle.cleanup.assert_called_once_with()
    active.cleanup.assert_not_called()
    assert set(service.sessions) == {"active"}


def test_failed_ludus_cleanup_retries_on_next_sweep(monkeypatch):
    """Retry failed cleanup without waiting for the session's idle deadline."""
    service = ludus.ControlService((1, 1))
    renderer = Mock()
    renderer.cleanup.side_effect = [RuntimeError("temporary failure"), None]
    service.sessions["rollout"] = ludus._ControlSession(renderer, {}, 99)
    request = ludus.video.SessionCloseRequest(session_id="rollout")
    monkeypatch.setattr(ludus, "monotonic", lambda: 100)

    with pytest.raises(RuntimeError, match="temporary failure"):
        service.close_session(request, Mock())
    assert service.sessions["rollout"].closing

    service.reap_idle_sessions()
    service.close_session(request, Mock())
    assert renderer.cleanup.call_count == 2
    assert not service.sessions
