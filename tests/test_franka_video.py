from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("av")


def test_video_status_matches_scoring(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from _franka_video import status

    assert status({"success": True}) == "Passed"
    assert "height" in status(
        dict(success=False, reason="task goal", supported=True, threaded=True)
    )
    assert "tracking" in status(
        dict(success=False, reason="joint tracking", supported=True, threaded=True)
    )
