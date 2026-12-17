from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

TEST_VIDEO = ROOT.parent / "testing" / "1.mp4"


@pytest.fixture(scope="session")
def synth_video(tmp_path_factory):
    from synthetic import make_video

    d = tmp_path_factory.mktemp("synth")
    p = d / "synthetic.mp4"
    gt = make_video(p, n=90)
    return p, gt


@pytest.fixture(scope="session")
def synth_video_occluded(tmp_path_factory):
    from synthetic import make_video

    d = tmp_path_factory.mktemp("synth_occ")
    p = d / "occluded.mp4"
    hide = set(range(30, 33)) | set(range(55, 70))  # short (3) and long (15) occlusions
    gt = make_video(p, n=90, hide=hide)
    return p, gt, hide


@pytest.fixture()
def isolated_settings(tmp_path, monkeypatch):
    """Fresh settings + job manager writing into a temp directory."""
    from app import config
    from app.services import analysis_service, job_manager

    monkeypatch.setenv("IHR_DATA_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("IHR_UPLOAD_TMP_DIR", str(tmp_path / "out" / "_uploads"))
    monkeypatch.setenv("IHR_HAND_LANDMARKS_ENABLED", "false")
    config.get_settings.cache_clear()
    job_manager.set_job_manager(None)
    analysis_service.reset_recognizer()
    s = config.get_settings()
    yield s
    jm = job_manager._manager
    if jm is not None:
        jm.shutdown()
    job_manager.set_job_manager(None)
    analysis_service.reset_recognizer()
    config.get_settings.cache_clear()
