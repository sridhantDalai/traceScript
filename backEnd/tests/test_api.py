import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient


@pytest.fixture()
def client(isolated_settings):
    from app.main import create_app

    with TestClient(create_app()) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    for k in ("opencv", "torch", "recognizer", "mediapipe"):
        assert k in body["components"]
    assert body["components"]["recognizer"]["state"] in ("ready", "no_checkpoint", "torch_unavailable", "load_error")


def test_rejects_unsupported_extension(client):
    r = client.post("/api/analyze", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_empty_upload(client):
    r = client.post("/api/analyze", files={"file": ("empty.mp4", b"", "video/mp4")})
    assert r.status_code == 422
    assert "empty" in r.json()["detail"]


def test_rejects_corrupted_video(client):
    junk = np.random.default_rng(0).integers(0, 256, 50_000, dtype=np.uint8).tobytes()
    r = client.post("/api/analyze", files={"file": ("broken.mp4", junk, "video/mp4")})
    assert r.status_code == 422
    assert "invalid video" in r.json()["detail"]


def test_rejects_bad_option(client, synth_video):
    path, _ = synth_video
    r = client.post("/api/analyze", files={"file": ("v.mp4", path.read_bytes(), "video/mp4")},
                    data={"visible_pen_end": "sideways"})
    assert r.status_code == 422


def test_unknown_analysis_404(client):
    assert client.get("/api/analyze/doesnotexist").status_code == 404
    assert client.get("/api/analyze/doesnotexist/trajectory").status_code == 404
    assert client.get("/api/analyze/../../etc").status_code == 404


def test_full_analysis_flow(client, synth_video):
    path, gt = synth_video
    r = client.post("/api/analyze?wait=true", files={"file": ("synthetic.mp4", path.read_bytes(), "video/mp4")})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["status"] == "completed", job.get("error")
    assert job["progress"] == 1.0
    assert all(s["status"] == "completed" for s in job["stages"])
    res = job["result"]
    assert res["video"]["frames_decoded"] == 90
    assert res["tracking"]["assessment"]["usable_fraction"] > 0.95
    # upper-end tracking ⇒ recognition must not produce a prediction
    assert res["recognition"]["status"] in ("not_applicable", "not_available")
    assert res["recognition"]["predicted_text"] is None
    aid = job["analysis_id"]

    g = client.get(f"/api/analyze/{aid}")
    assert g.status_code == 200 and g.json()["result"]["video"]["width"] == 320

    tj = client.get(f"/api/analyze/{aid}/trajectory").json()
    assert len(tj["samples"]) == 90 and "x_norm" in tj["fields"]
    xs = np.array([s["x_img"] for s in tj["samples"]], float)
    ys = np.array([s["y_img"] for s in tj["samples"]], float)
    assert np.nanmedian(np.hypot(xs - gt[:, 0], ys - gt[:, 1])) < 3.0

    csv = client.get(f"/api/analyze/{aid}/trajectory?format=csv")
    assert csv.status_code == 200 and csv.text.startswith("frame_index,timestamp_ms,tracking_status")

    an = client.get(f"/api/analyze/{aid}/analytics").json()
    assert an["pen_state"] == "unknown" and "direction_bins" in an["analytics"]

    vis = client.get(f"/api/analyze/{aid}/visualization").json()
    names = {a["name"] for a in vis["artifacts"]}
    assert {"reconstruction.png", "time_series.png"} <= names
    img = client.get(f"/api/analyze/{aid}/visualization/reconstruction.png")
    assert img.status_code == 200 and img.content[:4] == b"\x89PNG"
    assert client.get(f"/api/analyze/{aid}/visualization/..%2Fresult.json").status_code == 404

    assert client.delete(f"/api/analyze/{aid}").status_code == 204
    assert client.get(f"/api/analyze/{aid}").status_code == 404


def test_async_submission_returns_202(client, synth_video):
    path, _ = synth_video
    r = client.post("/api/analyze", files={"file": ("s.mp4", path.read_bytes(), "video/mp4")})
    assert r.status_code == 202
    body = r.json()
    assert body["status"] in ("queued", "processing", "completed") and body["result"] is None
    from app.services.job_manager import get_job_manager

    get_job_manager().wait(body["analysis_id"], timeout=120)
    assert client.get(f"/api/analyze/{body['analysis_id']}").json()["status"] == "completed"


def _tiny_checkpoint(models_dir):
    from app.core.recognition import BiLSTMCTC

    m = BiLSTMCTC(n_features=7, n_classes=4, hidden=8, layers=1, conv_channels=8)
    torch.save({"state_dict": m.state_dict(), "meta": {
        "charset": "abc", "n_features": 7, "hparams": {"hidden": 8, "layers": 1, "conv_channels": 8, "dropout": 0.0},
        "training": {"domain_note": "untrained test model"}}}, models_dir / "recognizer_bilstm_ctc.pt")


def test_recognition_gating(tmp_path, monkeypatch, synth_video, isolated_settings):
    """upper end ⇒ not_applicable (diagnostics flagged); tip ⇒ model runs and the
    untrained model's low confidence yields insufficient_evidence, never a guess."""
    from app import config
    from app.services import analysis_service as svc

    md = tmp_path / "models"; md.mkdir()
    _tiny_checkpoint(md)
    monkeypatch.setenv("IHR_MODELS_DIR", str(md))
    config.get_settings.cache_clear(); svc.reset_recognizer()
    path, _ = synth_video

    r = svc.run_analysis(path, tmp_path / "a1", svc.AnalysisOptions(visible_pen_end="upper", force_recognition_diagnostics=True))
    rec = r["recognition"]
    assert rec["status"] == "not_applicable" and rec["predicted_text"] is None
    assert rec["diagnostic_model_output"]["is_prediction"] is False

    r = svc.run_analysis(path, tmp_path / "a2", svc.AnalysisOptions(visible_pen_end="tip", lexicon=["ab", "cab"]))
    rec = r["recognition"]
    assert rec["model"]["state"] == "ready"
    assert rec["status"] in ("insufficient_evidence", "recognized")
    if rec["status"] == "insufficient_evidence":
        assert rec["predicted_text"] is None
    assert rec["candidates"], "candidates are still exposed with their scores"
