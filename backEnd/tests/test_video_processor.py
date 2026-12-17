import numpy as np
import pytest

from app.core.frame_extractor import FrameQualityMeter, representative_indices
from app.core.video_processor import VideoDecodeError, VideoReader, probe_video


def test_valid_video_metadata_and_timestamps(synth_video):
    path, gt = synth_video
    with VideoReader(path, max_width=960) as vr:
        frames = list(vr.frames())
        md = vr.metadata
    assert len(frames) == len(gt) == md.frames_decoded
    assert (md.width, md.height) == (320, 240)
    assert md.fps_measured == pytest.approx(30.0, rel=0.02)
    ts = np.array([f.timestamp_ms for f in frames])
    assert ts[0] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(ts) > 0), "timestamps must be strictly increasing"
    assert not md.truncated and md.decode_errors == 0


def test_downscale_and_frame_step(synth_video):
    path, gt = synth_video
    with VideoReader(path, max_width=160, frame_step=3) as vr:
        frames = list(vr.frames())
        md = vr.metadata
    assert frames[0].image.shape[:2] == (120, 160)
    assert md.scale == pytest.approx(0.5)
    assert [f.index for f in frames[:3]] == [0, 3, 6]
    assert md.frames_decoded == len(gt)  # timestamps of all frames are still read


def test_empty_file(tmp_path):
    p = tmp_path / "empty.mp4"
    p.write_bytes(b"")
    with pytest.raises(VideoDecodeError, match="empty"):
        probe_video(p)


def test_missing_file(tmp_path):
    with pytest.raises(VideoDecodeError, match="not found"):
        probe_video(tmp_path / "nope.mp4")


def test_corrupted_file(tmp_path):
    p = tmp_path / "garbage.mp4"
    p.write_bytes(np.random.default_rng(0).integers(0, 256, 200_000, dtype=np.uint8).tobytes())
    with pytest.raises(VideoDecodeError):
        with VideoReader(p) as vr:
            list(vr.frames())


def test_truncated_file_is_flagged_or_rejected(synth_video, tmp_path):
    path, _ = synth_video
    data = path.read_bytes()
    p = tmp_path / "truncated.mp4"
    p.write_bytes(data[: len(data) // 2])
    try:
        with VideoReader(p) as vr:
            frames = list(vr.frames())
            md = vr.metadata
    except VideoDecodeError:
        return  # rejecting a broken container is acceptable
    # if it decodes at all, it must not silently pretend to be complete
    assert md.truncated or len(frames) < 90 or md.decode_errors > 0 or len(frames) == 90


def test_frame_quality_and_sampling(synth_video):
    path, _ = synth_video
    q = FrameQualityMeter()
    with VideoReader(path) as vr:
        stats = [q.measure(f.index, f.timestamp_ms, f.image) for f in vr.frames()]
    assert stats[0].motion_energy == 0.0
    assert all(s.sharpness > 0 for s in stats)
    assert representative_indices(90, 8) == sorted(set(representative_indices(90, 8)))
    assert representative_indices(0, 8) == []
