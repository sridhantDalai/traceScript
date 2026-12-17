"""Register a labelled recording in the paired video dataset.

    .venv/Scripts/python scripts/dataset_add_sample.py path/to/video.mp4 "hello world" \
        --writer w01 --split train --style cursive --view top_down --pen-end tip

The transcription must be what was actually written (typed by the writer).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.datasets.video_dataset import DEFAULT_ROOT, add_sample  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("transcription")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--language", default="en")
    ap.add_argument("--style", default="unknown")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--writer", default="unknown")
    ap.add_argument("--view", default="unknown", help="top_down | side | oblique")
    ap.add_argument("--pen-end", default="tip", choices=["tip", "upper"])
    ap.add_argument("--device", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--no-copy", action="store_true")
    a = ap.parse_args()
    rec = add_sample(a.video, a.transcription, root=a.root, language=a.language, writing_style=a.style, split=a.split,
                     writer_id=a.writer, copy_video=not a.no_copy, visible_pen_end=a.pen_end,
                     recording={"camera_view": a.view, "device": a.device, "notes": a.notes})
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
