"""Evaluate the recogniser on labelled VIDEO samples (CER / WER).

    .venv/Scripts/python scripts/evaluate_video_dataset.py --split test

Refuses to print accuracy numbers when there is no labelled data.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import get_settings  # noqa: E402
from app.core.decoder import beam_search, cer, wer  # noqa: E402
from app.core.recognition import Recognizer  # noqa: E402
from app.datasets.video_dataset import DEFAULT_ROOT, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    samples = load(a.root, split=a.split)
    if not samples:
        print(json.dumps({"split": a.split, "n": 0, "result": "no labelled pen-tip video samples — no accuracy can be reported"}))
        return 1
    s = get_settings()
    rec = Recognizer(s.models_dir / s.recognizer_checkpoint, prefer_cuda=s.use_cuda)
    st = rec.status()
    if st.state != "ready":
        print(json.dumps({"error": st.detail}))
        return 2
    rows = []
    for smp in samples:
        f = smp.features(rec.meta.get("arc_step", 0.05))
        if f is None:
            rows.append({"id": smp.record["sample_id"], "ref": smp.record["transcription"], "hyp": None})
            continue
        hyp = beam_search(rec.log_probs(f), rec.charset, beam=16, top_k=1)[0].text
        rows.append({"id": smp.record["sample_id"], "ref": smp.record["transcription"], "hyp": hyp})
    scored = [r for r in rows if r["hyp"] is not None]
    out = {"split": a.split, "n": len(rows), "n_scored": len(scored),
           "cer_mean": round(sum(cer(r["ref"], r["hyp"]) for r in scored) / max(1, len(scored)), 4),
           "wer_mean": round(sum(wer(r["ref"], r["hyp"]) for r in scored) / max(1, len(scored)), 4),
           "rows": rows}
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
