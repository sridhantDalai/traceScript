"""Experiments 4–7 — run the production pipeline on testing/1.mp4 and keep all artifacts.

Outputs (experiments/output/pipeline_test_video/): trajectory.csv/.json, analytics.json,
result.json, plots/*.png (raw vs smoothed, x/y/speed/accel/confidence vs time,
reconstruction canvas, direction rose, overlay), frames/*.jpg.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.services.analysis_service import AnalysisOptions, run_analysis  # noqa: E402

out = ROOT / "experiments" / "output" / "pipeline_test_video"
video = ROOT.parent / "testing" / "1.mp4"
t = time.time()
res = run_analysis(video, out, AnalysisOptions(visible_pen_end="upper", force_recognition_diagnostics=True),
                   progress=lambda st, f, m: print(f"[{f*100:5.1f}%] {st}: {m}") if f in (0.0, 1.0) or st != "tracking" else None)
(out / "result.json").write_text(json.dumps(res, indent=2))
print(json.dumps({k: res[k] for k in ("tracking", "trajectory_summary", "frame_quality", "processing", "warnings")}, indent=1))
print(json.dumps({k: v for k, v in res["analytics"].items() if k != "direction_change_indices"}, indent=1))
print("segments:", [(s["kind"], s["start_ms"], s["end_ms"]) for s in res["segmentation"]["segments"]])
print("boundaries:", len(res["segmentation"]["candidate_boundaries"]))
print("recognition:", json.dumps(res["recognition"], indent=1)[:1500])
print("wall %.1fs" % (time.time() - t))
