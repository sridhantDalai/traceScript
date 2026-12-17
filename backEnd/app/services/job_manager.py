"""Background analysis jobs.

* A bounded ``ThreadPoolExecutor`` runs analyses (OpenCV/NumPy release the GIL,
  so the API stays responsive); ``max_concurrent_jobs`` defaults to 1.
* Job state is mirrored to ``outputs/analyses/<id>/job.json`` so results survive
  a server restart; results older than ``analysis_ttl_hours`` are purged.
* Uploaded videos are deleted after processing unless ``keep_uploaded_videos``.
"""
from __future__ import annotations

import json
import logging
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from ..config import Settings, get_settings
from ..core.video_processor import VideoDecodeError
from .analysis_service import STAGES, AnalysisOptions, run_analysis

log = logging.getLogger(__name__)


class JobManager:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self._pool = ThreadPoolExecutor(max_workers=max(1, self.s.max_concurrent_jobs), thread_name_prefix="analysis")
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._futures: dict[str, Future] = {}

    # ------------------------------------------------------------ helpers
    def _dir(self, aid: str) -> Path:
        return self.s.analyses_dir / aid

    def _persist(self, job: dict) -> None:
        d = self._dir(job["analysis_id"])
        d.mkdir(parents=True, exist_ok=True)
        snap = {k: v for k, v in job.items() if k != "result"}
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(snap))
        tmp.replace(d / "job.json")

    def _update(self, aid: str, **kw) -> None:
        with self._lock:
            job = self._jobs[aid]
            job.update(kw)
            job["updated_at"] = time.time()
            self._persist(job)

    # --------------------------------------------------------------- API
    def create(self, upload_path: Path, file_name: str, file_size: int, options: AnalysisOptions) -> dict:
        aid = uuid.uuid4().hex[:16]
        now = time.time()
        job = {
            "analysis_id": aid, "status": "queued", "progress": 0.0, "current_stage": None, "message": "queued",
            "stages": [{"id": i, "title": t, "detail": d, "status": "pending", "started_at": None, "finished_at": None}
                       for i, t, d in STAGES],
            "file_name": file_name, "file_size_bytes": file_size, "created_at": now, "updated_at": now, "error": None,
        }
        with self._lock:
            self._jobs[aid] = job
            self._persist(job)
        self._futures[aid] = self._pool.submit(self._run, aid, upload_path, options)
        return job

    def get(self, aid: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(aid)
            if job is not None:
                return dict(job)
        d = self._dir(aid)
        if (d / "job.json").is_file():  # from a previous server run
            return json.loads((d / "job.json").read_text())
        return None

    def result(self, aid: str) -> dict | None:
        p = self._dir(aid) / "result.json"
        return json.loads(p.read_text()) if p.is_file() else None

    def wait(self, aid: str, timeout: float | None = None) -> None:
        f = self._futures.get(aid)
        if f is not None:
            f.result(timeout=timeout)

    def delete(self, aid: str) -> bool:
        job = self.get(aid)
        if job is None:
            return False
        if job["status"] in ("queued", "processing"):
            raise RuntimeError("job still running")
        with self._lock:
            self._jobs.pop(aid, None)
        shutil.rmtree(self._dir(aid), ignore_errors=True)
        return True

    def counts(self) -> dict[str, int]:
        with self._lock:
            out = {"queued": 0, "processing": 0, "completed": 0, "failed": 0}
            for j in self._jobs.values():
                out[j["status"]] = out.get(j["status"], 0) + 1
            return out

    def cleanup_expired(self) -> int:
        cutoff = time.time() - self.s.analysis_ttl_hours * 3600
        removed = 0
        for d in self.s.analyses_dir.glob("*"):
            jp = d / "job.json"
            try:
                ts = json.loads(jp.read_text())["updated_at"] if jp.is_file() else d.stat().st_mtime
            except (OSError, ValueError, KeyError):
                ts = d.stat().st_mtime
            if ts < cutoff and d.name not in self._jobs:
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
        for f in self.s.upload_tmp_dir.glob("*"):
            if f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)
        return removed

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------ worker
    def _run(self, aid: str, upload_path: Path, options: AnalysisOptions) -> None:
        order = [s[0] for s in STAGES]

        def progress(stage: str, frac: float, msg: str) -> None:
            with self._lock:
                job = self._jobs[aid]
                now = time.time()
                k = order.index(stage)
                for i, st in enumerate(job["stages"]):
                    if i < k and st["status"] in ("pending", "running"):
                        st["status"] = "completed"; st["finished_at"] = st["finished_at"] or now
                        st["started_at"] = st["started_at"] or now
                    elif i == k and st["status"] == "pending":
                        st["status"] = "running"; st["started_at"] = now
                job.update(progress=round(min(1.0, max(job["progress"], frac)), 4), current_stage=stage, message=msg,
                           updated_at=now)
                if stage != "tracking" or int(frac * 100) % 5 == 0:
                    self._persist(job)

        self._update(aid, status="processing", message="starting")
        try:
            result = run_analysis(upload_path, self._dir(aid), options, progress, self.s)
            (self._dir(aid) / "result.json").write_text(json.dumps(result))
            with self._lock:
                job = self._jobs[aid]
                for st in job["stages"]:
                    if st["status"] != "completed":
                        st["status"] = "completed"; st["finished_at"] = time.time()
            self._update(aid, status="completed", progress=1.0, message="analysis complete", current_stage=None)
        except VideoDecodeError as exc:
            self._fail(aid, "invalid_video", str(exc))
        except MemoryError:
            self._fail(aid, "out_of_memory", "ran out of memory — try a lower max_process_width or frame_step")
        except Exception as exc:  # noqa: BLE001
            log.error("analysis %s failed:\n%s", aid, traceback.format_exc())
            self._fail(aid, "internal_error", f"{type(exc).__name__}: {exc}")
        finally:
            if not self.s.keep_uploaded_videos:
                Path(upload_path).unlink(missing_ok=True)

    def _fail(self, aid: str, code: str, msg: str) -> None:
        with self._lock:
            for st in self._jobs[aid]["stages"]:
                if st["status"] == "running":
                    st["status"] = "failed"
        self._update(aid, status="failed", error={"code": code, "message": msg}, message=msg)


_manager: JobManager | None = None


def get_job_manager() -> JobManager:
    global _manager
    if _manager is None:
        _manager = JobManager()
    return _manager


def set_job_manager(m: JobManager | None) -> None:
    global _manager
    _manager = m
