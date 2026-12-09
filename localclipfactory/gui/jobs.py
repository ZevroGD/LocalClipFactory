"""One background worker that runs jobs strictly one at a time (matches the 'one heavy task at a time' rule)."""
import logging
import queue
import re
import threading
import time
import traceback
from typing import Callable

from .. import live, proc
from ..errors import Cancelled, LCFError
from ..llm import LlamaServer

log = logging.getLogger("lcf.jobs")


class Job:
    def __init__(self, jid: int, kind: str, title: str, fn: Callable):
        self.id, self.kind, self.title, self.fn = jid, kind, title, fn
        self.status = "queued"            # queued | running | done | failed | cancelled
        self.progress, self.label, self.error = 0.0, "", None
        self.log: list[str] = []
        self.video_id = None
        self.result = None                # e.g. path of a file the UI should open when the job is done
        self.created, self.started, self.finished = time.time(), None, None
        self._stage = (0, 1, "")

    # --- called by job functions
    def say(self, msg: str) -> None:
        msg = str(msg).strip()
        if msg:
            self.log.append(msg); self.log = self.log[-200:]

    def stage(self, name: str, idx: int, total: int) -> None:
        self._stage = (idx, total, name); self.label = name; self.progress = idx / total

    def report(self, label: str, frac: float) -> None:
        idx, total, name = self._stage
        self.label = f"{name}: {label}" if name else label
        self.progress = min(1.0, (idx + max(0.0, min(1.0, frac))) / total)

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
                "progress": round(self.progress, 3), "label": self.label, "error": self.error,
                "video_id": self.video_id, "result": self.result, "log": self.log[-12:], "created": self.created,
                "started": self.started, "finished": self.finished}


class JobRunner:
    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.jobs: dict[int, Job] = {}
        self.lock = threading.Lock()
        self.next_id = 1
        self.current: Job | None = None
        self.stop = False
        self.thread = threading.Thread(target=self._loop, daemon=True, name="lcf-jobs")
        self.thread.start()

    def submit(self, kind: str, title: str, fn: Callable) -> Job:
        with self.lock:
            job = Job(self.next_id, kind, title, fn); self.next_id += 1
            self.jobs[job.id] = job
        self.q.put(job)
        return job

    def cancel(self, jid: int) -> bool:
        job = self.jobs.get(jid)
        if not job:
            return False
        if job.status == "queued":
            job.status, job.finished = "cancelled", time.time()
            return True
        if job.status == "running":
            job.label = "cancelling ..."
            proc.request_cancel(); LlamaServer.kill_all()
            return True
        return False

    def snapshot(self, limit: int = 25) -> list[dict]:
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda j: -j.id)[:limit]
        return [j.to_dict() for j in jobs]

    def clear_finished(self) -> int:
        with self.lock:
            done = [i for i, j in self.jobs.items() if j.status in ("done", "failed", "cancelled")]
            for i in done:
                del self.jobs[i]
        return len(done)

    def busy(self) -> bool:
        return any(j.status in ("queued", "running") for j in list(self.jobs.values()))

    def shutdown(self) -> None:
        self.stop = True
        for j in list(self.jobs.values()):
            if j.status in ("queued", "running"):
                self.cancel(j.id)
        self.q.put(None)

    def _loop(self) -> None:
        while not self.stop:
            job = self.q.get()
            if job is None or self.stop:
                return
            if job.status == "cancelled":
                continue
            self.current = job
            proc.clear_cancel()
            job.status, job.started = "running", time.time()
            live.emit("job_start", id=job.id, kind=job.kind, title=job.title)
            try:
                job.fn(job)
                job.status, job.progress, job.label = "done", 1.0, "done"
            except Cancelled:
                job.status, job.label = "cancelled", "cancelled"
            except LCFError as e:
                job.status, job.error = ("cancelled", None) if proc.cancelled() else ("failed", str(e))
            except Exception as e:                          # unexpected: keep the details in the log file
                log.error("job %s crashed:\n%s", job.id, traceback.format_exc())
                job.status, job.error = "failed", f"Unexpected error: {type(e).__name__}: {e} (see logs/lcf.log)"
            finally:
                job.finished = time.time(); self.current = None
                proc.clear_cancel()
                live.emit("job_end", id=job.id, kind=job.kind, status=job.status, error=job.error,
                          video_id=job.video_id, result=job.result)


class StdoutToJob:
    """Captures print() output of long helper functions (tool installers) into a job's label/log."""
    def __init__(self, job: Job): self.job, self.buf = job, ""

    def write(self, text: str) -> int:
        self.buf += text
        parts = re.split(r"[\r\n]", self.buf)
        self.buf = parts.pop()
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if "%" in part:
                self.job.label = part
            else:
                self.job.say(part)
        return len(text)

    def flush(self) -> None: pass
