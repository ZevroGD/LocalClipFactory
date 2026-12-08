"""Subprocess helper: stream output line by line, keep full output in the log file only."""
import logging
import os
import subprocess
import threading
from typing import Callable, Optional

from . import live
from .errors import Cancelled

log = logging.getLogger("lcf.proc")

# Cooperative cancellation (used by the GUI): request_cancel() kills every running child process and makes the
# next run()/download check raise Cancelled. clear_cancel() is called before each new job.
_CANCEL = threading.Event()
_ACTIVE: set = set()
_LOCK = threading.Lock()


def request_cancel() -> None:
    _CANCEL.set()
    with _LOCK:
        for p in list(_ACTIVE):
            try: p.kill()
            except OSError: pass


def clear_cancel() -> None: _CANCEL.clear()


def _src(cmd: list[str]) -> str:
    name = os.path.basename(cmd[0]).lower()
    if name.endswith(".exe"):
        name = name[:-4]
    if name.startswith("python") and "yt_dlp" in cmd:
        return "yt-dlp"
    if name.startswith("python") and any(str(c).endswith("camdetect.py") for c in cmd):
        return "camera"
    if name.startswith("python") and "pip" in cmd:
        return "pip"
    return name


def active_children() -> list[tuple[str, int]]:
    with _LOCK:
        return [(getattr(p, "_lcf_src", "child"), p.pid) for p in _ACTIVE]
def cancelled() -> bool: return _CANCEL.is_set()


def run(cmd: list[str], on_line: Optional[Callable[[str], None]] = None, cwd=None, env=None) -> tuple[int, list[str]]:
    if _CANCEL.is_set():
        raise Cancelled("Cancelled.")
    log.debug("exec: %s", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                         errors="replace", creationflags=flags, cwd=cwd, env=env)
    p._lcf_src = _src(cmd)
    with _LOCK:
        _ACTIVE.add(p)
    lines: list[str] = []
    try:
        assert p.stdout
        for raw in p.stdout:
            line = raw.rstrip("\r\n")
            lines.append(line)
            log.debug("| %s", line)
            live.emit("log", src=p._lcf_src, text=line)
            if on_line:
                on_line(line)
        p.wait()
    except BaseException:
        p.kill()
        raise
    finally:
        with _LOCK:
            _ACTIVE.discard(p)
        if p.stdout:
            p.stdout.close()
    if _CANCEL.is_set():
        raise Cancelled("Cancelled.")
    return p.returncode, lines
