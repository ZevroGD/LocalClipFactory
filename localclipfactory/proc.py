"""Subprocess helper: stream output line by line, keep full output in the log file only."""
import logging
import os
import subprocess
from typing import Callable, Optional

log = logging.getLogger("lcf.proc")


def run(cmd: list[str], on_line: Optional[Callable[[str], None]] = None, cwd=None) -> tuple[int, list[str]]:
    log.debug("exec: %s", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                         errors="replace", creationflags=flags, cwd=cwd)
    lines: list[str] = []
    try:
        assert p.stdout
        for raw in p.stdout:
            line = raw.rstrip("\r\n")
            lines.append(line)
            log.debug("| %s", line)
            if on_line:
                on_line(line)
        p.wait()
    except BaseException:
        p.kill()
        raise
    finally:
        if p.stdout:
            p.stdout.close()
    return p.returncode, lines
