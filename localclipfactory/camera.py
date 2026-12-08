"""Facecam support: detection (OpenCV, optional, runs in a separate process), manual override, and helpers.
Detected / manual camera info lives in processing/<id>/camera.json with coordinates relative to the frame (0..1)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import proc
from .errors import LCFError

_avail: dict = {}


class CameraError(LCFError): pass


def pylibs(paths) -> Path:
    return paths.tools / "pylibs"


def _env(paths) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(pylibs(paths)) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUTF8"] = "1"
    return env


def available(paths, refresh: bool = False) -> str | None:
    """OpenCV version if OpenCV and numpy can be imported (from tools/pylibs or the system), else None. Cached."""
    key = str(paths.root)
    hit = _avail.get(key)
    if hit and not refresh and (hit[0] or time.time() - hit[1] < 10):
        return hit[0]
    ver = None
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        probe = ("import cv2, numpy, os\n"
                 "c = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_alt2.xml'))\n"
                 "assert not c.empty()\nprint(cv2.__version__)")      # OpenCV 5 builds may lack the face model: then not usable
        r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                           timeout=60, env=_env(paths), creationflags=flags)
        ver = r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, subprocess.TimeoutExpired):
        ver = None
    _avail[key] = (ver, time.time())
    return ver


def install_opencv(paths, say=print) -> None:
    """pip-install OpenCV (headless build) and numpy into tools/pylibs: inside the app folder, no admin rights."""
    target = pylibs(paths); target.mkdir(parents=True, exist_ok=True)
    say("Installing OpenCV into tools/pylibs (about 100 MB of disk, Apache-2.0 licence) ...")
    code, lines = proc.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--upgrade", "--target", str(target),
                            "opencv-python-headless>=4.8,<5"])
    if code != 0:
        tail = " | ".join(l for l in lines[-4:] if l.strip())
        raise CameraError("Installing OpenCV failed" + (": no pip in this Python (the embeddable build has none)" if "No module named pip" in tail else "") + f". {tail}")
    if not available(paths, refresh=True):
        raise CameraError("OpenCV was installed but cannot be imported.")


def path_for(paths, vid: str) -> Path:
    return paths.video_work_dir(vid) / "camera.json"


def load(paths, vid: str) -> dict | None:
    try:
        return json.loads(path_for(paths, vid).read_text("utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def save(paths, vid: str, data: dict) -> None:
    p = path_for(paths, vid); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(data, indent=1), encoding="utf-8"); os.replace(tmp, p)


def set_manual(paths, vid: str, rect: list[float]) -> dict:
    if not (isinstance(rect, (list, tuple)) and len(rect) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in rect)):
        raise CameraError("The camera rectangle must be four numbers: x, y, width, height (0..1).")
    x, y, w, h = (float(v) for v in rect)
    if not (0 <= x < 1 and 0 <= y < 1 and 0.04 <= w <= 1 and 0.04 <= h <= 1 and x + w <= 1.001 and y + h <= 1.001):
        raise CameraError("The camera rectangle is outside the picture or too small.")
    old = load(paths, vid) or {}
    data = {"found": True, "mode": "full_frame" if w * h > 0.55 else "overlay", "rect": [round(x, 4), round(y, 4), round(w, 4), round(h, 4)],
            "manual": True, "method": "manual", "source": old.get("source")}
    save(paths, vid, data)
    return data


def set_none(paths, vid: str) -> dict:
    data = {"found": False, "manual": True, "reason": "turned off by you"}
    save(paths, vid, data)
    return data


def describe(cam: dict | None) -> str:
    if not cam:
        return "Camera: not checked yet"
    if not cam.get("found"):
        return "Camera: none" + (f" ({cam['reason']})" if cam.get("reason") else "")
    kind = "drawn by you" if cam.get("manual") else f"detected, confidence {cam.get('confidence', '?')}"
    if cam["mode"] == "full_frame":
        return f"Camera: the whole frame is the speaker ({kind})"
    x, y, w, h = cam["rect"]
    pos = ("top" if y + h / 2 < 0.5 else "bottom") + "-" + ("left" if x + w / 2 < 0.5 else "right")
    return f"Camera: {pos} corner, {w:.0%} x {h:.0%} of the frame ({kind})"


def crop_x_for(cam: dict | None, src_w: int, src_h: int) -> float | None:
    """Horizontal position (0..1) of a 9:16 centre crop that keeps the speaker's face in the middle."""
    if not cam or not cam.get("found") or not cam.get("face"):
        return None
    fx, _, fw, _ = cam["face"]
    cw = (src_h * 9 / 16) / src_w
    if cw >= 1:
        return 0.5
    return max(0.0, min(1.0, (fx + fw / 2 - cw / 2) / (1 - cw)))


def detect(paths, cfg, vid: str, src: Path, duration: float, progress=None) -> dict:
    from . import live, tools
    if not available(paths):
        raise CameraError("Camera detection needs OpenCV. Install it from the Models & tools tab, or run: "
                          "launch.bat tools install-opencv. (You can also draw the camera region by hand.)")
    exe = tools.find(paths, cfg, "ffmpeg")
    out = path_for(paths, vid).with_suffix(".det.json")
    out.parent.mkdir(parents=True, exist_ok=True); out.unlink(missing_ok=True)
    cmd = [sys.executable, str(Path(__file__).with_name("camdetect.py")), "--src", str(src), "--ffmpeg", exe, "--out", str(out),
           "--duration", f"{duration:.2f}", "--samples", str(cfg["camera"]["samples"])]

    def on_line(line: str):
        if progress and line.startswith("camdetect: frame "):
            try:
                a, b = line.split("frame ")[1].split(",")[0].split("/")
                progress(int(a) / int(b))
            except ValueError:
                pass

    live.set_task("Looking for the streamer's webcam overlay (sampling frames, finding a face that stays in one place)")
    code, lines = proc.run(cmd, on_line, env=_env(paths))
    if code != 0 or not out.exists():
        raise CameraError("Camera detection failed: " + " | ".join(l for l in lines[-3:] if l.strip()))
    res = json.loads(out.read_text("utf-8")); out.unlink(missing_ok=True)
    res["manual"] = False
    save(paths, vid, res)
    return res
