"""Local web GUI: a tiny HTTP server on 127.0.0.1 (stdlib only). No external assets, works offline.
Protection: random per-run token (cookie, SameSite=Strict), Host/Origin checks, JSON-only POST bodies."""
import contextlib
import http.server
import json
import mimetypes
import re
import secrets
import socketserver
import threading
import urllib.parse
from pathlib import Path

from .. import config, tools
from ..db import DB
from ..errors import LCFError
from ..models import REGISTRY, ModelManager
from ..pipeline import Pipeline
from .jobs import JobRunner, StdoutToJob

STATIC = Path(__file__).parent / "static"
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CLIP_FILES = {"clip.mp4": "video/mp4", "captions.srt": "text/plain; charset=utf-8", "captions.ass": "text/plain; charset=utf-8"}
VERDICTS = ("good", "bad", "maybe", "clear")

# Settings editable in the GUI: dotted path -> validator. Everything else stays in config.json.
def _choice(*opts): return lambda v: v in opts
def _int(lo, hi): return lambda v: isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi
def _bool(v): return isinstance(v, bool)
FIELDS = {
    "whisper.model": _choice(*[k for k, s in REGISTRY.items() if s.kind == "whisper"]),
    "whisper.language": lambda v: isinstance(v, str) and re.fullmatch(r"auto|[a-z]{2,3}", v) is not None,
    "whisper.beam_size": _int(1, 5),
    "llm.model": _choice(*[k for k, s in REGISTRY.items() if s.kind == "llm"]),
    "highlights.final_count": _int(1, 20), "highlights.min_score": _int(0, 100), "highlights.min_payoff": _int(0, 10),
    "highlights.min_hook": _int(0, 10), "highlights.min_standalone": _int(0, 10),
    "highlights.max_evaluations": _int(1, 100), "highlights.min_s": _int(5, 120), "highlights.max_s": _int(10, 180),
    "render.layout": _choice("auto", "blur_fit", "center_crop"),
    "render.resolution": _choice(720, 1080),
    "captions.preset": _choice("classic", "bold", "boxed", "karaoke"),
    "qc.enabled": _bool, "metadata.add_shorts_tag": _bool,
}


class ApiError(Exception):
    def __init__(self, status: int, message: str, **extra): super().__init__(message); self.status, self.extra = status, extra


class App:
    def __init__(self, paths, token: str):
        self.paths, self.token = paths, token
        self.runner = JobRunner()
        self.server = None

    def cfg(self) -> dict: return config.load(self.paths)
    def db(self) -> DB: return DB(self.paths.db_file, recover=False)

    # ---------------------------------------------------------------- reads
    def state(self) -> dict:
        cfg, db = self.cfg(), self.db()
        try:
            videos = []
            for v in db.list_videos():
                n_sel = db.conn.execute("SELECT COUNT(*) FROM candidates WHERE video_id=? AND status='selected'", (v["id"],)).fetchone()[0]
                n_clips = db.conn.execute("SELECT COUNT(*) FROM clips WHERE video_id=?", (v["id"],)).fetchone()[0]
                stages = {s["stage"]: s["status"] for s in db.conn.execute("SELECT stage,status FROM stages WHERE video_id=?", (v["id"],))}
                videos.append({"id": v["id"], "title": v["title"], "channel": v["channel"], "duration": v["duration"],
                               "status": v["status"], "error": v["error"], "stages": stages, "selected": n_sel,
                               "clips": n_clips, "created": v["created"]})
        finally:
            db.close()
        mm = ModelManager(self.paths, cfg)
        keys = ("whisper.model", "whisper.language", "whisper.beam_size", "llm.model", "highlights.final_count",
                "highlights.min_score", "highlights.min_payoff", "highlights.min_hook", "highlights.min_standalone",
                "highlights.max_evaluations", "highlights.min_s", "highlights.max_s", "render.layout",
                "captions.preset", "qc.enabled", "metadata.add_shorts_tag")
        settings = {k: _get(cfg, k) for k in keys}
        settings["render.resolution"] = 720 if int(cfg["render"]["width"]) == 720 else 1080
        return {"root": str(self.paths.root), "tools": tools.status(self.paths, cfg), "models": mm.table(),
                "videos": videos, "jobs": self.runner.snapshot(), "settings": settings,
                "registry": {k: {"kind": s.kind, "license": s.license, "note": s.note, "approx_mb": s.approx_mb}
                             for k, s in REGISTRY.items()}}

    def video(self, vid: str) -> dict:
        db = self.db()
        try:
            v = db.get_video(vid)
            if not v:
                raise ApiError(404, "Unknown video.")
            cands = [json.loads(r["data"]) for r in db.list_candidates(vid)]
            clips = []
            for r in db.list_clips(vid):
                d = json.loads(r["data"] or "{}")
                clips.append({"id": r["cand_id"], "decision": r["decision"], "title": r["title"], "path": r["path"],
                              "metadata": d.get("metadata"), "qc": d.get("qc"), "layout": d.get("layout")})
            fb = {f"{r['kind']}:{r['cand_id']}": {"verdict": r["verdict"], "note": r["note"]} for r in db.list_feedback(vid)}
            arts = db.artifacts(vid)
        finally:
            db.close()
        src = self._source(vid)
        return {"video": dict(v), "candidates": cands, "clips": clips, "feedback": fb,
                "has_transcript": "transcript" in arts, "has_source": bool(src),
                "source_url": f"/media/{vid}/source" if src else None}

    def transcript(self, vid: str) -> dict:
        db = self.db()
        try:
            arts = db.artifacts(vid)
        finally:
            db.close()
        if "transcript" not in arts or not self.paths.abs(arts["transcript"]).exists():
            raise ApiError(404, "No transcript yet.")
        t = json.loads(self.paths.abs(arts["transcript"]).read_text("utf-8"))
        return {"model": t.get("model"), "language": t.get("language_detected"),
                "segments": [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in t["segments"][:6000]]}

    def _source(self, vid: str):
        d = self.paths.video_download_dir(vid)
        if d.is_dir():
            for p in sorted(d.glob("source.*")):
                if p.suffix not in (".json", ".part"):
                    return p
        return None

    def log_tail(self, n: int = 200) -> str:
        f = self.paths.logs / "lcf.log"
        if not f.exists():
            return ""
        return "\n".join(f.read_text("utf-8", errors="replace").splitlines()[-n:])

    # ---------------------------------------------------------------- actions
    def _need_models(self, cfg: dict, keys: list[str]) -> None:
        mm = ModelManager(self.paths, cfg)
        missing = [{"key": k, "approx_mb": REGISTRY[k].approx_mb, "license": REGISTRY[k].license, "note": REGISTRY[k].note}
                   for k in keys if not mm.installed(REGISTRY[k])]
        if missing:
            raise ApiError(409, "Models need to be downloaded first.", missing_models=missing)

    def _pipeline(self, job):
        cfg = self.cfg()
        db = self.db()
        return cfg, db, Pipeline(self.paths, cfg, db, progress=job.report)

    def add_video(self, body: dict) -> dict:
        target = str(body.get("target", "")).strip().strip('"')
        if not target:
            raise ApiError(400, "Enter a video URL or a local file path.")
        if not (target.startswith(("http://", "https://")) or Path(target).is_file()):
            raise ApiError(400, "That is neither an http(s) URL nor an existing file.")
        analyse = bool(body.get("analyse", True))
        cfg = self.cfg()
        if analyse and not body.get("models_ok"):
            self._need_models(cfg, [cfg["whisper"]["model"], cfg["llm"]["model"]])

        def work(job):
            _, db, pl = self._pipeline(job)
            try:
                stages = ["Download / prepare"] + (["Transcribe", "Find clips"] if analyse else [])
                job.stage(stages[0], 0, len(stages))
                vid = pl.process(target); job.video_id = vid
                if analyse:
                    job.stage(stages[1], 1, len(stages)); pl.transcribe(vid, say=job.say)
                    job.stage(stages[2], 2, len(stages)); pl.highlights(vid, say=job.say)
            finally:
                db.close()
        return self.runner.submit("add", f"Add: {target[-60:]}", work).to_dict()

    def analyse(self, vid: str, body: dict) -> dict:
        self._known(vid)
        cfg = self.cfg()
        if not body.get("models_ok"):
            self._need_models(cfg, [cfg["whisper"]["model"], cfg["llm"]["model"]])
        force = bool(body.get("force"))

        def work(job):
            _, db, pl = self._pipeline(job)
            try:
                job.video_id = vid
                job.stage("Transcribe", 0, 2); pl.transcribe(vid, force=force, say=job.say)
                job.stage("Find clips", 1, 2); pl.highlights(vid, force=force, say=job.say)
            finally:
                db.close()
        return self.runner.submit("analyse", f"Analyse {vid}", work).to_dict()

    def produce(self, vid: str, body: dict) -> dict:
        self._known(vid)
        clips = body.get("clips") or []
        if not isinstance(clips, list) or not clips or not all(isinstance(c, str) and ID_RE.match(c) for c in clips):
            raise ApiError(400, "Select at least one clip.")
        cfg = self.cfg()
        if not body.get("models_ok"):
            self._need_models(cfg, [cfg["llm"]["model"]])      # metadata (and QC) always use the local LLM
        opts = {"layout": body.get("layout") or None, "preset": body.get("preset") or None,
                "width": body.get("res") or None, "skip_qc": bool(body.get("no_qc"))}
        if opts["layout"] not in (None, "auto", "blur_fit", "center_crop") or opts["preset"] not in (None, "classic", "bold", "boxed", "karaoke") \
                or opts["width"] not in (None, 720, 1080):
            raise ApiError(400, "Invalid layout / preset / resolution.")

        def work(job):
            _, db, pl = self._pipeline(job)
            try:
                job.video_id = vid
                job.stage("Produce clips", 0, 1)
                pl.produce(vid, clip_ids=clips, say=job.say, **opts)
            finally:
                db.close()
        return self.runner.submit("produce", f"Produce {len(clips)} clip(s) of {vid}", work).to_dict()

    def install_tools(self) -> dict:
        def work(job):
            cfg = self.cfg()
            with contextlib.redirect_stdout(StdoutToJob(job)):
                tools.install(self.paths, say=job.say)
                tools.install_whisper(self.paths, cfg, say=job.say)
                tools.install_llama(self.paths, cfg, say=job.say)
        return self.runner.submit("tools", "Install tools (FFmpeg, yt-dlp, whisper.cpp, llama.cpp)", work).to_dict()

    def download_model(self, key: str) -> dict:
        if key not in REGISTRY:
            raise ApiError(404, "Unknown model.")

        def work(job):
            ModelManager(self.paths, self.cfg()).ensure(key, say=job.say, progress=lambda f: job.report("downloading", f))
        return self.runner.submit("model", f"Download model {key}", work).to_dict()

    def delete_model(self, key: str) -> dict:
        if key not in REGISTRY:
            raise ApiError(404, "Unknown model.")
        if self.runner.busy():
            raise ApiError(409, "Wait for running jobs to finish first.")
        return {"deleted": ModelManager(self.paths, self.cfg()).delete(key)}

    def feedback(self, body: dict) -> dict:
        vid, cid, kind, verdict = (str(body.get(k, "")) for k in ("video_id", "cand_id", "kind", "verdict"))
        if not (ID_RE.match(vid) and ID_RE.match(cid)) or kind not in ("candidate", "clip") or verdict not in VERDICTS:
            raise ApiError(400, "Invalid feedback.")
        note = str(body.get("note", ""))[:500]
        db = self.db()
        try:
            if not db.get_video(vid):
                raise ApiError(404, "Unknown video.")
            if verdict == "clear":
                db.clear_feedback(vid, cid, kind)
            else:
                cand = next((json.loads(r["data"]) for r in db.list_candidates(vid) if r["cand_id"] == cid), None)
                snap = {"candidate": cand}
                if kind == "clip":
                    row = next((r for r in db.list_clips(vid) if r["cand_id"] == cid), None)
                    snap["clip"] = json.loads(row["data"]) if row else None
                if kind == "candidate" and cand is None:
                    raise ApiError(404, "Unknown candidate.")
                db.set_feedback(vid, cid, kind, verdict, note, snap)
        finally:
            db.close()
        return {"ok": True}

    def set_config(self, body: dict) -> dict:
        if not isinstance(body, dict) or not body:
            raise ApiError(400, "Nothing to save.")
        for k, v in body.items():
            if k not in FIELDS or not FIELDS[k](v):
                raise ApiError(400, f"Invalid setting: {k}")
        cur = self.cfg()
        lo = body.get("highlights.min_s", cur["highlights"]["min_s"]); hi = body.get("highlights.max_s", cur["highlights"]["max_s"])
        if lo >= hi:
            raise ApiError(400, "Minimum clip length must be smaller than the maximum.")
        raw = json.loads(self.paths.config_file.read_text("utf-8")) if self.paths.config_file.exists() else {}
        for k, v in body.items():
            if k == "render.resolution":
                raw.setdefault("render", {}).update(width=int(v), height=1280 if int(v) == 720 else 1920)
                continue
            sec, key = k.split(".")
            raw.setdefault(sec, {})[key] = v
        tmp = self.paths.config_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8"); tmp.replace(self.paths.config_file)
        config.load(self.paths)          # re-validate
        return {"ok": True}

    def _known(self, vid: str) -> None:
        if not ID_RE.match(vid):
            raise ApiError(400, "Bad id.")
        db = self.db()
        try:
            if not db.get_video(vid):
                raise ApiError(404, "Unknown video.")
        finally:
            db.close()


def _get(cfg: dict, dotted: str):
    sec, key = dotted.split(".")
    return cfg[sec][key]


class Handler(http.server.BaseHTTPRequestHandler):
    app: App
    protocol_version = "HTTP/1.1"
    server_version = "LocalClipFactory"

    def log_message(self, *a): pass

    # ---------------------------------------------------------------- plumbing
    def _host_ok(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _authed(self) -> bool:
        cookies = dict(c.strip().split("=", 1) for c in self.headers.get("Cookie", "").split(";") if "=" in c)
        return secrets.compare_digest(cookies.get("lcf_token", ""), self.app.token)

    def _send(self, status: int, body: bytes, ctype: str = "application/json", extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, obj) -> None: self._send(status, json.dumps(obj, ensure_ascii=False).encode())

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            raise ApiError(413, "Body too large.")
        if n and "application/json" not in self.headers.get("Content-Type", ""):
            raise ApiError(415, "JSON required.")
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            raise ApiError(400, "Invalid JSON.")

    def _dispatch(self, method: str) -> None:
        try:
            if not self._host_ok():
                return self._send(403, b"Forbidden", "text/plain")
            url = urllib.parse.urlparse(self.path)
            path, query = url.path, urllib.parse.parse_qs(url.query)
            if method == "GET" and path == "/" and query.get("t") and secrets.compare_digest(query["t"][0], self.app.token):
                return self._send(302, b"", "text/plain", {"Location": "/", "Set-Cookie":
                                  f"lcf_token={self.app.token}; Path=/; HttpOnly; SameSite=Strict"})
            if not self._authed():
                return self._send(403, b"Open the address printed in the console (it contains a one-time token).", "text/plain")
            origin = self.headers.get("Origin")
            if method in ("POST", "PUT", "DELETE") and origin and urllib.parse.urlparse(origin).netloc != self.headers.get("Host"):
                return self._send(403, b"Forbidden", "text/plain")
            if method == "GET" and path == "/":
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8",
                                  {"Content-Security-Policy": "default-src 'self'; media-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                              "script-src 'self' 'unsafe-inline'; img-src 'self' data:"})
            if path.startswith("/media/"):
                return self._media(path)
            if path.startswith("/api/"):
                return self._json(200, self._api(method, path, query))
            self._send(404, b"Not found", "text/plain")
        except ApiError as e:
            self._json(e.status, {"error": str(e), **e.extra})
        except LCFError as e:
            self._json(400, {"error": str(e)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:                                    # never leak a traceback to the page
            import logging, traceback
            logging.getLogger("lcf.gui").error("GUI request failed:\n%s", traceback.format_exc())
            self._json(500, {"error": f"Internal error: {type(e).__name__}"})

    def do_GET(self): self._dispatch("GET")
    def do_HEAD(self): self._dispatch("GET")
    def do_POST(self): self._dispatch("POST")
    def do_PUT(self): self._dispatch("PUT")
    def do_DELETE(self): self._dispatch("DELETE")

    # ---------------------------------------------------------------- routes
    def _api(self, method: str, path: str, query: dict):
        a = self.app
        parts = [p for p in path.split("/") if p][1:]            # drop "api"
        if method == "GET":
            if parts == ["state"]: return a.state()
            if parts == ["jobs"]: return {"jobs": a.runner.snapshot()}
            if parts == ["log"]: return {"text": a.log_tail()}
            if len(parts) == 2 and parts[0] == "videos" and ID_RE.match(parts[1]): return a.video(parts[1])
            if len(parts) == 3 and parts[0] == "videos" and parts[2] == "transcript" and ID_RE.match(parts[1]): return a.transcript(parts[1])
        elif method == "POST":
            body = self._body()
            if parts == ["videos"]: return a.add_video(body)
            if len(parts) == 3 and parts[0] == "videos" and ID_RE.match(parts[1]):
                if parts[2] == "analyse": return a.analyse(parts[1], body)
                if parts[2] == "produce": return a.produce(parts[1], body)
            if parts == ["feedback"]: return a.feedback(body)
            if parts == ["tools", "install"]: return a.install_tools()
            if len(parts) == 3 and parts[0] == "models" and parts[2] == "download": return a.download_model(parts[1])
            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "cancel" and parts[1].isdigit():
                return {"ok": a.runner.cancel(int(parts[1]))}
            if parts == ["shutdown"]:
                threading.Thread(target=a.server.shutdown, daemon=True).start(); return {"ok": True}
        elif method == "PUT" and parts == ["config"]:
            return a.set_config(self._body())
        elif method == "DELETE" and len(parts) == 2 and parts[0] == "models":
            return a.delete_model(parts[1])
        raise ApiError(404, "Unknown endpoint.")

    def _media(self, path: str) -> None:
        parts = [urllib.parse.unquote(p) for p in path.split("/") if p][1:]
        file = None
        if len(parts) == 2 and parts[1] == "source" and ID_RE.match(parts[0]):
            file = self.app._source(parts[0])
        elif len(parts) == 3 and ID_RE.match(parts[0]) and ID_RE.match(parts[1]) and parts[2] in CLIP_FILES:
            f = self.app.paths.exports / parts[0] / parts[1] / parts[2]
            file = f if f.is_file() else None
        if not file:
            return self._send(404, b"Not found", "text/plain")
        size = file.stat().st_size
        ctype = CLIP_FILES.get(file.name) or mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        start, end, status = 0, size - 1, 200
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1)); end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            if start > end:
                return self._send(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", ctype); self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1)); self.send_header("X-Content-Type-Options", "nosniff")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with open(file, "rb") as f:
                f.seek(start); left = end - start + 1
                while left > 0:
                    chunk = f.read(min(262144, left))
                    if not chunk: break
                    self.wfile.write(chunk); left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def handle_error(self, request, client_address):      # browsers drop connections all the time (video seeking)
        import sys
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def make_server(paths, port: int = 0, token: str | None = None) -> tuple[Server, App]:
    app = App(paths, token or secrets.token_urlsafe(24))
    handler = type("BoundHandler", (Handler,), {"app": app})
    try:
        srv = Server(("127.0.0.1", port), handler)
    except OSError:
        srv = Server(("127.0.0.1", 0), handler)
    app.server = srv
    return srv, app
