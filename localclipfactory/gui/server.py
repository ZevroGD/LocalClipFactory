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

from ..core import App, ApiError, ID_RE, VERDICTS
from ..errors import LCFError

STATIC = Path(__file__).parent / "static"
CLIP_FILES = {"clip.mp4": "video/mp4", "captions.srt": "text/plain; charset=utf-8", "captions.ass": "text/plain; charset=utf-8"}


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
